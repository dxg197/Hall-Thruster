"""Models, training and evaluation for docs/FLOW_MOMENT_PREREG_V8.md (JAX, CPU).

All learned arms predict a correction to the `rate` baseline in conservative flux form:
    N_i(t+K) = N_i(t) - div F + S,  F on every r/theta/z face (boundary faces are losses), S >= 0.
"""
import json
from pathlib import Path
import time

import numpy as np

K = 32
SOURCE_HEADS = ('exact_rate', 'softplus_v8')
SOURCE_HEAD = 'softplus_v8'      # set per output directory by configure_head()


def configure_head(out):
    """Read the ionization head from <out>/source_head.txt; directories without it are the v8 study."""
    global SOURCE_HEAD
    path = Path(out)/'source_head.txt'
    SOURCE_HEAD = path.read_text().strip() if path.exists() else 'softplus_v8'
    if SOURCE_HEAD not in SOURCE_HEADS:
        raise ValueError(f'unknown source head {SOURCE_HEAD!r}')
    return SOURCE_HEAD
STRIDE = 8
STEPS = 512
ARMS = ('cnn', 'dtrn', 'dtrn_uniform', 'dtrn_noattn')
TRAIN_SEEDS = (11, 22, 33)


# ----------------------------------------------------------------------------- data
def _window_sums(series, t0, t1):
    """Sum of per-step quantities over steps (t0, t1]."""
    return series[t0+1:t1+1].sum(axis=0)


def load_run(folder):
    with np.load(folder / 'snapshots.npz') as z:
        s = {k: z[k] for k in z.files}
    config = json.loads((folder / 'metadata.json').read_text())['config']
    return s, config


def build_windows(s, config, volumes, r_norm):
    """Inputs at t, rate baseline over (t-K, t], labels over (t, t+K]."""
    n_i = s['n_ion_m3']; N_i = n_i*volumes
    B = s['magnetic_rtheta_z_T']; bhat = B/np.maximum(np.linalg.norm(B, axis=-1, keepdims=True), 1e-30)
    rows = []
    for t in range(K, STEPS-K+1, STRIDE):
        prev = {a: _window_sums(s[f'ion_face_{a}_atoms'], t-K, t) for a in ('r', 'theta', 'z')}
        prev_s = _window_sums(s['ionized_atoms_cells'], t-K, t)
        lab = {a: _window_sums(s[f'ion_face_{a}_atoms'], t, t+K) for a in ('r', 'theta', 'z')}
        lab_s = _window_sums(s['ionized_atoms_cells'], t, t+K)
        cell_prev = np.stack([prev['r'][:-1], prev['r'][1:], np.roll(prev['theta'], 1, axis=1), prev['theta'],
                              prev['z'][:, :, :-1], prev['z'][:, :, 1:], prev_s], axis=-1)
        shape = n_i.shape[1:]
        geometry = np.stack([np.broadcast_to(r_norm[:, None, None], shape),
                             np.zeros(shape)+np.arange(shape[0])[:, None, None] == 0,
                             np.zeros(shape)+np.arange(shape[0])[:, None, None] == shape[0]-1,
                             np.zeros(shape)+np.arange(shape[2])[None, None, :] == 0,
                             np.zeros(shape)+np.arange(shape[2])[None, None, :] == shape[2]-1], axis=-1).astype(float)
        scalars = np.broadcast_to(np.array([s['discharge_voltage_V'][t], config['mass_flow_kg_s']*1e6,
                                            s['coil_current_A'][t]]), shape+(3,))
        x = np.concatenate([np.log10(np.maximum(n_i[t], 1e10))[..., None],
                            np.log10(np.maximum(s['n_neutral_m3'][t], 1e10))[..., None],
                            s['ion_flux_m2_s'][t]*1e-21, s['neutral_flux_m2_s'][t]*1e-21,
                            s['electron_temperature_eV'][t][..., None], s['potential_V'][t][..., None],
                            s['electric_rtheta_z_V_m'][t]*1e-3, B[t]*1e2, cell_prev, geometry, scalars], axis=-1)
        rows.append({'t': t, 'x': x, 'bhat': np.abs(bhat[t]), 'N_t': N_i[t], 'N_tK': N_i[t+K],
                     'prev': prev, 'prev_s': prev_s, 'lab': lab, 'lab_s': lab_s})
    return rows


def divergence(Fr, Ft, Fz, xp=np):
    return (Fr[..., 1:, :, :]-Fr[..., :-1, :, :])+(Ft-xp.roll(Ft, 1, axis=-2))+(Fz[..., 1:]-Fz[..., :-1])


def stack(rows):
    out = {k: np.stack([r[k] for r in rows]) for k in ('x', 'bhat', 'N_t', 'N_tK', 'prev_s', 'lab_s')}
    for a in ('r', 'theta', 'z'):
        out['prev_'+a] = np.stack([r['prev'][a] for r in rows]); out['lab_'+a] = np.stack([r['lab'][a] for r in rows])
    return out


def load_dataset(out):
    plan = json.loads((out/'plan.json').read_text())
    from hallcyl.mesh import CylindricalMesh
    first = out/'data'/plan['split']['train'][0]
    cfg = json.loads((first/'metadata.json').read_text())['config']
    mesh = CylindricalMesh(cfg['nr'], cfg['ntheta'], cfg['nz'], cfg['r_inner_m'], cfg['r_outer_m'], cfg['length_m'])
    r_norm = (mesh.r_centers_m-mesh.r_inner_m)/(mesh.r_outer_m-mesh.r_inner_m)
    data = {}
    for split, names in plan['split'].items():
        per_run = {}
        for name in names:
            folder = out/'data'/name
            if not (folder/'snapshots.npz').exists():
                raise FileNotFoundError(f'{name}: missing snapshots (failed run?)')
            s, config = load_run(folder)
            per_run[name] = stack(build_windows(s, config, mesh.volumes_m3, r_norm))
        data[split] = per_run
    return data, plan, mesh


# ----------------------------------------------------------------------------- model
def _jax():
    import jax
    import jax.numpy as jnp
    return jax, jnp


def init_params(arm, width, channels, shape, seed, blocks=3, heads=2):
    rng = np.random.default_rng(seed); nr, nt, nz = shape
    def dense(i, o, scale=1.):
        return (rng.standard_normal((i, o))*scale/np.sqrt(i)).astype(np.float32)
    p = {'stem': dense(channels, width), 'stem_b': np.zeros(width, np.float32)}
    for b in range(blocks):
        p[f'b{b}_tz'] = (rng.standard_normal((1, 3, 3, width, width))/np.sqrt(9*width)).astype(np.float32)
        p[f'b{b}_r'] = (rng.standard_normal((3, 1, 1, width, width))/np.sqrt(3*width)).astype(np.float32)
        if arm != 'cnn':
            p[f'b{b}_angle'] = (rng.standard_normal((3, 2, width))*.3).astype(np.float32)
            p[f'b{b}_ffn1'] = dense(width, 2*width); p[f'b{b}_ffn2'] = dense(2*width, width, .5)
        if arm in ('dtrn', 'dtrn_uniform'):
            for name in ('q', 'k', 'v'):
                p[f'b{b}_{name}'] = dense(width, width)
            p[f'b{b}_o'] = dense(width, width, .5)
            p[f'b{b}_bias'] = np.zeros((heads, 2*nr-1, nt, 2*nz-1), np.float32)
    for a in ('r', 'theta', 'z'):
        p['face_'+a] = np.zeros((2*width, 1), np.float32)
    p['source'] = np.zeros((width, 1), np.float32)
    return p


def count(p):
    return int(sum(np.size(v) for v in p.values()))


def _ln(x, jnp):
    m = x.mean(-1, keepdims=True); v = ((x-m)**2).mean(-1, keepdims=True)
    return (x-m)/jnp.sqrt(v+1e-5)


def _rotate(h, angle, align, axis, parity, jnp):
    """Disjoint 2x2 plane rotations between neighbours (i, i+1), i = parity mod 2, along a cell axis.

    angle [C] per channel; align [B, nr, nt, nz] multiplies the angle (field-aligned arm) or is 1.
    Theta (axis 2 of [B, r, t, z, C]) is periodic; r and z pairs stop at the walls/electrodes.
    """
    ax = axis+1
    n = h.shape[ax]
    if axis == 1:
        h = jnp.roll(h, -parity, axis=ax); align = jnp.roll(align, -parity, axis=ax); start = 0; pairs = n//2
    else:
        start = parity; pairs = (n-parity)//2
    if pairs == 0:
        return h if axis != 1 else jnp.roll(h, parity, axis=ax)
    idx0 = jnp.arange(pairs)*2+start; idx1 = idx0+1
    x0 = jnp.take(h, idx0, axis=ax); x1 = jnp.take(h, idx1, axis=ax)
    g = .5*(jnp.take(align, idx0, axis=ax)+jnp.take(align, idx1, axis=ax))[..., None]
    c = jnp.cos(angle*g); s = jnp.sin(angle*g)
    y0 = c*x0-s*x1; y1 = s*x0+c*x1
    h = h.at[(slice(None),)*ax+(idx0,)].set(y0)
    h = h.at[(slice(None),)*ax+(idx1,)].set(y1)
    return jnp.roll(h, parity, axis=ax) if axis == 1 else h


def forward(p, x, bhat, arm, shape, blocks=3, heads=2):
    jax, jnp = _jax()
    from hallcyl.cnn import cylindrical_convolution as conv
    nr, nt, nz = shape
    h = x@p['stem']+p['stem_b']
    if arm in ('dtrn', 'dtrn_uniform'):
        ir, it, iz = np.meshgrid(np.arange(nr), np.arange(nt), np.arange(nz), indexing='ij')
        ir, it, iz = ir.ravel(), it.ravel(), iz.ravel()
        rel = ((ir[:, None]-ir[None, :])+nr-1, (it[None, :]-it[:, None]) % nt, (iz[:, None]-iz[None, :])+nz-1)
    for b in range(blocks):
        u = jax.nn.silu(conv(jax.nn.silu(h), p[f'b{b}_tz']))
        h = h+.5*conv(u, p[f'b{b}_r'])
        if arm != 'cnn':
            u = _ln(h, jnp)
            for axis in range(3):
                align = bhat[..., axis] if arm in ('dtrn', 'dtrn_noattn') else jnp.ones_like(bhat[..., axis])
                for parity in (0, 1):
                    u = _rotate(u, p[f'b{b}_angle'][axis, parity], align, axis, parity, jnp)
            h = h+jax.nn.silu(u@p[f'b{b}_ffn1'])@p[f'b{b}_ffn2']
        if arm in ('dtrn', 'dtrn_uniform'):
            u = _ln(h, jnp).reshape(h.shape[0], nr*nt*nz, -1)
            dh = u.shape[-1]//heads
            q = (u@p[f'b{b}_q']).reshape(u.shape[0], -1, heads, dh)
            k = (u@p[f'b{b}_k']).reshape(u.shape[0], -1, heads, dh)
            v = (u@p[f'b{b}_v']).reshape(u.shape[0], -1, heads, dh)
            logits = jnp.einsum('bihd,bjhd->bhij', q, k)/np.sqrt(dh)+p[f'b{b}_bias'][:, rel[0], rel[1], rel[2]][None]
            att = jnp.einsum('bhij,bjhd->bihd', jax.nn.softmax(logits, axis=-1), v).reshape(u.shape)
            h = h+(att@p[f'b{b}_o']).reshape(h.shape)
    zero = jnp.zeros_like(h[:, :1])
    hr = jnp.concatenate([zero, h, zero], axis=1)
    fr = jnp.concatenate([hr[:, :-1], hr[:, 1:]], -1)@p['face_r']
    ft = jnp.concatenate([h, jnp.roll(h, -1, axis=2)], -1)@p['face_theta']
    hz = jnp.pad(h, ((0, 0), (0, 0), (0, 0), (1, 1), (0, 0)))
    fz = jnp.concatenate([hz[:, :, :, :-1], hz[:, :, :, 1:]], -1)@p['face_z']
    return fr[..., 0], ft[..., 0], fz[..., 0], (h@p['source'])[..., 0]


# ----------------------------------------------------------------------------- training
class Scales:
    def __init__(self, train):
        allr = lambda k: np.concatenate([v[k].ravel() for v in train.values()])
        x = np.concatenate([v['x'].reshape(-1, v['x'].shape[-1]) for v in train.values()])
        self.x_mean = x.mean(0); self.x_std = np.maximum(x.std(0), 1e-6)
        self.f = {a: float(np.std(allr('lab_'+a))) or 1. for a in ('r', 'theta', 'z')}
        self.s = float(np.std(allr('lab_s'))) or 1.
        dN = np.concatenate([(v['N_tK']-v['N_t']).ravel() for v in train.values()])
        self.dN = float(np.std(dN)) or 1.


def predict_arrays(p, batch, arm, shape, sc, jnp):
    xn = (batch['x']-sc.x_mean)/sc.x_std
    dr, dt_, dz, ds = forward(p, jnp.asarray(xn, jnp.float32), jnp.asarray(batch['bhat'], jnp.float32), arm, shape)
    Fr = batch['prev_r']+sc.f['r']*dr; Ft = batch['prev_theta']+sc.f['theta']*dt_; Fz = batch['prev_z']+sc.f['z']*dz
    if SOURCE_HEAD == 'softplus_v8':
        # v8 as trained: not `rate` at ds = 0 (softplus(x) != x; +29.7% S at init), kept to reproduce v8.
        S = sc.s*jnp.logaddexp(0., (batch['prev_s']/sc.s+ds)*4.)/4.
    else:
        # exact_rate: S = prev_s at ds = 0 wherever prev_s >= 2.5e-4 s (the floor keeps creation learnable).
        u = jnp.maximum(4.*batch['prev_s']/sc.s, 1e-3)
        S = sc.s*jnp.logaddexp(0., u+jnp.log(-jnp.expm1(-u))+4.*ds)/4.
    dN = -divergence(Fr, Ft, Fz, jnp)+S
    return Fr, Ft, Fz, S, dN


def loss_fn(p, batch, arm, shape, sc):
    jax, jnp = _jax()
    Fr, Ft, Fz, S, dN = predict_arrays(p, batch, arm, shape, sc, jnp)
    lf = sum(jnp.mean(((F-batch['lab_'+a])/sc.f[a])**2) for F, a in ((Fr, 'r'), (Ft, 'theta'), (Fz, 'z')))/3
    ls = jnp.mean(((S-batch['lab_s'])/sc.s)**2)
    ln = jnp.mean(((dN-(batch['N_tK']-batch['N_t']))/sc.dN)**2)
    return lf+ls+ln


def merge(runs):
    keys = next(iter(runs.values())).keys()
    return {k: np.concatenate([v[k] for v in runs.values()]) for k in keys}


def fit(arm, width, train, val, sc, shape, seed, epochs=300, patience=40, batch=16, lr=1e-3):
    jax, jnp = _jax()
    channels = train['x'].shape[-1]
    p = {k: jnp.asarray(v) for k, v in init_params(arm, width, channels, shape, seed).items()}
    grad = jax.jit(jax.value_and_grad(lambda p, b: loss_fn(p, b, arm, shape, sc)))
    evaluate = jax.jit(lambda p, b: loss_fn(p, b, arm, shape, sc))
    m = {k: jnp.zeros_like(v) for k, v in p.items()}; v2 = {k: jnp.zeros_like(v) for k, v in p.items()}
    rng = np.random.default_rng(seed); n = len(train['x']); step = 0
    best = (np.inf, p, -1); history = []
    to_j = lambda d: {k: jnp.asarray(v, jnp.float32) for k, v in d.items()}
    valj = to_j(val)
    for epoch in range(epochs):
        order = rng.permutation(n); total = 0.
        for start in range(0, n-batch+1, batch):
            idx = order[start:start+batch]
            value, g = grad(p, to_j({k: v[idx] for k, v in train.items()}))
            step += 1; total += float(value)
            for k in p:
                m[k] = .9*m[k]+.1*g[k]; v2[k] = .999*v2[k]+.001*g[k]**2
                p[k] = p[k]-lr*(m[k]/(1-.9**step))/(jnp.sqrt(v2[k]/(1-.999**step))+1e-8)
        vl = float(evaluate(p, valj)); history.append({'epoch': epoch, 'train': total/max(n//batch, 1), 'val': vl})
        if vl < best[0]:
            best = (vl, {k: v for k, v in p.items()}, epoch)
        elif epoch-best[2] >= patience:
            break
    return best[1], {'best_epoch': best[2], 'best_val': best[0], 'epochs_run': len(history), 'history': history}


def matched_widths(shape, channels):
    target = count(init_params('dtrn', 24, channels, shape, 0))
    widths = {}
    for arm in ARMS:
        widths[arm] = min(range(8, 64), key=lambda w: abs(count(init_params(arm, w, channels, shape, 0))-target))
    return widths, target


def _train_arm(args):
    out, arm = args
    import os
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    train(Path(out), arms=(arm,), write_report=False)
    return arm


def train_parallel(out):
    """One process per arm (identical data, scales and budget); then assemble the report."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=len(ARMS)) as pool:
        for arm in pool.map(_train_arm, [(str(out), a) for a in ARMS]):
            print(json.dumps({'finished_arm': arm}), flush=True)
    train(out, arms=(), write_report=True)


def train(out, arms=ARMS, write_report=True):
    configure_head(out)
    import pickle
    data, plan, mesh = load_dataset(out); shape = mesh.shape
    tr = merge(data['train']); va = merge(data['validation']); sc = Scales(data['train'])
    widths, target = matched_widths(shape, tr['x'].shape[-1])
    models = out/'models'; models.mkdir(exist_ok=True)
    report = {'widths': widths, 'parameter_target': target,
              'parameters': {a: count(init_params(a, widths[a], tr['x'].shape[-1], shape, 0)) for a in ARMS},
              'train_windows': len(tr['x']), 'validation_windows': len(va['x']), 'runs': {}}
    for arm in arms:
        for seed in TRAIN_SEEDS:
            start = time.perf_counter()
            params, info = fit(arm, widths[arm], tr, va, sc, shape, seed)
            info['seconds'] = time.perf_counter()-start
            with open(models/f'{arm}_{seed}.pkl', 'wb') as fh:
                pickle.dump({k: np.asarray(v) for k, v in params.items()}, fh)
            summary = {k: v for k, v in info.items() if k != 'history'}
            (models/f'{arm}_{seed}_history.json').write_text(json.dumps(info['history']))
            (models/f'{arm}_{seed}_summary.json').write_text(json.dumps(summary))
            print(json.dumps({'arm': arm, 'seed': seed, **summary}), flush=True)
    if write_report:
        for arm in ARMS:
            for seed in TRAIN_SEEDS:
                path = models/f'{arm}_{seed}_summary.json'
                if path.exists():
                    report['runs'][f'{arm}_{seed}'] = json.loads(path.read_text())
        (out/'training_report.json').write_text(json.dumps(report, indent=1))


# ----------------------------------------------------------------------------- evaluation
def window_errors(dN_pred, d):
    return ((dN_pred-(d['N_tK']-d['N_t']))**2).reshape(len(dN_pred), -1).sum(1)


def evaluate(out):
    configure_head(out)
    import pickle
    jax, jnp = _jax()
    data, plan, mesh = load_dataset(out); shape = mesh.shape; sc = Scales(data['train'])
    report = json.loads((out/'training_report.json').read_text()); widths = report['widths']
    test = data['test']; errors = {}   # errors[arm][seed][run] -> per-window array
    for name, d in test.items():
        dn_true = d['N_tK']-d['N_t']
        errors.setdefault('persistence', {0: {}})[0][name] = (dn_true**2).reshape(len(dn_true), -1).sum(1)
        rate = -divergence(d['prev_r'], d['prev_theta'], d['prev_z'])+d['prev_s']
        errors.setdefault('rate', {0: {}})[0][name] = window_errors(rate, d)
    for arm in ARMS:
        for seed in TRAIN_SEEDS:
            with open(out/'models'/f'{arm}_{seed}.pkl', 'rb') as fh:
                p = {k: jnp.asarray(v) for k, v in pickle.load(fh).items()}
            for name, d in test.items():
                dN = np.asarray(predict_arrays(p, {k: jnp.asarray(v, jnp.float32) for k, v in d.items()}, arm, shape, sc, jnp)[4])
                errors.setdefault(arm, {}).setdefault(seed, {})[name] = window_errors(dN, d)
    names = list(test)
    rng = np.random.default_rng(7)
    def skill(arm, sample, seed_draw=None):
        seeds = list(errors[arm]) if seed_draw is None else seed_draw[arm]
        vals = []
        for seed in seeds:
            num = sum(errors[arm][seed][n].sum() for n in sample); den = sum(errors['rate'][0][n].sum() for n in sample)
            vals.append(1-num/den)
        return float(np.mean(vals))
    # Cluster bootstrap over test runs crossed with training seeds (prereg): every draw resamples the runs and,
    # independently per arm, its training seeds (seed numbers are not a pairing between arms).
    boot = []
    for _ in range(2000):
        runs = list(rng.choice(names, len(names)))
        seed_draw = {arm: list(rng.choice(list(errors[arm]), len(errors[arm]))) for arm in errors}
        boot.append((runs, seed_draw))
    def interval(fn):
        values = np.array([fn(*b) for b in boot]); return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
    summary = {}
    for arm in ('persistence', *ARMS):
        summary[arm] = {'skill_vs_rate': skill(arm, names), 'interval': interval(lambda s, d, a=arm: skill(a, s, d)),
                        'per_seed': {str(seed): 1-sum(errors[arm][seed][n].sum() for n in names)/sum(errors['rate'][0][n].sum() for n in names)
                                     for seed in errors[arm]}}
    def diff(a, b):
        point = skill(a, names)-skill(b, names); ci = interval(lambda s, d: skill(a, s, d)-skill(b, s, d))
        return {'difference': point, 'interval': ci}
    primary = diff('dtrn', 'cnn')
    lo, hi = primary['interval']
    primary['classification'] = ('DTRN_HELPS' if lo > 0 and primary['difference'] >= .05 else
                                 'DTRN_HURTS' if hi < 0 else 'NOT_SEPARATED' if lo <= 0 <= hi else 'SMALL_POSITIVE')
    # Twin noise reference on matching windows.
    noise = {}
    for twin, base in zip(plan['split']['twin'], plan['split']['test'][:4]):
        s, config = load_run(out/'data'/twin)
        r_norm = (mesh.r_centers_m-mesh.r_inner_m)/(mesh.r_outer_m-mesh.r_inner_m)
        dtw = stack(build_windows(s, config, mesh.volumes_m3, r_norm)); d = test[base]
        diffs = (((dtw['N_tK']-dtw['N_t'])-(d['N_tK']-d['N_t']))**2).reshape(len(dtw['N_t']), -1).sum(1)
        noise[base] = {'noise_reference': float(.5*diffs.mean()),
                       **{arm: float(np.mean([errors[arm][sd][base].mean() for sd in errors[arm]])) for arm in ('rate', *ARMS)}}
    result = {'K': K, 'test_runs': names, 'windows_per_run': int(len(next(iter(test.values()))['x'])),
              'skill_vs_rate': summary, 'primary_dtrn_minus_cnn': primary,
              'field_alignment_dtrn_minus_uniform': diff('dtrn', 'dtrn_uniform'),
              'attention_dtrn_minus_noattn': diff('dtrn', 'dtrn_noattn'),
              'post_hoc_learned_minus_persistence': {arm: diff(arm, 'persistence') for arm in ARMS},
              'post_hoc_note': ('Added after the pre-registered results: rate extrapolation lost to persistence, so the '
                                'best classical baseline is persistence. Long-window mean-rate baselines (exploratory) '
                                'scored 0.36-0.41 skill vs rate, below persistence (0.45).'),
              'twin_noise_reference': noise,
              'mean_rate_error_over_twin_noise': float(np.mean([v['rate']/v['noise_reference'] for v in noise.values()])),
              'inventory_closure': 'exact by construction (flux form); verified in tests',
              'bootstrap': 'runs resampled, crossed with training seeds resampled independently per arm (2000 draws)',
              'parameters': report['parameters']}
    (out/'evaluation_report.json').write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ('skill_vs_rate', 'primary_dtrn_minus_cnn', 'field_alignment_dtrn_minus_uniform',
                                             'attention_dtrn_minus_noattn', 'mean_rate_error_over_twin_noise')}, indent=1))
