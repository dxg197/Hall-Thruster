"""Train and evaluate the admissible stabilization closure (docs/STABILIZATION_CLOSURE_PREREG_V8.md).

Stages:  check | train | evaluate   (outputs under results/stabilization_closure_v8/)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import study_boundaries_v7 as S  # noqa: E402
from hallcyl.constants import ME, QE  # noqa: E402
from hallcyl.mesh import CylindricalMesh  # noqa: E402
from hallcyl.open_transport import HybridElectronCurrent  # noqa: E402
from hallcyl.stabilization_closure import FEATURE_NAMES, S_MAX, StabilizationClosure  # noqa: E402

OUT = ROOT/'results'/'stabilization_closure_v8'
TRAIN_GRIDS = ((3, 8, 8), (6, 16, 16))
TEST_GRIDS = ((3, 8, 8), (6, 16, 16), (9, 24, 24))
NAMED_GRIDS = ((3, 8, 8), (6, 16, 16), (9, 24, 24), (12, 32, 32))
DEVICE_GRIDS = ((6, 16, 16), (9, 24, 24), (12, 32, 32))
L2 = 1e-3
P = len(FEATURE_NAMES)
# Terminal current is exact to roundoff in some cases; floor it so log-ratios are not roundoff noise.
TERMINAL_FLOOR = 1e-10
ARMS = ('base', 'const', 'hall_physics', 'field', 'field_hall')


# ----------------------------------------------------------------------------- cases
def random_cases(seed, count, prefix):
    rng = np.random.default_rng(seed); cases = []
    for i in range(count):
        v = rng.normal(size=3); b = v/np.linalg.norm(v)
        beta = 10**rng.uniform(np.log10(.3), 2.); nu = 10**rng.uniform(7, 9)
        kind = rng.choice(['plain', 'variable', 'insulating'], p=[.3, .35, .35])
        cases.append(S.ManufacturedCase(
            f'{prefix}_{i:02d}_{kind}', tuple(b*beta*ME*nu/QE), float(nu), kind == 'variable', kind == 'insulating',
            float(rng.uniform(20, 60)), float(rng.uniform(.5, 4)), int(rng.integers(1, 4)),
            float(rng.uniform(500, 2000)), float(10**rng.uniform(16, 18)), float(rng.uniform(2, 20))))
    return cases


def case_kind(case):
    return 'insulating' if case.insulating_wall_potential else 'variable' if case.variable_state else 'plain'


# ----------------------------------------------------------------------------- fast differentiable problem
class Problem:
    """One (case, grid): production assembly at the zero closure, then a fast W-parametrized re-solve."""

    def __init__(self, case, shape):
        mesh = CylindricalMesh(*shape, .03, .05, .03)
        sol = HybridElectronCurrent(mesh, reconstruction='compatible_corner',
                                    compatible_options={'stabilization_closure': StabilizationClosure()})
        f = sol.faces
        n, T, nu, B, _ = case.state(mesh.centers, mesh); Ji, _, _ = case.currents(mesh.centers, mesh)
        ref = S.integrated_reference_currents(case, mesh, f)
        system = sol.assemble(n, T, nu, B, Ji, case.anode_V, ion_face_current_A=f.split(ref[0]))
        data = system.corner_data; c = data['closure']; corner = sol.corner_reconstruction
        active = ~f.radial_boundary
        self.inputs = StabilizationClosure.inputs(corner, data['sigma_A'], data['beta'], active)
        self.v0 = c['v'].copy()
        R = c['R']; actD = sparse.diags(active.astype(float)) @ f.D
        self.Sop = (sparse.diags(1./f.distance) @ R.T).tocsr()
        self.L = (R @ actD).tocsr(); self.m = R @ data['w_const']
        W0 = sparse.diags(self.v0)
        self.FO = (system.flux_operator - self.Sop @ W0 @ self.L).tocsr()
        self.TC = system.total_constant_A - self.Sop @ (self.v0*self.m)
        self.Inc = f.incidence.tocsr(); self.ji = system.ion_face_current_A
        self.active = active; self.area = f.area; self.w = f.area*f.distance
        self.ref_e = ref[1]; self.vol = mesh.volumes_m3.ravel()
        exact, _ = case.phi_and_gradient(mesh.centers, mesh); self.exact = exact.ravel()
        self.flux_scale2 = S.face_rms(f, ref[1]/f.area, active)**2
        self.pot_scale2 = S.weighted_rms(mesh, exact)**2
        self.exact_I = case.through_current_density_A_m2*np.pi*(mesh.r_outer_m**2-mesh.r_inner_m**2)

    def solve(self, theta, omega, grad=True):
        cl = StabilizationClosure(theta, omega)
        W, info = cl.face_matrix(self.inputs, self.v0)
        F = (self.FO+self.Sop @ W @ self.L).tocsc()
        A = (-(self.Inc @ F)).tocsc(); rhs = -(self.Inc @ (self.TC+self.Sop @ (W @ self.m)))
        lu = splu(A); phi = lu.solve(rhs)
        I = -F @ phi+self.TC+self.Sop @ (W @ self.m)
        e = np.where(self.active, (I-self.ji-self.ref_e)/self.area, 0.)
        Qf = np.sum(self.w*self.active*e*e)/np.sum(self.w*self.active)
        dp = phi-self.exact; Qp = np.sum(self.vol*dp*dp)/self.vol.sum()
        loss = .25*(np.log(Qf)+np.log(Qp))
        out = {'loss': loss, 'flux_rel': np.sqrt(Qf/self.flux_scale2), 'pot_rel': np.sqrt(Qp/self.pot_scale2),
               'phi': phi, 'I': I}
        if not grad:
            return out
        dI = .25*2*self.w*self.active*e/self.area/(np.sum(self.w*self.active)*Qf)
        dphi = .25*2*self.vol*dp/(self.vol.sum()*Qp)
        g_phi = dphi+(-F).T @ dI
        mu = lu.solve(g_phi, trans='T')
        y = dI-self.Inc.T @ mu
        z = self.Sop.T @ y; u = -self.L @ phi+self.m
        v = info['v']; s = info['s']
        G = np.sqrt(self.inputs['geometry']*np.exp(s))*self.active
        ds = z*u*v; domega = np.zeros(3)
        for k, X in self.inputs['blocks']:
            a_ = G*z; b_ = G*u
            Xb, Xtb, Xa, Xta = X @ b_, X.T @ b_, X @ a_, X.T @ a_
            domega[k] += a_ @ Xb-b_ @ Xa
            ds += omega[k]*.5*G*(z*(Xb-Xtb)+u*(Xta-Xa))
        pre = self.inputs['phi'] @ np.asarray(theta)
        dtheta = self.inputs['phi'].T @ (ds*(1-np.tanh(pre/S_MAX)**2))
        out.update({'dtheta': dtheta, 'domega': domega})
        return out


# ----------------------------------------------------------------------------- parametrizations
def unpack(arm, x):
    theta = np.zeros(P); omega = np.zeros(3)
    if arm == 'const':
        theta[0] = x[0]
    elif arm == 'field':
        theta[:] = x
    elif arm == 'field_hall':
        theta[:] = x[:P]; omega[:] = x[P:]
    elif arm == 'hall_physics':
        omega[:] = 1.
    return theta, omega


def n_params(arm):
    return {'base': 0, 'hall_physics': 0, 'const': 1, 'field': P, 'field_hall': P+3}[arm]


def objective(arm, x, problems):
    theta, omega = unpack(arm, x)
    total = 0.; g_theta = np.zeros(P); g_omega = np.zeros(3)
    for pr in problems:
        r = pr.solve(theta, omega)
        total += r['loss']; g_theta += r['dtheta']; g_omega += r['domega']
    n = len(problems)
    total = total/n+L2*theta @ theta; g_theta = g_theta/n+2*L2*theta; g_omega /= n
    if arm == 'const':
        g = g_theta[:1]
    elif arm == 'field':
        g = g_theta
    else:
        g = np.concatenate([g_theta, g_omega])
    return total, g


def mean_loss(arm, x, problems):
    theta, omega = unpack(arm, x)
    return float(np.mean([pr.solve(theta, omega, grad=False)['loss'] for pr in problems]))


# ----------------------------------------------------------------------------- stages
def build(cases):
    return [Problem(c, g) for c in cases for g in TRAIN_GRIDS]


def check(out):
    """Fast path equals the production path; adjoint gradient equals finite differences."""
    cases = random_cases(20261212, 3, 'check')
    rng = np.random.default_rng(1); report = {'problems': []}
    theta = rng.normal(0, .8, P); omega = rng.normal(0, 2., 3)
    for case in cases:
        pr = Problem(case, (3, 8, 8))
        fast = pr.solve(theta, omega, grad=False)
        prod = production_solve(case, (3, 8, 8), StabilizationClosure(theta, omega))
        x = np.concatenate([theta, omega]); g = objective('field_hall', x, [pr])[1]
        fd = []
        for i in range(len(x)):
            h = 1e-6*max(1., abs(x[i])); xp = x.copy(); xm = x.copy(); xp[i] += h; xm[i] -= h
            fd.append((objective('field_hall', xp, [pr])[0]-objective('field_hall', xm, [pr])[0])/(2*h))
        fd = np.array(fd)
        row = {'case': case.name,
               'flux_rel_fast_minus_production': float(fast['flux_rel']-prod['flux_rel']),
               'pot_rel_fast_minus_production': float(fast['pot_rel']-prod['pot_rel']),
               'gradient_max_rel_error': float(np.max(np.abs(fd-g))/max(np.max(np.abs(fd)), 1e-30))}
        report['problems'].append(row); print(json.dumps(row), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out/'gradient_check.json').write_text(json.dumps(report, indent=1))


def _train_arm(arm):
    out = OUT
    t0 = time.perf_counter()
    train_cases = random_cases(20261212, 40, 'family')
    problems = build(train_cases[:32]); val = build(train_cases[32:])
    history = []; best = {'val': np.inf, 'x': np.zeros(n_params(arm)), 'iteration': 0}

    def callback(x):
        vl = mean_loss(arm, x, val); tl = objective(arm, x, problems)[0]
        history.append({'iteration': len(history)+1, 'train': tl, 'val': vl, 'x': x.tolist()})
        if vl < best['val']:
            best.update(val=vl, x=x.copy(), iteration=len(history))
        print(json.dumps({'arm': arm, 'it': len(history), 'train': round(tl, 5), 'val': round(vl, 5)}), flush=True)
    x0 = np.zeros(n_params(arm))
    v0 = mean_loss(arm, x0, val); best.update(val=v0, x=x0.copy(), iteration=0)
    history.append({'iteration': 0, 'train': objective(arm, x0, problems)[0], 'val': v0, 'x': x0.tolist()})
    res = minimize(lambda x: objective(arm, x, problems), x0, jac=True, method='L-BFGS-B',
                   callback=callback, options={'maxiter': 200})
    theta, omega = unpack(arm, best['x'])
    closure = StabilizationClosure(theta, omega, name=arm)
    (out/'closures').mkdir(parents=True, exist_ok=True)
    (out/'closures'/f'{arm}.json').write_text(json.dumps(closure.to_dict(), indent=1))
    summary = {'arm': arm, 'best_iteration': best['iteration'], 'best_val': best['val'], 'iterations': len(history)-1,
               'optimizer_message': str(res.message), 'seconds': time.perf_counter()-t0, 'history': history}
    (out/'closures'/f'{arm}_training.json').write_text(json.dumps(summary, indent=1))
    return arm


def train(out):
    out.mkdir(parents=True, exist_ok=True)
    plan = {'train_val_seed': 20261212, 'test_seed': 20261213, 'train_cases': 32, 'val_cases': 8,
            'train_grids': TRAIN_GRIDS, 'l2': L2, 'features': FEATURE_NAMES,
            'cases': [asdict(c) for c in random_cases(20261212, 40, 'family')]}
    (out/'plan.json').write_text(json.dumps(plan, indent=1))
    for arm in ('base', 'hall_physics'):
        theta, omega = unpack(arm, np.zeros(0))
        (out/'closures').mkdir(parents=True, exist_ok=True)
        (out/'closures'/f'{arm}.json').write_text(json.dumps(StabilizationClosure(theta, omega, name=arm).to_dict(), indent=1))
    with ProcessPoolExecutor(max_workers=3) as pool:
        for arm in pool.map(_train_arm, ('const', 'field', 'field_hall')):
            print(json.dumps({'trained': arm}), flush=True)


# ----------------------------------------------------------------------------- evaluation (production path)
def production_solve(case, shape, closure, *, reconstruction='compatible_corner'):
    mesh = CylindricalMesh(*shape, .03, .05, .03)
    opts = {'stabilization_closure': closure} if reconstruction == 'compatible_corner' else None
    sol = HybridElectronCurrent(mesh, reconstruction=reconstruction, compatible_options=opts)
    f = sol.faces; active = ~f.radial_boundary
    if case is None:
        (n, T, nu, B, Ji), _ = S.load_frozen_state(mesh); system = sol.assemble(n, T, nu, B, Ji, 100.); ref = None
    else:
        n, T, nu, B, _ = case.state(mesh.centers, mesh); Ji, _, _ = case.currents(mesh.centers, mesh)
        ref = S.integrated_reference_currents(case, mesh, f)
        system = sol.assemble(n, T, nu, B, Ji, case.anode_V, ion_face_current_A=f.split(ref[0]))
    cur = sol.solve_assembled(system, linear_solver='direct', rtol=1e-10, atol=1e-14)
    row = {'anode_current_A': float(cur.anode_current_A)}
    audit = cur.metadata.get('compatible_work_audit') or {}
    if audit:
        total = max(abs(audit['compatible_constitutive_work_W']), 1e-300)
        row.update({'identity_residual_rel': abs(audit['compatible_identity_residual_W'])/total,
                    'stabilization_work_fraction': audit['stabilization_work_W']/total,
                    # Force inner product (E+P): admissibility by construction.
                    'closure_dissipation_W': audit.get('closure_dissipation_force_W'),
                    'closure_hall_work_rel': abs(audit.get('closure_hall_force_W', 0.))/total,
                    # Electrical ledger (emf excludes pressure); added after the 2026-12-13 sweep.
                    'closure_hall_electrical_rel': abs(audit.get('closure_hall_electrical_W', 0.))/total,
                    'closure_dissipation_electrical_W': audit.get('closure_dissipation_electrical_W')})
    if case is not None:
        eI = f.flatten(cur.electron_face_current_A)
        exact, _ = case.phi_and_gradient(mesh.centers, mesh)
        exact_I = case.through_current_density_A_m2*np.pi*(mesh.r_outer_m**2-mesh.r_inner_m**2)
        row.update({'flux_rel': S.face_rms(f, (eI-ref[1])/f.area, active)/S.face_rms(f, ref[1]/f.area, active),
                    'pot_rel': S.weighted_rms(mesh, cur.potential_V-exact)/S.weighted_rms(mesh, exact),
                    'terminal_rel': max(abs(cur.anode_current_A-exact_I)/abs(exact_I), TERMINAL_FLOOR)})
        row['score'] = .5*(np.log(row['flux_rel'])+np.log(row['pot_rel']))
    return row


def _eval_job(job):
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    kind, case, shape, arm = job
    if arm == 'boundary_constrained':
        row = production_solve(case, shape, None, reconstruction='boundary_constrained')
    else:
        closure = StabilizationClosure.from_any(OUT/'closures'/f'{arm}.json')
        row = production_solve(case, shape, closure)
    return {'set': kind, 'case': None if case is None else case.name,
            'type': None if case is None else case_kind(case), 'grid': 'x'.join(map(str, shape)), 'arm': arm, **row}


def bootstrap(diffs, rng, n=2000):
    diffs = np.asarray(diffs); idx = rng.integers(0, len(diffs), (n, len(diffs)))
    m = diffs[idx].mean(1); return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def classify(point, ci):
    lo, hi = ci
    if hi < np.log(.9):
        return 'HELPS'
    if lo > 0:
        return 'HURTS'
    if lo <= 0 <= hi:
        return 'NOT_SEPARATED'
    return 'SMALL'


def evaluate(out, workers=6):
    test = random_cases(20261213, 24, 'test'); named = list(S.manufactured_cases().values())
    arms = (*ARMS, 'boundary_constrained')
    jobs = [('test', c, g, a) for g in TEST_GRIDS for c in test for a in arms]
    jobs += [('named', c, g, a) for g in NAMED_GRIDS for c in named for a in arms]
    jobs += [('device', None, g, a) for g in DEVICE_GRIDS for a in arms]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(_eval_job, jobs, chunksize=1)):
            rows.append(row)
            if i % 50 == 0:
                print(json.dumps({'done': i+1, 'of': len(jobs)}), flush=True)
    (out/'evaluation_rows.json').write_text(json.dumps(rows, indent=1))
    summarize(out, rows)


def summarize(out, rows):
    rng = np.random.default_rng(7)
    for r in rows:
        if r.get('terminal_rel') is not None:
            r['terminal_rel'] = max(r['terminal_rel'], TERMINAL_FLOOR)
    def table(kind, grid, arm, key='score'):
        return {r['case']: r[key] for r in rows if r['set'] == kind and r['grid'] == grid and r['arm'] == arm}
    def contrast(kind, grid, a, b, key='score', types=None):
        A = table(kind, grid, a, key); B = table(kind, grid, b, key)
        names = [n for n in A if types is None or next(r['type'] for r in rows if r['case'] == n) in types]
        if key != 'score':
            d = [np.log(A[n])-np.log(B[n]) for n in names]
        else:
            d = [A[n]-B[n] for n in names]
        point = float(np.mean(d)); ci = bootstrap(d, rng)
        return {'mean_log_ratio': point, 'interval': ci, 'geometric_mean_ratio': float(np.exp(point)),
                'classification': classify(point, ci), 'cases': len(d)}
    summary = {'primary_field_hall_vs_const_9x24x24': contrast('test', '9x24x24', 'field_hall', 'const')}
    sec = {}
    for grid in ('3x8x8', '6x16x16', '9x24x24'):
        for a, b in (('field_hall', 'const'), ('const', 'base'), ('field', 'const'), ('field_hall', 'field'),
                     ('hall_physics', 'base'), ('field_hall', 'base'), ('boundary_constrained', 'base'),
                     ('field_hall', 'boundary_constrained')):
            sec[f'{a}_vs_{b}_{grid}'] = contrast('test', grid, a, b)
        for t in ('plain', 'variable', 'insulating'):
            sec[f'field_hall_vs_const_{grid}_{t}'] = contrast('test', grid, 'field_hall', 'const', types=(t,))
            sec[f'field_hall_vs_base_{grid}_{t}'] = contrast('test', grid, 'field_hall', 'base', types=(t,))
        for key in ('flux_rel', 'pot_rel', 'terminal_rel'):
            sec[f'field_hall_vs_base_{grid}_{key}'] = contrast('test', grid, 'field_hall', 'base', key=key)
        A = table('test', grid, 'field_hall', 'flux_rel'); B = table('test', grid, 'base', 'flux_rel')
        Ap = table('test', grid, 'field_hall', 'pot_rel'); Bp = table('test', grid, 'base', 'pot_rel')
        sec[f'worse_than_2x_base_{grid}'] = sum(1 for n in A if A[n] > 2*B[n] or Ap[n] > 2*Bp[n])
    summary['secondary'] = sec
    # geometric means per arm/grid
    summary['geometric_mean_errors'] = {
        grid: {arm: {k: float(np.exp(np.mean([np.log(v) for v in table('test', grid, arm, k).values()])))
                     for k in ('flux_rel', 'pot_rel', 'terminal_rel')}
               for arm in (*ARMS, 'boundary_constrained')} for grid in ('3x8x8', '6x16x16', '9x24x24')}
    # named convergence
    named = {}
    for r in rows:
        if r['set'] == 'named':
            named.setdefault(r['case'], {}).setdefault(r['arm'], {})[r['grid']] = {k: r[k] for k in ('flux_rel', 'pot_rel', 'terminal_rel')}
    summary['named_cases'] = named
    summary['device_anode_current_A'] = {r['grid']+'/'+r['arm']: {k: r.get(k) for k in ('anode_current_A', 'stabilization_work_fraction')}
                                         for r in rows if r['set'] == 'device'}
    adm = [r for r in rows if r['arm'] not in ('boundary_constrained',) and 'identity_residual_rel' in r]
    summary['admissibility'] = {
        'solves': len(adm),
        'max_identity_residual_rel': float(max(r['identity_residual_rel'] for r in adm)),
        'max_closure_hall_work_rel': float(max(r['closure_hall_work_rel'] for r in adm)),
        'min_closure_dissipation_W': float(min(r['closure_dissipation_W'] for r in adm)),
        'inner_product_note': 'closure_hall_work_rel and closure_dissipation_W are in the total-force (E+P) inner product, '
                              'where the skew Hall part does zero work by construction; the electrical ledger pairs currents '
                              'with the emf (no pressure), where the Hall part does nonzero work (see closure_hall_electrical_rel).'}
    electrical = [r['closure_hall_electrical_rel'] for r in adm if r.get('closure_hall_electrical_rel') is not None]
    if electrical:
        summary['admissibility']['max_closure_hall_electrical_rel'] = float(max(electrical))
    (out/'evaluation_report.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps({'primary': summary['primary_field_hall_vs_const_9x24x24'], 'admissibility': summary['admissibility']}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('stage', choices=('check', 'train', 'evaluate', 'summarize'))
    ap.add_argument('--output', type=Path, default=OUT)
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    if args.stage == 'check':
        check(args.output)
    elif args.stage == 'train':
        train(args.output)
    elif args.stage == 'evaluate':
        evaluate(args.output, args.workers)
    else:
        summarize(args.output, json.loads((args.output/'evaluation_rows.json').read_text()))


if __name__ == '__main__':
    main()
