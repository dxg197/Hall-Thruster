"""Conservative learned ion-moment predictor study (docs/FLOW_MOMENT_PREREG_V8.md).

    PYTHONPATH=src python scripts/flow_moment_v8.py generate --output results/flow_moment_v8
    PYTHONPATH=src python scripts/flow_moment_v8.py train    --output results/flow_moment_v8
    PYTHONPATH=src python scripts/flow_moment_v8.py evaluate --output results/flow_moment_v8
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

STEPS = 512
K = 32
STRIDE = 8
SPLIT_SEED = 20261213


def run_plan():
    rng = np.random.default_rng(SPLIT_SEED)
    runs = []
    for index in range(30):
        runs.append({'run': f'run_{index:02d}', 'discharge_voltage_V': float(rng.uniform(80, 140)),
                     'mass_flow_kg_s': float(rng.uniform(3e-6, 7e-6)), 'coil_initial_current_A': float(rng.uniform(1.5, 2.5)),
                     'anomalous_collision_fraction': float(rng.uniform(.01, .04)), 'seed': int(rng.integers(1, 2**31))})
    order = rng.permutation(30)
    split = {'train': [runs[i]['run'] for i in order[:20]], 'validation': [runs[i]['run'] for i in order[20:24]],
             'test': [runs[i]['run'] for i in order[24:30]]}
    twins = []
    for name in split['test'][:4]:
        base = next(r for r in runs if r['run'] == name)
        twins.append({**base, 'run': name + '_twin', 'seed': int(rng.integers(1, 2**31)), 'twin_of': name})
    split['twin'] = [t['run'] for t in twins]
    return runs + twins, split


def _generate_one(args):
    plan, out = args
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
    from hallcyl.device import DeviceConfig, run_device, write_device_results
    folder = Path(out) / 'data' / plan['run']
    if (folder / 'snapshots.npz').exists():
        return plan['run'], 'exists', 0.
    base = json.loads((ROOT / 'configs_device/boundary_current_v7.json').read_text())
    base.update(steps=STEPS, snapshot_every=1, **{k: v for k, v in plan.items() if k not in ('run', 'twin_of')})
    cfg = DeviceConfig(**base); cfg.validate()
    start = time.perf_counter()
    try:
        result = run_device(cfg)
    except Exception as error:  # a rejected run is recorded, never silently replaced
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'failed.json').write_text(json.dumps({'error': f'{type(error).__name__}: {error}', 'plan': plan}))
        return plan['run'], 'failed', time.perf_counter() - start
    write_device_results(result, folder)
    return plan['run'], 'ok', time.perf_counter() - start


def generate(out, workers):
    plans, split = run_plan()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'plan.json').write_text(json.dumps({'runs': plans, 'split': split, 'steps': STEPS, 'K': K, 'stride': STRIDE}, indent=1))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, status, seconds in pool.map(_generate_one, [(p, str(out)) for p in plans]):
            print(json.dumps({'run': name, 'status': status, 'seconds': round(seconds, 1)}), flush=True)
    digest = {p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((out / 'data').glob('*/snapshots.npz'))}
    (out / 'data_sha256.json').write_text(json.dumps(digest, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('stage', choices=('generate', 'train', 'evaluate'))
    ap.add_argument('--output', type=Path, default=ROOT / 'results' / 'flow_moment_v8')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--source-head', choices=('exact_rate', 'softplus_v8'),
                    help='train: record the ionization head for this output directory (default: v8 softplus)')
    args = ap.parse_args()
    if args.source_head:
        head = args.output/'source_head.txt'
        if head.exists() and head.read_text().strip() != args.source_head:
            raise SystemExit(f'{head} already records {head.read_text().strip()}')
        args.output.mkdir(parents=True, exist_ok=True); head.write_text(args.source_head+'\n')
    if args.stage == 'generate':
        generate(args.output, args.workers)
    else:
        from flow_moment_model_v8 import configure_head, train_parallel, evaluate  # noqa: E402 (sibling module)
        print('source head:', configure_head(args.output), flush=True)
        (train_parallel if args.stage == 'train' else evaluate)(args.output)


if __name__ == '__main__':
    main()
