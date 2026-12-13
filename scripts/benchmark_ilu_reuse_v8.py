"""Coupled-device benchmark of the opt-in ILU-factor reuse (v8).

    PYTHONPATH=src python scripts/benchmark_ilu_reuse_v8.py --grid 12 32 24 --steps 16 --output results/v8_ilu_reuse/12x32x24

The same configuration and random seed are run with three current solvers:
direct, GMRES + fresh ILU every closure call, and GMRES + reused ILU. Every
closure solve must pass the unchanged physical acceptance. Reported: time spent
in current solves, iterations, factor refreshes, and the differences of the
final fields and histories against the direct run.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from hallcyl.device import DeviceConfig, run_device  # noqa: E402

VARIANTS = {'direct': dict(electron_solver='direct'),
            'gmres_ilu': dict(electron_solver='gmres', electron_preconditioner='ilu'),
            'gmres_ilu_reuse': dict(electron_solver='gmres', electron_preconditioner='ilu_reuse')}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--base', default='configs_device/boundary_current_v7.json')
    ap.add_argument('--grid', type=int, nargs=3, default=(12, 32, 24))
    ap.add_argument('--steps', type=int, default=16)
    ap.add_argument('--particles-per-cell', type=int, default=8)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    base = json.loads((ROOT / args.base).read_text())
    base.update(nr=args.grid[0], ntheta=args.grid[1], nz=args.grid[2], steps=args.steps,
                neutral_particles_per_cell=args.particles_per_cell, ion_particles_per_cell=args.particles_per_cell,
                electron_solver_rtol=1e-10, electron_solver_maxiter=100)
    runs = {}
    for name, extra in VARIANTS.items():
        cfg = DeviceConfig(**{**base, **extra}); cfg.validate()
        start = time.perf_counter()
        result = run_device(cfg)
        wall = time.perf_counter() - start
        md = result['metadata']; ctrl = md['current_solver']
        runs[name] = {'result': result, 'wall_s': wall, 'summary': ctrl}
        print(json.dumps({'variant': name, 'wall_s': round(wall, 2),
                          'current_solve_s': round(ctrl['controller_total_seconds'], 3),
                          'closure_calls': ctrl['closure_calls']}), flush=True)
    ref = runs['direct']['result']
    report = {'grid': list(args.grid), 'steps': args.steps, 'particles_per_cell': args.particles_per_cell,
              'config': base, 'variants': {}}
    for name, run in runs.items():
        res = run['result']; h, hr = res['history'], ref['history']
        diff = {k: float(np.max(np.abs(h[k]-hr[k]))/max(np.max(np.abs(hr[k])), 1e-300))
                for k in ('anode_current_A', 'electron_temperature_max_eV', 'thrust_step_N')}
        phi = float(np.max(np.abs(res['potential_V']-ref['potential_V'])))
        lin = [{'iterations': r['linear_solver'].get('iterations'), 'setup_s': r['linear_solver'].get('setup_seconds'),
                'solve_s': r['linear_solver'].get('solve_seconds'), 'fallback': r['linear_solver'].get('used_fallback'),
                'ilu_reuse': r['linear_solver'].get('ilu_reuse'),
                'true_relative_residual_l2': r['linear_solver'].get('true_relative_residual_l2')}
               for r in res['current_solver_trace']]
        report['variants'][name] = {'wall_s': run['wall_s'], 'current_solve_s': run['summary']['controller_total_seconds'],
            'closure_calls': run['summary']['closure_calls'],
            'max_relative_history_difference_vs_direct': diff, 'max_final_potential_difference_V': phi,
            'linear': lin}
    (args.output / 'ilu_reuse_benchmark.json').write_text(json.dumps(report, indent=1, default=float) + '\n')
    print(json.dumps({k: {kk: v[kk] for kk in ('wall_s', 'current_solve_s', 'max_final_potential_difference_V')}
                      for k, v in report['variants'].items()}, indent=1))


if __name__ == '__main__':
    main()
