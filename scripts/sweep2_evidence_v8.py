"""Evidence for the second v8 bug sweep (2026-12-13).

usage: python scripts/sweep2_evidence_v8.py {sheath_ppc,direct_gate,standard}
  sheath_ppc  : 240-step boundary_current_v7 runs at 8/16/32/64 ions per cell (sheath drop weight independence)
  direct_gate : backward-error acceptance of direct solves at high Hall parameter (uniform plasma, B_r=20 mT)
  standard    : the standard 16-step run after all sweep fixes
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = json.loads((ROOT/'configs_device/boundary_current_v7.json').read_text())


def sheath_ppc():
    from hallcyl.device import DeviceConfig, run_device
    for ppc in (8, 16, 32, 64):
        r = run_device(DeviceConfig(**{**BASE, 'steps': 240, 'magnetic_refresh_every': 10**6, 'ion_particles_per_cell': ppc}))
        mx = r['metadata']['maxima']; t = r['metadata']['totals']
        print(f"ppc {ppc:3d} impacts {len(r['impacts']):3d} dV/Te {mx['wall_sheath_log_ratio_min']:.3f}-{mx['wall_sheath_log_ratio_max']:.3f}"
              f" flux_factor_max {mx['wall_sheath_flux_factor_max']:.3f} macro_kick_max {mx['wall_sheath_macro_kick_max']:.3f}"
              f" wall_heat_J {t['wall_heat_J']:.4g} wall_exchange_residual_J {t['wall_exchange_residual_J']:.2g}", flush=True)


def direct_gate():
    from scipy.sparse.linalg import spsolve
    from hallcyl.mesh import CylindricalMesh
    from hallcyl.open_transport import HybridElectronCurrent
    mesh = CylindricalMesh(3, 8, 8, .03, .05, .03)
    for rec in ('legacy', 'boundary_constrained', 'compatible_corner'):
        for nu in (1e7, 3e6, 1e6, 1e5):
            B = np.zeros(mesh.shape+(3,)); B[..., 0] = .02
            solver = HybridElectronCurrent(mesh, reconstruction=rec)
            system = solver.assemble(np.full(mesh.shape, 1e17), np.full(mesh.shape, 8.), np.full(mesh.shape, nu), B, np.zeros_like(B), 100.)
            c = solver.assess_candidate(system, spsolve(system.matrix, system.rhs))
            print(f"{rec:20s} nu {nu:.0e} beta {1.76e11*.02/nu:8.1f} rel_l2 {c['true_relative_residual_l2']:.2e}"
                  f" rel_current {c['relative_current_residual']:.2e} terminal {c['relative_terminal_imbalance']:.2e} accepted {c['accepted']}", flush=True)


def standard():
    from hallcyl.device import DeviceConfig, run_device
    md = run_device(DeviceConfig(**BASE))['metadata']; t = md['thrust']; fb = t['force_balance']
    print('thrust_mN %.4f reactions_mN %.4f heavy_ledger_N %.3g P_W %.1f wall_heat_J %.4g dV/Te %.3f-%.3f'
          % (1e3*t['second_half_mean_thrust_N'], 1e3*fb['device_force_from_reactions_N'], fb['heavy_ledger_residual_N'],
             t['mean_terminal_power_W'], md['totals']['wall_heat_J'], md['maxima']['wall_sheath_log_ratio_min'] or float('nan'),
             md['maxima']['wall_sheath_log_ratio_max'] or float('nan')), flush=True)


if __name__ == '__main__':
    {'sheath_ppc': sheath_ppc, 'direct_gate': direct_gate, 'standard': standard}[sys.argv[1]]()
