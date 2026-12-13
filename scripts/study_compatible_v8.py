"""v8 work-consistency diagnosis and compatible-scheme sensitivity study.

    PYTHONPATH=src python scripts/study_compatible_v8.py --output results/v8_study/compatible_sensitivity

1. Work decomposition (the diagnosis behind the v8 scheme).  For the frozen
   device state, the paired electron face work is split into its symmetric
   normal-normal, symmetric off-diagonal and skew (Hall) parts, and the cell
   constitutive work into symmetric and Hall-pressure parts.  This locates
   the v7 cell/face mismatch.
2. Sensitivity of the compatible scheme to its numerical choices
   (stabilization coefficient, terminal tangential rule) on the same grids.
No physical coefficient is tuned; every solve uses the unchanged state,
tolerances and direct solver, and must pass the production acceptance gates.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.study_boundaries_v7 import load_frozen_state  # noqa: E402
from hallcyl.mesh import CylindricalMesh  # noqa: E402
from hallcyl.open_transport import HybridElectronCurrent  # noqa: E402

SOURCES = ('src/hallcyl/open_transport.py', 'src/hallcyl/compatible_current.py',
           'scripts/study_boundaries_v7.py', 'scripts/study_compatible_v8.py')
GRIDS = ((6, 16, 16), (9, 24, 24), (12, 32, 32))


def hashes():
    return {s: sha256((ROOT / s).read_bytes()).hexdigest() for s in SOURCES}


def solve(grid, method, options=None):
    mesh = CylindricalMesh(*grid, .03, .05, .03)
    solver = HybridElectronCurrent(mesh, reconstruction=method, compatible_options=options)
    (n, T, nu, B, Ji), _ = load_frozen_state(mesh)
    system = solver.assemble(n, T, nu, B, Ji, 100.)
    result = solver.solve_assembled(system, linear_solver='direct', rtol=1e-10, atol=1e-14)
    return mesh, solver, system, result


def decomposition(grid, method):
    mesh, solver, system, res = solve(grid, method)
    f = solver.faces; phi = res.potential_V.ravel()
    paired = float(np.sum(res.cell_electron_power_W))
    E = res.electric_rtheta_z_V_m.reshape(-1, 3); sig = res.conductivity_S_m.reshape(-1, 3, 3)
    V = mesh.volumes_m3.ravel(); je = res.electron_current_rtheta_z_A_m2.reshape(-1, 3)
    cs = .5 * (sig + sig.transpose(0, 2, 1)); ck = .5 * (sig - sig.transpose(0, 2, 1))
    force = np.einsum('nij,nj->ni', np.linalg.inv(sig), je)  # E + pressure, recovered
    out = {'grid': list(grid), 'method': method, 'anode_current_A': res.anode_current_A,
           'paired_electron_work_W': paired,
           'cell_constitutive_work_W': float(np.sum(np.einsum('ni,ni->n', je, E) * V)),
           'cell_symmetric_work_W': float(np.sum(np.einsum('ni,nij,nj->n', E, cs, force) * V)),
           'cell_hall_pressure_work_W': float(np.sum(np.einsum('ni,nij,nj->n', E, ck, force) * V))}
    out['cell_minus_paired_relative'] = (out['cell_constitutive_work_W'] - paired) / paired
    if method != 'compatible_corner':
        # Face-local decomposition of the paired work (valid where face
        # current = face tensor row . face force, i.e. the v5-v7 schemes).
        g = system.face_potential_gradient(phi); P = system.pressure_force_V_m
        sf = system.face_conductivity_S_m; idx = np.arange(f.nfaces); ax = f.axis
        ss = .5 * (sf + sf.transpose(0, 2, 1)); sk = .5 * (sf - sf.transpose(0, 2, 1))
        nn = np.zeros_like(ss); nn[idx, ax, ax] = ss[idx, ax, ax]
        act = ~f.radial_boundary
        emf = -(f.D @ phi + system.boundary_gradient_V_m) * f.distance

        def work(tensor, vector):
            return float(np.sum(np.where(act, f.area * np.einsum('ij,ij->i', tensor[idx, ax, :], vector) * emf, 0.)))
        out.update({'face_symmetric_normal_normal_W': work(nn, -g + P),
                    'face_symmetric_off_diagonal_W': work(ss - nn, -g + P),
                    'face_hall_W': work(sk, -g + P)})
    else:
        out['compatible_work_audit'] = res.metadata['compatible_work_audit']
    return out


def sensitivity(grid, options):
    _, _, _, res = solve(grid, 'compatible_corner', options)
    paired = float(np.sum(res.cell_electron_power_W))
    cell = paired + float(res.metadata['cell_constitutive_minus_face_electron_work_W'])
    a = res.metadata['compatible_work_audit']
    return {'grid': list(grid), 'options': options, 'anode_current_A': res.anode_current_A,
            'paired_electron_work_W': paired, 'cell_constitutive_work_W': cell,
            'cell_minus_paired_relative': (cell - paired) / paired,
            'stabilization_work_W': a['stabilization_work_W'],
            'boundary_corner_work_W': a['boundary_corner_work_W'],
            'identity_residual_W': a['compatible_identity_residual_W']}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, default=ROOT / 'results' / 'v8_study' / 'compatible_sensitivity')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter(); before = hashes()
    report = {'scope': 'Frozen device state (v5 cache); numerical diagnostics, not hardware predictions.',
              'environment': {'python': platform.python_version(), 'platform': platform.platform()},
              'source_hashes_at_start': before, 'decomposition': [], 'sensitivity': []}
    for grid in GRIDS:
        for method in ('legacy', 'boundary_constrained', 'compatible_corner'):
            row = decomposition(grid, method); report['decomposition'].append(row)
            print(json.dumps({k: row[k] for k in ('grid', 'method', 'anode_current_A', 'cell_minus_paired_relative')}), flush=True)
    variants = [{'stabilization': .25}, {'stabilization': 1.}, {'stabilization': 4.},
                {'terminal_tangential': 'zero'}]
    for grid in GRIDS:
        for options in variants:
            row = sensitivity(grid, options); report['sensitivity'].append(row)
            print(json.dumps({k: row[k] for k in ('grid', 'options', 'anode_current_A', 'cell_minus_paired_relative')}), flush=True)
    report['source_hashes_at_end'] = hashes()
    report['sources_changed'] = [s for s in before if before[s] != report['source_hashes_at_end'][s]]
    report['elapsed_s'] = perf_counter() - start
    (args.output / 'compatible_v8_report.json').write_text(json.dumps(report, indent=1, allow_nan=False) + '\n')
    print(json.dumps({'output': str(args.output), 'elapsed_s': report['elapsed_s'],
                      'sources_changed': report['sources_changed']}), flush=True)


if __name__ == '__main__':
    main()
