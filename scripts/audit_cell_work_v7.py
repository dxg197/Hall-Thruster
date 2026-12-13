"""Compare saved cell and face electrical-work reconstructions independently.

No fields or currents are solved again. The saved accepted cell electric
field and electron face current are used exactly as exported. The local
conductivity is independently obtained by a 3x3 electron momentum inversion.
The production scalar-gradient operators are used deliberately to reproduce
the meaning of its cell constitutive diagnostic, not a new physical model.

This audit reports discrepancies between numerical reconstructions. Neither
one is declared the known physical heating truth merely by closing a ledger.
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

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hallcyl.constants import QE, ME
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import OpenCylindricalFaces, BoundaryConstrainedReconstruction
from scripts.study_boundaries_v7 import (
    ROOT, SOURCE_FILES, STANDARD_LEVELS, METHODS,
    ManufacturedCase, load_frozen_state, manufactured_cases,
)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def momentum_conductivity(density_m3, frequency_s_1, magnetic_T):
    """Invert (m nu/(e^2 n) I - [B cross]/(e n)) J = E + grad(p)/(e n)."""
    n = np.asarray(density_m3, dtype=float)
    nu = np.asarray(frequency_s_1, dtype=float)
    B = np.asarray(magnetic_T, dtype=float)
    shape = np.broadcast_shapes(n.shape, nu.shape, B.shape[:-1])
    n = np.broadcast_to(n, shape)
    nu = np.broadcast_to(nu, shape)
    B = np.broadcast_to(B, shape+(3,))
    cross = np.zeros(shape+(3,3))
    cross[...,0,1] = -B[...,2]; cross[...,0,2] = B[...,1]
    cross[...,1,0] = B[...,2]; cross[...,1,2] = -B[...,0]
    cross[...,2,0] = -B[...,1]; cross[...,2,1] = B[...,0]
    momentum = (ME*nu/(QE**2*n))[...,None,None]*np.eye(3)-cross/(QE*n)[...,None,None]
    return np.linalg.inv(momentum)


def fraction(numerator, denominator):
    return None if denominator == 0 else float(numerator/abs(denominator))


def audit_case(stem, directory):
    path = directory/(stem+'.json')
    artifact = directory/(stem+'.npz')
    record = json.loads(path.read_text())
    if record['status'] != 'accepted' or record.get('sources_changed_during_case'):
        raise ValueError(f'{stem}: case is not accepted with stable sources')
    source_mismatches = [name for name, value in record['source_hashes_at_start'].items()
                         if digest(ROOT/name) != value]
    if source_mismatches:
        raise ValueError(f'{stem}: source snapshot mismatch: {source_mismatches}')
    artifact_hash = digest(artifact)
    if artifact_hash != record['artifact_sha256']:
        raise ValueError(f'{stem}: NPZ does not match the accepted case record')
    with np.load(artifact) as values:
        phi = values['potential_V'].copy()
        E = values['electric_rtheta_z_V_m'].copy()
        gradient = values['face_potential_gradient_V_m'].copy()
        electron_I = values['electron_face_current_A'].copy()
        total_I = values['face_current_A'].copy()
    mesh = CylindricalMesh(*record['mesh'], .03, .05, .03)
    f = OpenCylindricalFaces(mesh)
    if record['suite'] == 'device':
        (n, T, nu, B, _), _ = load_frozen_state(mesh)
        anode = 100.
    else:
        case = ManufacturedCase(**record['input']['manufactured_case'])
        n, T, nu, B, _ = case.state(mesh.centers, mesh)
        anode = case.anode_V
    reconstruction = (BoundaryConstrainedReconstruction(f)
                      if record['method'] == 'boundary_constrained' else None)
    if reconstruction is None:
        pressure = f.cell_gradient(np.log(n))*T[...,None]+f.cell_gradient(T)
    else:
        zero = np.zeros(f.nfaces)
        pressure = reconstruction.cell_gradient(reconstruction.free_normal, zero, np.log(n))*T[...,None]
        pressure += reconstruction.cell_gradient(reconstruction.free_normal, zero, T)
    sigma = momentum_conductivity(n, nu, B)
    je = np.einsum('...ij,...j->...i', sigma, E+pressure)
    cell_power = np.einsum('...i,...i->...', je, E)*mesh.volumes_m3

    # The saved study has no imposed induction and zero total radial current.
    # Retain separate electron/ion radial work, which can be nonzero even when
    # their total vanishes. The traced boundary is the plasma-side trace.
    emf = -(f.D@phi.ravel()+f.boundary_gradient(anode, 0.))*f.distance
    if reconstruction is not None:
        trace = reconstruction.wall_potential(phi, gradient)
        for indices, sign in ((f.right, 1.), (f.left, -1.)):
            mask = f.radial_boundary & (indices >= 0)
            emf[mask] = sign*(trace[mask]-phi.ravel()[indices[mask]])
    face_electron_power = electron_I*emf
    pe_cell = float(cell_power.sum())
    pe_face = float(face_electron_power.sum())
    pi_face = float(np.dot(total_I-electron_I, emf))
    paired_total = pe_face+pi_face
    terminal = float(record['terminal_work_W'])
    normal_work = float(np.dot(-total_I*gradient[np.arange(f.nfaces), f.axis], f.distance))
    delta = pe_cell-pe_face
    return {
        'case': record['case'], 'suite': record['suite'], 'method': record['method'],
        'mesh': record['mesh'], 'operator_version': record['operator_version'],
        'cell_constitutive_electron_power_W': pe_cell,
        'paired_electron_power_W': pe_face,
        'paired_ion_power_W': pi_face,
        'paired_total_power_W': paired_total,
        'terminal_power_W': terminal,
        'cell_minus_paired_electron_power_W': delta,
        'paired_electron_normalization_abs_W': abs(pe_face),
        'terminal_normalization_abs_W': abs(terminal),
        'difference_fraction_of_abs_paired_electron_power': fraction(delta, pe_face),
        'difference_fraction_of_abs_terminal_power': fraction(delta, terminal),
        'constitutive_normal_gradient_total_power_W': normal_work,
        'normal_gradient_minus_paired_total_power_W': normal_work-paired_total,
        'normal_gradient_difference_fraction_of_abs_terminal_power': fraction(normal_work-paired_total, terminal),
        'paired_total_minus_recorded_paired_total_W': paired_total-record['paired_face_work_W'],
        'paired_total_minus_terminal_W': paired_total-terminal,
        'normal_work_difference_minus_recorded_difference_W': normal_work-paired_total-record['constitutive_normal_vs_paired_total_work_W'],
        'manufactured_potential_relative_error': record.get('potential_error_relative'),
        'manufactured_electron_flux_relative_error': record.get('electron_flux_error_relative'),
        'hall_parameter_max': record['hall_parameter_max'],
        'parallel_perpendicular_conductivity_ratio_max': record['parallel_perpendicular_conductivity_ratio_max'],
        'case_record': str(path.relative_to(ROOT)),
        'case_record_sha256': digest(path),
        'saved_field_artifact': str(artifact.relative_to(ROOT)),
        'saved_field_artifact_sha256': artifact_hash,
        'case_source_hashes': record['source_hashes_at_start'],
        'case_sources_match_current': True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='sample_results/v7_boundaries/standard')
    parser.add_argument('--output', default='sample_results/v7_boundaries/standard/independent_cell_work_audit.json')
    args = parser.parse_args()
    directory = Path(args.input)
    if not directory.is_absolute(): directory = ROOT/directory
    output = Path(args.output)
    if not output.is_absolute(): output = ROOT/output
    tracked = SOURCE_FILES+('scripts/audit_cell_work_v7.py',)
    start_hashes = {name: digest(ROOT/name) for name in tracked}
    started = perf_counter()
    stems = []
    for shape in STANDARD_LEVELS:
        for method in METHODS:
            stems.append('device_frozen_device_'+method+'_'+'x'.join(map(str, shape)))
    finest = 'x'.join(map(str, STANDARD_LEVELS[-1]))
    for name in manufactured_cases():
        for method in METHODS:
            stems.append('manufactured_'+name+'_'+method+'_'+finest)
    rows = [audit_case(stem, directory) for stem in stems]
    # This optional comparison is an independent confirmation of definitions,
    # not an input to either independently reconstructed power value.
    production_crosscheck = None
    production_path = directory/'recovery_work_audit.json'
    if production_path.exists():
        production = json.loads(production_path.read_text())
        lookup = {(r['method'], tuple(r['mesh'])): r for r in production['records']}
        comparisons = []
        for row in rows:
            if row['suite'] != 'device': continue
            reference = lookup[(row['method'], tuple(row['mesh']))]
            if reference['input_artifact_sha256'] != row['saved_field_artifact_sha256']:
                raise ValueError('Production comparison does not reference the same saved field artifact')
            comparisons.append({
                'method': row['method'], 'mesh': row['mesh'],
                'cell_electron_power_difference_W': row['cell_constitutive_electron_power_W']-reference['cell_constitutive_electron_work_W'],
                'paired_electron_power_difference_W': row['paired_electron_power_W']-reference['paired_electron_face_work_W'],
                'work_discrepancy_difference_W': row['cell_minus_paired_electron_power_W']-reference['cell_constitutive_minus_face_electron_work_W'],
            })
        production_crosscheck = {
            'production_audit': str(production_path.relative_to(ROOT)),
            'production_audit_sha256': digest(production_path),
            'matched_device_rows': len(comparisons), 'comparisons': comparisons,
            'max_abs_cell_electron_power_difference_W': max(abs(r['cell_electron_power_difference_W']) for r in comparisons),
            'max_abs_paired_electron_power_difference_W': max(abs(r['paired_electron_power_difference_W']) for r in comparisons),
            'max_abs_work_discrepancy_difference_W': max(abs(r['work_discrepancy_difference_W']) for r in comparisons),
        }
    end_hashes = {name: digest(ROOT/name) for name in tracked}
    if start_hashes != end_hashes:
        raise RuntimeError('Audit source changed during the read-only comparison')
    report = {
        'scope': 'Independent conductivity and power audit of saved accepted fields; no new solve or model correction.',
        'certifies_physical_heating_accuracy': False,
        'known_true_heating_error': False,
        'temperature_and_pressure_gradients': 'Production scalar-gradient reconstruction used to match the reported cell constitutive diagnostic.',
        'conductivity': 'Independent inversion of the dimensional 3x3 electron momentum matrix, not production electron_conductivity.',
        'cell_power_definition': 'sum_cells[(sigma_cell*(E_cell+pressure_cell)) dot E_cell * cell_volume]',
        'paired_power_definition': 'sum_faces[electron_current_A * oriented potential_drop_V], including the reconstructed plasma-side radial trace for boundary_constrained.',
        'normal_gradient_work_definition': 'sum_faces[-total_current_A * physical_normal_gradient_V_m * face_distance_m]; distinct from both cell constitutive and paired electron work.',
        'zero_denominator_policy': 'Return null for a fractional diagnostic if its denominator is exactly zero; retain all absolute powers.',
        'notes': [
            'The manufactured tests use artificial signed ion currents. Electron and ion powers may largely cancel; electron and terminal normalizations are therefore reported separately.',
            'Exact paired total-to-terminal closure does not establish equality with local constitutive heating or particle electric work.',
            'Neither the cell nor the face reconstruction is declared the true continuum heating solely by this comparison.',
            'The study has no particles, time evolution, imposed induction, plasma self magnetic field, or resolved sheath.',
        ],
        'rows': rows, 'case_count': len(rows),
        'production_metadata_crosscheck': production_crosscheck,
        'source_hashes_at_start': start_hashes, 'source_hashes_at_end': end_hashes,
        'source_unchanged_during_audit': True,
        'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'platform': platform.platform()},
        'wall_clock_seconds': perf_counter()-started,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'case_count': len(rows), 'output': str(output.relative_to(ROOT)),
                      'source_unchanged_during_audit': True}))


if __name__ == '__main__':
    main()
