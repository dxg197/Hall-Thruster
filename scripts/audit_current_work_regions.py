"""Localize the frozen-state cell/face electron-work discrepancy without a PDE solve.

This reproduces only the prescribed v5/v7 frozen-state comparison: 100 V,
Ji_z=e*n*1000 m/s, and saved n/Te/nu/B.  It does not diagnose a time-dependent
thruster run or infer experimental accuracy from a conservative work ledger.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from hallcyl.constants import QE
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent


ROOT=Path(__file__).resolve().parents[1]
DEFAULT_RESULTS=ROOT/'sample_results/v7_boundaries/standard'
FROZEN_STATE=ROOT/'sample_results/v5_numerics/initial_current_spatial'


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    paths=['scripts/audit_current_work_regions.py','src/hallcyl/open_transport.py',
           'src/hallcyl/mesh.py','src/hallcyl/constants.py']
    return {name:digest(ROOT/name) for name in paths}


def relative_path(path):
    try:return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:return str(Path(path).resolve())


def audit(mesh_shape=(12,32,32), results=DEFAULT_RESULTS, output=None):
    results=Path(results);name='x'.join(map(str,mesh_shape))
    output=results/'recovery_work_regions.json' if output is None else Path(output)
    start=source_hashes()
    geometry_file=FROZEN_STATE/'external_field_metadata.json'
    state_file=FROZEN_STATE/('plasma_'+name+'.npz')
    cfg=json.loads(geometry_file.read_text())['configuration']
    mesh=CylindricalMesh(*mesh_shape,cfg['r_inner_m'],cfg['r_outer_m'],cfg['length_m'])
    with np.load(state_file) as state:
        n=state['ni_m3'];T=state['Te_eV'];nu=state['nu_s_1'];B=state['magnetic_rtheta_z_T']
    if n.shape!=mesh.shape:raise ValueError('Frozen state has the wrong requested mesh')
    Ji=np.zeros(mesh.shape+(3,));Ji[...,2]=QE*n*1000.
    i,_,k=np.indices(mesh.shape)
    terminal=(k==0)|(k==mesh.nz-1)
    radial=((i==0)|(i==mesh.nr-1))&~terminal
    regions={'terminal_adjacent':terminal,
             'radial_wall_adjacent_excluding_terminals':radial,
             'remaining_interior':~(terminal|radial)}
    inputs={relative_path(p):digest(p) for p in (state_file,geometry_file)}
    rows=[]
    for method in ('legacy','boundary_constrained'):
        potential_file=results/('device_frozen_device_'+method+'_'+name+'.npz')
        inputs[relative_path(potential_file)]=digest(potential_file)
        with np.load(potential_file) as stored:phi=stored['potential_V']
        solver=HybridElectronCurrent(mesh,reconstruction=method)
        system=solver.assemble(n,T,nu,B,Ji,100.)
        # Recovery enforces the actual matrix residual and local face-current
        # continuity.  No solve_assembled, solve, spsolve, or GMRES is called.
        current=solver.recover_result(system,phi)
        cell_work=np.einsum('...i,...i->...',
            current.electron_current_rtheta_z_A_m2,
            current.electric_rtheta_z_V_m)*mesh.volumes_m3
        face_work=current.cell_electron_power_W
        difference=cell_work-face_work
        total_difference=float(difference.sum())
        regional={}
        for region,mask in regions.items():
            gap=float(difference[mask].sum())
            regional[region]={
                'cells':int(mask.sum()),'volume_m3':float(mesh.volumes_m3[mask].sum()),
                'cell_constitutive_electron_work_W':float(cell_work[mask].sum()),
                'allocated_electron_face_work_W':float(face_work[mask].sum()),
                'cell_minus_face_electron_work_W':gap,
                'sum_absolute_cell_work_difference_W':float(np.abs(difference[mask]).sum()),
                'fraction_of_signed_global_work_difference':gap/total_difference if total_difference else None}
        rows.append({'method':method,'mesh':list(mesh.shape),
            'accepted':current.metadata['linear_solver']['accepted'],
            'potential_artifact':relative_path(potential_file),
            'anode_current_A':current.anode_current_A,
            'terminal_power_W':current.terminal_power_W,
            'cell_constitutive_electron_work_W':float(cell_work.sum()),
            'paired_electron_face_work_W':float(face_work.sum()),
            'cell_minus_face_electron_work_W':total_difference,
            'difference_over_abs_terminal_power':total_difference/abs(current.terminal_power_W),
            'difference_over_abs_electron_face_work':total_difference/abs(float(face_work.sum())),
            'regions':regional,
            'regional_sum_minus_global_difference_W':sum(v['cell_minus_face_electron_work_W'] for v in regional.values())-total_difference,
            'axial_plane_work_difference_W':difference.sum(axis=(0,1)).tolist(),
            'radial_shell_work_difference_W':difference.sum(axis=(1,2)).tolist(),
            'true_relative_residual_l2':current.metadata['linear_solver']['true_relative_residual_l2'],
            'relative_current_residual':current.relative_current_residual,
            'terminal_plus_radial_plus_induction_minus_face_work_W':current.metadata['terminal_plus_radial_plus_induction_minus_face_work_W']})
    end=source_hashes()
    report={'scope':'Regional localization of the cell constitutive electron j.E versus allocated face-electron-work discrepancy.',
        'solves_PDE':False,'uses_saved_accepted_potential':True,
        'region_definition':'Exactly one cell layer: axial first/last planes take precedence; radial first/last shells exclude those planes; all other cells are interior. Regions are disjoint and exhaustive.',
        'caution':'Regions describe a signed reconstruction discrepancy, not independently known physical heating error. Opposite-signed local errors can cancel in the global sum. This is not an algebraic port/work residual.',
        'prescribed_state':{'anode_V':100.,'cathode_V':0.,'ion_current_z_A_m2':'e*n_e*1000','radial_total_current_A':0.,'imposed_inductive_E_V_m':None},
        'input_sha256':inputs,'source_sha256_at_start':start,'source_sha256_at_end':end,
        'sources_changed_during_audit':[p for p in start if start[p]!=end[p]],'records':rows}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'report':relative_path(output),'sources_changed_during_audit':report['sources_changed_during_audit'],
        'regional_gap_W':{r['method']:{name:region['cell_minus_face_electron_work_W']
            for name,region in r['regions'].items()} for r in rows}},indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mesh',type=int,nargs=3,default=(12,32,32))
    parser.add_argument('--results',type=Path,default=DEFAULT_RESULTS)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    audit(tuple(args.mesh),args.results,args.output)
