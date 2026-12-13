"""Audit physical cell J.E versus paired face work for saved frozen-state phi.

This deliberately does not solve another PDE. It reassembles the unchanged
physical state, requires the saved potential to pass the current acceptance
checks, and records the production recovery metadata plus direct work sums.
An exact paired ledger is not a proof of cell/particle work compatibility.
"""
from pathlib import Path
import argparse
import json
from time import perf_counter
import numpy as np

from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent
from study_boundaries_v7 import (source_hashes, digest, write_json,
                                load_frozen_state, RTOL, ATOL)


def run(directory):
    directory=Path(directory)
    report_path=directory/'device_report.json'
    original=json.loads(report_path.read_text())
    source=source_hashes()
    if source!=original['source_hashes_at_end'] or original['sources_changed_during_study']:
        raise RuntimeError('Saved device report does not match frozen current sources')
    source['scripts/audit_current_recovery_v7.py']=digest(__file__)
    rows=[];start=perf_counter()
    for row in original['records']:
        if row['status']!='accepted':
            raise RuntimeError('Only accepted stored cases can enter the recovery audit')
        artifact=directory/row['artifact']
        if digest(artifact)!=row['artifact_sha256']:
            raise RuntimeError('Stored case arrays changed')
        m=CylindricalMesh(*row['mesh'],.03,.05,.03)
        state,_=load_frozen_state(m)
        solver=HybridElectronCurrent(m,reconstruction=row['method'])
        system=solver.assemble(*state,100.)
        with np.load(artifact) as arrays:
            phi=arrays['potential_V']
            stored_current=arrays['face_current_A']
        current=solver.recover_result(system,phi,rtol=RTOL,atol=ATOL)
        np.testing.assert_allclose(solver.faces.flatten(current.total_face_current_A),stored_current,
                                   rtol=1e-12,atol=1e-12)
        cell_e=float(np.sum(np.einsum('...i,...i->...',current.electron_current_rtheta_z_A_m2,
                                    current.electric_rtheta_z_V_m)*m.volumes_m3))
        cell_i=float(np.sum(np.einsum('...i,...i->...',state[-1],
                                    current.electric_rtheta_z_V_m)*m.volumes_m3))
        face_e=float(np.sum(current.cell_electron_power_W))
        face_i=float(np.sum(current.cell_ion_face_power_W))
        scale=max(abs(current.terminal_power_W),1e-30)
        rows.append({'method':row['method'],'mesh':row['mesh'],'accepted':True,
                     'input_artifact':row['artifact'],'input_artifact_sha256':row['artifact_sha256'],
                     'anode_current_A':current.anode_current_A,
                     'terminal_power_W':current.terminal_power_W,
                     'cell_constitutive_electron_work_W':cell_e,
                     'paired_electron_face_work_W':face_e,
                     'cell_constitutive_minus_face_electron_work_W':cell_e-face_e,
                     'cell_minus_face_electron_work_over_abs_terminal_power':(cell_e-face_e)/scale,
                     'cell_minus_face_electron_work_over_abs_paired_electron_work':(cell_e-face_e)/max(abs(face_e),1e-30),
                     'cell_prescribed_ion_work_W':cell_i,
                     'paired_ion_face_work_W':face_i,
                     'cell_total_minus_paired_total_work_W':cell_e+cell_i-face_e-face_i,
                     'production_recovery_metadata':current.metadata})
    end=source_hashes();end['scripts/audit_current_recovery_v7.py']=digest(__file__)
    report={'scope':'Physical cell-current/electric-field work versus incidence-compatible face work, recovered from stored accepted frozen-state solutions.',
            'solves_PDE':False,'uses_saved_accepted_potential':True,
            'interpretation':'The cell/face discrepancy is a material reconstruction and coupling diagnostic. It is not an algebraic ledger residual and has not been artificially corrected.',
            'records':rows,'input_device_report_sha256':digest(report_path),'elapsed_s':perf_counter()-start,
            'source_hashes_at_start':source,'source_hashes_at_end':end,
            'sources_changed_during_study':[s for s in source if source[s]!=end[s]]}
    write_json(directory/'recovery_work_audit.json',report)
    print(json.dumps({'output':str(directory/'recovery_work_audit.json'),'records':len(rows),
                      'elapsed_s':report['elapsed_s'],'sources_changed':report['sources_changed_during_study']}))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',default='sample_results/v7_boundaries/standard')
    run(parser.parse_args().directory)
