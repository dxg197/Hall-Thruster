"""Separate truncation error from PDE solution error using analytic phi.

This companion diagnostic never solves a numerical PDE and is not a convergence
claim. It evaluates the implemented constitutive gradient on sampled exact phi,
then compares normal current with independently integrated continuum sources.
"""
from pathlib import Path
import argparse
import json
from time import perf_counter
import numpy as np
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent
from study_boundaries_v7 import (manufactured_cases, integrated_reference_currents,
    source_hashes, digest, write_json, physical_face_gradient, reconstructed_pressure,
    face_rms, STANDARD_LEVELS)


def run(output):
    started=perf_counter(); hashes=source_hashes()
    hashes['scripts/audit_constitutive_gradient_v7.py']=digest(__file__)
    records=[]
    for name in ('tilted','tilted_beta50','tilted_variable_pressure','tilted_insulating_wall'):
        case=manufactured_cases()[name]
        for shape in STANDARD_LEVELS:
            m=CylindricalMesh(*shape,.03,.05,.03)
            n,T,nu,B,_=case.state(m.centers,m)
            ji=case.currents(m.centers,m)[0]
            phi=case.phi_and_gradient(m.centers,m)[0]
            for method in ('legacy','boundary_constrained'):
                s=HybridElectronCurrent(m,reconstruction=method);f=s.faces
                currents=integrated_reference_currents(case,m,f)
                system=s.assemble(n,T,nu,B,ji,case.anode_V,ion_face_current_A=f.split(currents[0]))
                gradient=physical_face_gradient(system,phi)
                exact=case.phi_and_gradient(f.positions_rtheta_z,m)[1]
                pressure=reconstructed_pressure(system)
                pressure_exact=case.state(f.positions_rtheta_z,m)[4]
                face_current=system.face_currents_from_potential(phi)
                wall=f.radial_boundary;active=~wall
                nearwall=(np.isclose(f.positions_rtheta_z[:,0],m.r_centers_m[0])|np.isclose(f.positions_rtheta_z[:,0],m.r_centers_m[-1]))&(f.axis!=0)
                interior=active&~nearwall&~(f.anode|f.cathode)
                row={'case':name,'method':method,'mesh':list(shape),
                     'active_gradient_error_rms_V_m':face_rms(f,gradient-exact,active),
                     'interior_gradient_error_rms_V_m':face_rms(f,gradient-exact,interior),
                     'wall_normal_gradient_error_rms_V_m':face_rms(f,gradient[:,0]-exact[:,0],wall),
                     'wall_tangential_gradient_error_rms_V_m':face_rms(f,gradient[:,1:]-exact[:,1:],wall),
                     'wall_adjacent_transverse_radial_gradient_error_rms_V_m':face_rms(f,gradient[:,0]-exact[:,0],nearwall),
                     'terminal_normal_gradient_error_rms_V_m':face_rms(f,gradient[:,2]-exact[:,2],f.anode|f.cathode),
                     'pressure_force_error_rms_V_m':face_rms(f,pressure-pressure_exact),
                     'total_flux_density_error_rms_A_m2':face_rms(f,(face_current-currents[2])/f.area,active),
                     'current_divergence_max_A':float(np.max(np.abs(f.incidence@face_current))),
                     'algebraic_relative_residual_of_exact_phi':float(np.linalg.norm(system.residual(phi))/np.linalg.norm(system.rhs))}
                records.append(row)
    end=source_hashes();end['scripts/audit_constitutive_gradient_v7.py']=digest(__file__)
    report={'scope':'Analytic-field constitutive consistency diagnostic, separate from the full-PDE manufactured study.',
            'solves_PDE':False,'uses_matrix_for_reference_forcing':False,
            'legacy_wall_gradient_note':'The unused radial-boundary diagnostic slope is not the enforced legacy radial total current.',
            'records':records,'elapsed_s':perf_counter()-started,
            'source_hashes_at_start':hashes,'source_hashes_at_end':end,
            'sources_changed_during_study':[s for s in hashes if hashes[s]!=end[s]]}
    write_json(output,report)
    print(json.dumps({'output':str(output),'records':len(records),'elapsed_s':report['elapsed_s'],
                      'sources_changed':report['sources_changed_during_study']}))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='sample_results/v7_boundaries/standard/constitutive_consistency.json')
    run(parser.parse_args().output)
