"""Prescribed-state spatial study; not a complete thruster convergence test.

Run from the project root with PYTHONPATH=src.  Every plasma mesh samples the
same cached 16 x 8 x 20 finite-winding-pack/material magnetic solution.  There
are no particles, random draws, time evolution, ML, or plasma self-field here.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from hallcyl.constants import ME, QE
from hallcyl.device import DeviceConfig, DeviceMagnetics
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent
from hallcyl.xenon import XenonRates


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'sample_results' / 'v5_numerics' / 'initial_current_spatial'


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def periodic_interpolator(mesh, values):
    padded = np.concatenate([values[:, -1:], values, values[:, :1]], axis=1)
    theta = np.r_[mesh.theta_centers_rad[-1] - 2*np.pi,
                  mesh.theta_centers_rad, mesh.theta_centers_rad[0] + 2*np.pi]
    return RegularGridInterpolator((mesh.r_centers_m, theta, mesh.z_centers_m),
                                   padded, bounds_error=True)


def weighted_rms(mesh, values):
    x = np.asarray(values)
    if x.ndim == 4:
        x = np.sum(x*x, axis=-1)
    else:
        x = x*x
    return float(np.sqrt(np.sum(mesh.volumes_m3*x)/mesh.volume_m3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-finest', action='store_true')
    parser.add_argument('--diagnostic-levels', action='store_true',
                        help='Fixed 16-theta radial/axial isolation; writes a separate report')
    parser.add_argument('--rebuild-field', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = DeviceConfig(nr=3, ntheta=8, nz=8, magnetic_nr=16, magnetic_nz=20,
                       plasma_self_magnetic_field=False)
    sources = ['src/hallcyl/open_transport.py', 'src/hallcyl/mesh.py',
               'src/hallcyl/device.py', 'src/hallcyl/material_magnetics.py',
               'src/hallcyl/windings.py', 'src/hallcyl/constants.py', 'src/hallcyl/xenon.py',
               'src/hallcyl/data/xenon_rates.json', 'scripts/study_initial_current_spatial.py']
    hashes_start = {s: digest(ROOT/s) for s in sources if (ROOT/s).exists()}
    cache = OUT/'external_field_16x8x20.npz'
    cache_info = OUT/'external_field_metadata.json'
    if args.rebuild_field or not cache.exists():
        start = perf_counter()
        magnetics = DeviceMagnetics(cfg)
        magnetics.refresh(np.zeros(cfg.mesh.shape+(3,)), 2., 293.15)
        external = magnetics.mesh
        B_external = magnetics.result.magnetic_rtheta_z_T
        np.savez_compressed(cache, magnetic_rtheta_z_T=B_external,
                            r_centers_m=external.r_centers_m,
                            theta_centers_rad=external.theta_centers_rad,
                            z_centers_m=external.z_centers_m)
        field_metadata = {'source': 'DeviceMagnetics finite winding pack plus illustrative nonlinear core',
                          'configuration': asdict(cfg), 'external_mesh': asdict(external),
                          'plasma_z_offset_m': .02, 'coil_current_A': 2.,
                          'core_temperature_K': 293.15, 'plasma_self_field': False,
                          'computed_once_elapsed_s': perf_counter()-start,
                          'solver_metadata': magnetics.last_metadata,
                          'source_hashes': hashes_start, 'cache_sha256': digest(cache)}
        write_json(cache_info, field_metadata)
    else:
        field_metadata = json.loads(cache_info.read_text())
        external = CylindricalMesh(**field_metadata['external_mesh'])
        B_external = np.load(cache)['magnetic_rtheta_z_T']
        if digest(cache) != field_metadata['cache_sha256']:
            raise RuntimeError('The shared magnetic cache changed')
        if field_metadata['configuration'] != asdict(cfg):
            raise RuntimeError('Cached field configuration differs; rebuild explicitly')
    B_interpolation = periodic_interpolator(external, B_external)
    levels = [(2,8,4), (3,8,8), (6,16,16), (9,24,24)]
    if args.include_finest:
        levels += [(12,32,32)]
    if args.diagnostic_levels:
        levels = [(6,16,16), (6,16,32), (12,16,16), (12,16,32)]
    report_name = 'diagnostic_report.json' if args.diagnostic_levels else 'report.json'
    rates = XenonRates()
    elastic_rate = float(rates.rate('elastic', np.array(8.)))
    records = []; previous = None
    for shape in levels:
        begin = perf_counter()
        mesh = CylindricalMesh(*shape, cfg.r_inner_m, cfg.r_outer_m, cfg.length_m)
        xyz = mesh.centers.copy(); xyz[...,2] += .02
        B = B_interpolation(xyz)
        modulation = 1+.15*np.cos(mesh.centers[...,1])
        ni = 1e17*modulation; nn = 5e18*modulation
        Te = np.full(mesh.shape, 8.)
        omega = QE*np.linalg.norm(B,axis=-1)/ME
        nu = np.maximum(nn*elastic_rate + .02*omega, 1e5)
        Ji = np.zeros(mesh.shape+(3,)); Ji[...,2] = QE*ni*1000.
        solver = HybridElectronCurrent(mesh)
        current = solver.solve(ni, Te, nu, B, Ji, 100.)
        elapsed = perf_counter()-begin
        f = solver.faces
        face_I = f.flatten(current.total_face_current_A)
        div = f.incidence@face_I
        bf = f.vector_faces(B)
        nuf = f.scalar_faces(nu)
        betaf = QE*np.linalg.norm(bf,axis=-1)/(ME*nuf)
        beta = omega/nu
        ipar = current.face_conductivity_S_m[:,2,2]
        emf = -(f.D@current.potential_V.ravel()+f.boundary_gradient(100.,0.))*f.distance
        electron_work = float(np.sum(current.cell_electron_power_W))
        ion_work = float(np.sum(current.cell_ion_face_power_W))
        name = 'x'.join(map(str,shape))
        rec = {'mesh': list(shape), 'cells': int(np.prod(shape)),
               'plasma_dr_m': mesh.dr_m, 'plasma_dtheta_rad': mesh.dtheta_rad,
               'plasma_dz_m': mesh.dz_m, 'elapsed_s': elapsed,
               'anode_current_A': current.anode_current_A,
               'cathode_current_A': current.cathode_current_A,
               'ion_terminal_current_A': float(np.sum((f.vector_faces(Ji)[:,2]*f.area)[f.anode])),
               'potential_volume_rms_V': weighted_rms(mesh,current.potential_V),
               'potential_min_V': float(current.potential_V.min()),
               'potential_max_V': float(current.potential_V.max()),
               'electric_volume_rms_V_m': weighted_rms(mesh,current.electric_rtheta_z_V_m),
               'electron_temperature_min_eV': float(Te.min()),
               'electron_temperature_max_eV': float(Te.max()),
               'terminal_work_W': current.terminal_power_W,
               'electron_face_work_W': electron_work, 'ion_face_work_W': ion_work,
               'terminal_minus_face_work_W': current.terminal_power_W-electron_work-ion_work,
               'current_divergence_max_A': float(np.max(np.abs(div))),
               'current_divergence_volume_rms_A_m3': weighted_rms(mesh,div.reshape(mesh.shape)/mesh.volumes_m3),
               'relative_current_residual': current.relative_current_residual,
               'terminal_current_mismatch_A': current.anode_current_A-current.cathode_current_A,
               'B_volume_rms_T': weighted_rms(mesh,B),
               'B_component_min_T': np.min(B,axis=(0,1,2)).tolist(),
               'B_component_max_T': np.max(B,axis=(0,1,2)).tolist(),
               'hall_parameter_min': float(beta.min()), 'hall_parameter_max': float(beta.max()),
               'conductivity_parallel_perpendicular_ratio_max': float(1+np.max(beta**2)),
               'anode_face_hall_parameter_min': float(betaf[f.anode].min()),
               'anode_face_hall_parameter_max': float(betaf[f.anode].max()),
               'anode_face_axial_conductivity_min_S_m': float(ipar[f.anode].min()),
               'anode_face_axial_conductivity_max_S_m': float(ipar[f.anode].max()),
               'anode_face_normal_current_density_min_A_m2': float((face_I/f.area)[f.anode].min()),
               'anode_face_normal_current_density_max_A_m2': float((face_I/f.area)[f.anode].max()),
               'anode_axial_potential_gradient_min_V_m': float((-emf/f.distance)[f.anode].min()),
               'anode_axial_potential_gradient_max_V_m': float((-emf/f.distance)[f.anode].max()),
               'boundary_conditions': {'anode_V':100.,'cathode_V':0.,'radial_total_current_A':0.,'theta':'full 2pi periodic'},
               'metadata': current.metadata}
        if previous is not None and all(a >= b for a,b in zip(mesh.shape,previous[0].shape)):
            pm, pc = previous
            comparison = periodic_interpolator(mesh,current.potential_V)(pm.centers)
            rec['successive_current_relative_change'] = abs(current.anode_current_A-records[-1]['anode_current_A'])/abs(current.anode_current_A)
            rec['potential_difference_at_previous_centers_rms_V'] = weighted_rms(pm,comparison-pc.potential_V)
            rec['potential_difference_at_previous_centers_relative'] = rec['potential_difference_at_previous_centers_rms_V']/weighted_rms(pm,comparison)
        np.savez_compressed(OUT/f'plasma_{name}.npz',potential_V=current.potential_V,
                            electric_rtheta_z_V_m=current.electric_rtheta_z_V_m,
                            magnetic_rtheta_z_T=B, ni_m3=ni, nn_m3=nn, Te_eV=Te, nu_s_1=nu,
                            face_current_A=face_I, face_positions_rtheta_z=f.positions_rtheta_z,
                            face_axis=f.axis, face_area_m2=f.area,
                            anode_mask=f.anode,cathode_mask=f.cathode,
                            face_conductivity_S_m=current.face_conductivity_S_m)
        records.append(rec); previous = (mesh,current)
        print(json.dumps({k:rec[k] for k in ['mesh','anode_current_A','potential_volume_rms_V',
                         'relative_current_residual','terminal_minus_face_work_W','elapsed_s']}),flush=True)
        report = {'scope':'Initial prescribed-state electron current spatial sensitivity only; not full-device convergence or magnetic-grid convergence',
                  'physics': {'ni_m3':'1e17*(1+.15*cos(theta))','nn_m3':'5e18*(1+.15*cos(theta))',
                              'Te_eV':8.,'nu_s_1':'max(nn*k_elastic(Te)+.02*e*|B|/me,1e5)',
                              'elastic_rate_m3_s':elastic_rate,'ion_current_z_A_m2':'e*ni*1000',
                              'anode_voltage_V':100.,'MC':False,'self_B':False,'time_evolution':False},
                  'external_field_cache_sha256':digest(cache),'field_metadata_file':cache_info.name,
                  'source_hashes_at_start':hashes_start,'records':records}
        write_json(OUT/report_name,report)
    hashes_end={s:digest(ROOT/s) for s in hashes_start}
    report['source_hashes_at_end']=hashes_end
    report['sources_changed_during_study']=[s for s in hashes_start if hashes_start[s]!=hashes_end[s]]
    write_json(OUT/report_name,report)


if __name__ == '__main__':
    main()
