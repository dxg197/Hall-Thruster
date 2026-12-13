"""Independent continuum and frozen-state audit of the v7 current boundaries.

The manufactured ion current is integrated from an analytic continuum field.
It never comes from the discrete matrix or a reference numerical potential.
Every method sees identical physical arrays, tolerances, and face sources.
There are no particles, time evolution, plasma self fields, or learned models.
Each numerical case runs in a subprocess with an explicit wall-time bound.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import RegularGridInterpolator

from hallcyl.constants import ME, QE
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent
from hallcyl.xenon import XenonRates

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / 'sample_results' / 'v7_boundaries'
CACHE_DIR = ROOT / 'sample_results' / 'v5_numerics' / 'initial_current_spatial'
SOURCE_FILES = ('scripts/study_boundaries_v7.py', 'src/hallcyl/open_transport.py',
                'src/hallcyl/compatible_current.py',
                'src/hallcyl/mesh.py', 'src/hallcyl/constants.py',
                'src/hallcyl/xenon.py', 'src/hallcyl/data/xenon_rates.json')
STANDARD_LEVELS = ((3,8,8), (6,16,16), (9,24,24), (12,32,32))
DIRECTIONAL_LEVELS = ((6,16,32), (12,16,16), (12,16,32))
METHODS = ('legacy', 'boundary_constrained', 'compatible_corner')
RTOL = 1e-10
ATOL = 1e-14


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    return {name: digest(ROOT/name) for name in SOURCE_FILES}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def array_digest(*arrays):
    h = sha256()
    for array in arrays:
        x = np.ascontiguousarray(array, dtype=np.float64)
        h.update(str(x.shape).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def weighted_rms(mesh, values):
    x = np.asarray(values)
    if x.shape[:3] != mesh.shape:
        raise ValueError('Cell field does not match mesh')
    squared = x*x if x.ndim == 3 else np.sum(x*x, axis=-1)
    return float(np.sqrt(np.sum(mesh.volumes_m3*squared)/mesh.volume_m3))


def face_rms(faces, values, mask=None):
    x = np.asarray(values)
    weight = faces.area*faces.distance
    if mask is None:
        mask = np.ones(faces.nfaces, dtype=bool)
    if not np.any(mask):
        return None
    squared = x*x if x.ndim == 1 else np.sum(x*x, axis=-1)
    return float(np.sqrt(np.dot(weight[mask], squared[mask])/np.sum(weight[mask])))


def periodic_interpolator(mesh, values):
    theta = np.r_[mesh.theta_centers_rad[-1]-2*np.pi,
                  mesh.theta_centers_rad, mesh.theta_centers_rad[0]+2*np.pi]
    padded = np.concatenate([values[:,-1:], values, values[:,:1]], axis=1)
    return RegularGridInterpolator((mesh.r_centers_m, theta, mesh.z_centers_m),
                                   padded, bounds_error=True)


@dataclass(frozen=True)
class ManufacturedCase:
    name: str
    B_rtheta_z_T: tuple = (.01, 0., .003)
    collision_frequency_s_1: float = 1e8
    variable_state: bool = False
    insulating_wall_potential: bool = False
    anode_V: float = 30.
    perturbation_V: float = 2.
    azimuthal_mode: int = 2
    through_current_density_A_m2: float = 1000.
    density_m3: float = 1e17
    temperature_eV: float = 5.

    def phi_and_gradient(self, coordinates, mesh):
        r, theta, z = np.moveaxis(np.asarray(coordinates), -1, 0)
        width = mesh.r_outer_m-mesh.r_inner_m
        u = (r-mesh.r_inner_m)/width
        s = z/mesh.length_m
        if self.insulating_wall_potential:
            # Choose d(phi)/dr so sigma_rr*d(phi)/dr + sigma_rz*d(phi)/dz = 0
            # on both cylindrical walls. This has a nonzero radial E at the wall.
            sigma = continuum_conductivity(np.array(self.density_m3),
                       np.array(self.collision_frequency_s_1), np.array(self.B_rtheta_z_T))
            a = sigma[0,2]/sigma[0,0]
            f = width*(2*u**3-3*u**2+u)
            fp = 6*u**2-6*u+1
            h = 1-3*s**2+2*s**3
            hp = (-6*s+6*s**2)/mesh.length_m
            hpp = (-6+12*s)/mesh.length_m**2
            phi = self.anode_V*(h-a*f*hp)
            gradient = np.stack([-self.anode_V*a*fp*hp, np.zeros_like(r),
                                 self.anode_V*(hp-a*f*hpp)], axis=-1)
            return phi, gradient
        m = self.azimuthal_mode
        A = self.perturbation_V
        cu, su = np.cos(np.pi*u), np.sin(np.pi*u)
        cs, ss = np.cos(np.pi*s), np.sin(np.pi*s)
        ct, st = np.cos(m*theta), np.sin(m*theta)
        phi = self.anode_V*(1-s)+A*cu*ct*ss
        gradient = np.stack([-A*np.pi/width*su*ct*ss,
                             -A*m/r*cu*st*ss,
                             -self.anode_V/mesh.length_m+A*np.pi/mesh.length_m*cu*ct*cs], axis=-1)
        return phi, gradient

    def state(self, coordinates, mesh):
        r, theta, z = np.moveaxis(np.asarray(coordinates), -1, 0)
        shape = r.shape
        n = np.full(shape, self.density_m3)
        T = np.full(shape, self.temperature_eV)
        pressure = np.zeros(shape+(3,))
        if self.variable_state:
            width = mesh.r_outer_m-mesh.r_inner_m
            u = (r-mesh.r_inner_m)/width
            s = z/mesh.length_m
            cu, su = np.cos(np.pi*u), np.sin(np.pi*u)
            c2u, s2u = np.cos(2*np.pi*u), np.sin(2*np.pi*u)
            cs, ss = np.cos(2*np.pi*s), np.sin(2*np.pi*s)
            ct, st = np.cos(theta), np.sin(theta)
            n = self.density_m3*np.exp(.12*cu*ct*cs)
            T = self.temperature_eV*(1+.10*c2u*st*cs)
            grad_log_n = .12*np.stack([-np.pi/width*su*ct*cs,
                                      -cu*st*cs/r,
                                      -2*np.pi/mesh.length_m*cu*ct*ss], axis=-1)
            grad_T = .10*self.temperature_eV*np.stack([-2*np.pi/width*s2u*st*cs,
                                                      c2u*ct*cs/r,
                                                      -2*np.pi/mesh.length_m*c2u*st*ss], axis=-1)
            pressure = T[...,None]*grad_log_n+grad_T
        nu = np.full(shape, self.collision_frequency_s_1)
        B = np.broadcast_to(self.B_rtheta_z_T, shape+(3,)).copy()
        return n, T, nu, B, pressure

    def currents(self, coordinates, mesh):
        _, gradient = self.phi_and_gradient(coordinates, mesh)
        n, _, nu, B, pressure = self.state(coordinates, mesh)
        sigma = continuum_conductivity(n, nu, B)
        electron = np.einsum('...ij,...j->...i', sigma, -gradient+pressure)
        total = np.zeros_like(electron)
        total[...,2] = self.through_current_density_A_m2
        ion = total-electron
        return ion, electron, total


def continuum_conductivity(n, nu, B):
    """Independent 3x3 momentum inversion, not the production tensor formula.

    The electron-current equation is (I - e/(me*nu) [B cross]) J = sigma0 F.
    Its inverse contains the full Hall response. This is a continuum reference
    only; no numerical flux or assembled current matrix is used here.
    """
    n = np.asarray(n, dtype=float)
    nu = np.asarray(nu, dtype=float)
    B = np.asarray(B, dtype=float)
    shape = np.broadcast_shapes(n.shape, nu.shape, B.shape[:-1])
    n = np.broadcast_to(n, shape)
    nu = np.broadcast_to(nu, shape)
    B = np.broadcast_to(B, shape+(3,))
    K = np.zeros(shape+(3,3))
    K[...,0,1] = -B[...,2]; K[...,0,2] = B[...,1]
    K[...,1,0] = B[...,2]; K[...,1,2] = -B[...,0]
    K[...,2,0] = -B[...,1]; K[...,2,1] = B[...,0]
    momentum = np.eye(3)-QE/(ME*nu)[...,None,None]*K
    return n[...,None,None]*QE**2/(ME*nu)[...,None,None]*np.linalg.inv(momentum)


def manufactured_cases():
    tilted = (.01, 0., .003)
    nu50 = QE*np.linalg.norm(tilted)/(ME*50.)
    return {
        'unmagnetized': ManufacturedCase('unmagnetized', (0.,0.,0.)),
        'radial': ManufacturedCase('radial', (.01,0.,0.)),
        'tilted': ManufacturedCase('tilted', tilted),
        'tilted_beta50': ManufacturedCase('tilted_beta50', tilted, nu50),
        'tilted_variable_pressure': ManufacturedCase('tilted_variable_pressure', tilted, nu50, True),
        'tilted_insulating_wall': ManufacturedCase('tilted_insulating_wall', tilted, nu50, False, True),
    }


def integrated_reference_currents(case, mesh, faces, quadrature_order=4):
    """Integrate analytic native normal current with cylindrical face measures.

    On a theta-normal face dA=dr dz; radial dA=r dtheta dz; axial dA=r dr dtheta.
    Gauss quadrature is independent of the electrical stencil and mesh equations.
    """
    nodes, weights = leggauss(quadrature_order)
    center = faces.positions_rtheta_z
    answer = np.zeros((3, faces.nfaces))  # ion, electron, total
    for a in range(3):
        selected = np.flatnonzero(faces.axis == a)
        base = center[selected]
        tangential = [b for b in range(3) if b != a]
        half = np.array([mesh.dr_m, mesh.dtheta_rad, mesh.dz_m])/2
        for p, wp in zip(nodes, weights):
            for q, wq in zip(nodes, weights):
                coords = base.copy()
                coords[:,tangential[0]] += p*half[tangential[0]]
                coords[:,tangential[1]] += q*half[tangential[1]]
                currents = case.currents(coords, mesh)
                jacobian = half[tangential[0]]*half[tangential[1]]
                if a != 1:
                    jacobian = jacobian*coords[:,0]
                for k, vector in enumerate(currents):
                    answer[k,selected] += wp*wq*jacobian*vector[:,a]
    return answer


def load_frozen_state(mesh):
    cache = CACHE_DIR/'external_field_16x8x20.npz'
    info_path = CACHE_DIR/'external_field_metadata.json'
    info = json.loads(info_path.read_text())
    if digest(cache) != info['cache_sha256']:
        raise RuntimeError('Historical external magnetic cache hash does not match')
    external = CylindricalMesh(**info['external_mesh'])
    with np.load(cache) as data:
        B_external = data['magnetic_rtheta_z_T']
    coords = mesh.centers.copy()
    coords[...,2] += info['plasma_z_offset_m']
    B = periodic_interpolator(external, B_external)(coords)
    modulation = 1+.15*np.cos(mesh.centers[...,1])
    n = 1e17*modulation
    nn = 5e18*modulation
    T = np.full(mesh.shape, 8.)
    elastic_rate = float(XenonRates().rate('elastic', np.array(8.)))
    omega = QE*np.linalg.norm(B, axis=-1)/ME
    nu = np.maximum(nn*elastic_rate+.02*omega, 1e5)
    Ji = np.zeros(mesh.shape+(3,))
    Ji[...,2] = QE*n*1000.
    return (n, T, nu, B, Ji), {
        'external_field_cache_sha256': digest(cache),
        'external_field_metadata_sha256': digest(info_path),
        'external_mesh': asdict(external), 'coil_current_A': info['coil_current_A'],
        'core_temperature_K': info['core_temperature_K'],
        'elastic_rate_m3_s': elastic_rate,
        'state': 'n=1e17*(1+.15*cos(theta)); nn=5e18*(1+.15*cos(theta)); T=8 eV; '
                 'nu=max(nn*k_elastic+.02*e*abs(B)/me,1e5); Ji_z=e*n*1000',
        'B_interpolation': 'identical historical native-component periodic trilinear cache interpolation',
        'plasma_self_field': False,
    }


def physical_face_gradient(system, potential):
    if hasattr(system, 'face_potential_gradient'):
        return system.face_potential_gradient(potential)
    # Backward-compatible fallback only for source prototyping before v7 API.
    f = system.faces
    phi = np.asarray(potential).ravel()
    bg = system.boundary_gradient_V_m
    result = np.stack([op@phi+re@bg for op,re in zip(f.grad_face,f.reconstruct)], axis=1)
    result[f.anode|f.cathode,:2] = 0.
    return result


def reconstructed_pressure(system):
    if hasattr(system, 'pressure_force_V_m'):
        return system.pressure_force_V_m
    f = system.faces
    gn = f.D@np.log(system.ne_m3.ravel())
    gt = f.D@system.temperature_eV.ravel()
    gn[f.anode|f.cathode] = 0.; gt[f.anode|f.cathode] = 0.
    return np.stack([op@gn for op in f.reconstruct], axis=1)*f.scalar_faces(system.temperature_eV)[:,None] + np.stack([op@gt for op in f.reconstruct], axis=1)


def run_case(spec, output_dir):
    start = perf_counter()
    hashes_start = source_hashes()
    mesh = CylindricalMesh(*spec['mesh'], .03, .05, .03)
    method = spec['method']
    solver = HybridElectronCurrent(mesh, reconstruction=method)
    f = solver.faces
    case = None
    kwargs = {}
    if spec['suite'] == 'manufactured':
        case = manufactured_cases()[spec['case']]
        n, T, nu, B, _ = case.state(mesh.centers, mesh)
        Ji, _, _ = case.currents(mesh.centers, mesh)
        reference_currents = integrated_reference_currents(case, mesh, f)
        kwargs['ion_face_current_A'] = f.split(reference_currents[0])
        anode = case.anode_V
        input_metadata = {'manufactured_case': asdict(case),
                          'ion_face_source': '4x4 Gauss-Legendre continuum surface integration',
                          'known_total_current': 'constant axial density, zero radial and azimuthal components',
                          'reference_conductivity': 'independent 3x3 electron momentum inversion',
                          'forcing_uses_discrete_matrix': False,
                          'physical_caveat': 'Artificial signed ion current is a numerical PDE test, not a realizable thruster ion population.'}
    else:
        (n,T,nu,B,Ji), input_metadata = load_frozen_state(mesh)
        anode = 100.
    state_hash = array_digest(n,T,nu,B,Ji,np.array([anode,0.]))
    if case is not None:
        state_hash = array_digest(n,T,nu,B,Ji,reference_currents[0],np.array([anode,0.]))
    system = solver.assemble(n,T,nu,B,Ji,anode,**kwargs)
    current = solver.solve_assembled(system,linear_solver='direct',rtol=RTOL,atol=ATOL)
    check = solver.assess_candidate(system,current.potential_V,rtol=RTOL,atol=ATOL)
    face_I = f.flatten(current.total_face_current_A)
    electron_I = f.flatten(current.electron_face_current_A)
    gradient = physical_face_gradient(system,current.potential_V)
    pressure = reconstructed_pressure(system)
    wall = f.radial_boundary
    wall_side_cells = np.isclose(f.positions_rtheta_z[:,0],mesh.r_centers_m[0]) | np.isclose(f.positions_rtheta_z[:,0],mesh.r_centers_m[-1])
    wall_transverse = (f.axis != 0)&wall_side_cells
    active = ~wall
    coeff = current.face_conductivity_S_m[np.arange(f.nfaces),f.axis,:]
    raw_constitutive_I = np.einsum('ij,ij->i',coeff,-gradient+pressure)*f.area + system.ion_face_current_A
    wall_constraint_defect = raw_constitutive_I[wall]-system.radial_total_current_A[wall]
    work_defect = float(current.metadata['terminal_minus_face_work_W'])
    face_work = float(np.sum(current.cell_electron_power_W+current.cell_ion_face_power_W))
    work_scale = max(abs(current.terminal_power_W),float(np.sum(np.abs(current.cell_electron_power_W)+np.abs(current.cell_ion_face_power_W))),1e-30)
    beta = QE*np.linalg.norm(B,axis=-1)/(ME*nu)
    row = {'status':'accepted', 'suite':spec['suite'],'case':spec['case'],
           'method':method,'mesh':list(mesh.shape),'cells':f.ncells,
           'state_and_forcing_sha256':state_hash,'input':input_metadata,
           'operator_version':system.operator_version,
           'anode_current_A':float(current.anode_current_A),'cathode_current_A':float(current.cathode_current_A),
           'terminal_current_mismatch_A':float(current.anode_current_A-current.cathode_current_A),
           'potential_volume_rms_V':weighted_rms(mesh,current.potential_V),
           'potential_min_V':float(current.potential_V.min()),'potential_max_V':float(current.potential_V.max()),
           'terminal_work_W':float(current.terminal_power_W),'paired_face_work_W':face_work,
           'terminal_minus_face_work_W':work_defect,
           'relative_paired_work_defect':abs(work_defect)/work_scale,
           'paired_work_accepted':bool(abs(work_defect)/work_scale<=1e-8),
           'current_acceptance':check,
           'hall_parameter_max':float(np.max(beta)),
           'parallel_perpendicular_conductivity_ratio_max':float(1+np.max(beta**2)),
           'wall_current_constraint_max_defect_A':float(np.max(np.abs(wall_constraint_defect))),
           'wall_gradient_is_constitutive_constraint':method != 'legacy',
           'wall_normal_gradient_rms_V_m':face_rms(f,gradient[:,0],wall),
           'wall_tangential_gradient_rms_V_m':face_rms(f,gradient[:,1:],wall),
           'wall_adjacent_transverse_radial_gradient_rms_V_m':face_rms(f,gradient[:,0],wall_transverse),
           'anode_normal_gradient_min_V_m':float(np.min(gradient[f.anode,2])),
           'anode_normal_gradient_max_V_m':float(np.max(gradient[f.anode,2])),
           'constitutive_normal_vs_paired_total_work_W':float(np.sum(-face_I*gradient[np.arange(f.nfaces),f.axis]*f.distance)-face_work),
           'work_interpretation':'Paired work uses topological potential differences. The constitutive-gradient comparison is an independent reconstruction diagnostic, not a replacement conservation ledger.',
           'elapsed_s':perf_counter()-start,
           'paired_electron_face_work_W':float(np.sum(current.cell_electron_power_W)),
           'cell_constitutive_electron_work_W':float(np.sum(current.cell_electron_power_W))
               +float(current.metadata['cell_constitutive_minus_face_electron_work_W']),
           'cell_minus_paired_electron_work_relative':float(current.metadata['cell_constitutive_minus_face_electron_work_W'])
               /max(abs(float(np.sum(current.cell_electron_power_W))),1e-30),
           'compatible_work_audit':current.metadata.get('compatible_work_audit'),
           'linear_solver_metadata':current.metadata['linear_solver']}
    payload = {'potential_V':current.potential_V,'electric_rtheta_z_V_m':current.electric_rtheta_z_V_m,
               'face_potential_gradient_V_m':gradient,'pressure_force_V_m':pressure,
               'face_current_A':face_I,'electron_face_current_A':electron_I,
               'face_positions_rtheta_z':f.positions_rtheta_z,'face_axis':f.axis,
               'face_area_m2':f.area,'face_distance_m':f.distance,'radial_boundary_mask':wall,
               'anode_mask':f.anode,'cathode_mask':f.cathode,
               'face_conductivity_S_m':current.face_conductivity_S_m}
    if case is not None:
        exact, _ = case.phi_and_gradient(mesh.centers,mesh)
        _, exact_gradient = case.phi_and_gradient(f.positions_rtheta_z,mesh)
        _,_,_,_,exact_pressure = case.state(f.positions_rtheta_z,mesh)
        exact_I = case.through_current_density_A_m2*np.pi*(mesh.r_outer_m**2-mesh.r_inner_m**2)
        potential_error = weighted_rms(mesh,current.potential_V-exact)
        flux_error = face_rms(f,(electron_I-reference_currents[1])/f.area,active)
        flux_reference = face_rms(f,reference_currents[1]/f.area,active)
        row.update({'potential_error_rms_V':potential_error,
                    'potential_error_relative':potential_error/weighted_rms(mesh,exact),
                    'electron_flux_density_error_rms_A_m2':flux_error,
                    'electron_flux_error_relative':flux_error/max(flux_reference,1e-30),
                    'exact_anode_current_A':exact_I,
                    'terminal_current_error_A':float(current.anode_current_A-exact_I),
                    'terminal_current_error_relative':float(abs(current.anode_current_A-exact_I)/abs(exact_I)),
                    'active_face_gradient_error_rms_V_m':face_rms(f,gradient-exact_gradient,active),
                    'wall_normal_gradient_error_rms_V_m':face_rms(f,gradient[:,0]-exact_gradient[:,0],wall),
                    'wall_tangential_gradient_error_rms_V_m':face_rms(f,gradient[:,1:]-exact_gradient[:,1:],wall),
                    'wall_adjacent_transverse_radial_gradient_error_rms_V_m':face_rms(f,gradient[:,0]-exact_gradient[:,0],wall_transverse),
                    'terminal_normal_gradient_error_rms_V_m':face_rms(f,gradient[:,2]-exact_gradient[:,2],f.anode|f.cathode),
                    'pressure_force_error_rms_V_m':face_rms(f,pressure-exact_pressure),
                    'exact_total_current_divergence_max_A':float(np.max(np.abs(f.incidence@reference_currents[2])))})
        payload.update({'exact_potential_V':exact,'exact_face_gradient_V_m':exact_gradient,
                        'exact_electron_face_current_A':reference_currents[1],
                        'exact_total_face_current_A':reference_currents[2]})
    row['source_hashes_at_start'] = hashes_start
    row['source_hashes_at_end'] = source_hashes()
    row['sources_changed_during_case'] = [s for s in hashes_start if hashes_start[s] != row['source_hashes_at_end'][s]]
    if row['sources_changed_during_case']:
        row['status'] = 'source_changed'
    job_id = case_id(spec)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    artifact = output_dir/(job_id+'.npz')
    np.savez_compressed(artifact,**payload)
    row['artifact'] = artifact.name
    row['artifact_sha256'] = digest(artifact)
    write_json(output_dir/(job_id+'.json'),row)
    return row


def case_id(spec):
    return '_'.join([spec['suite'],spec['case'],spec['method'],'x'.join(map(str,spec['mesh']))])


def job_matrix(suite, preset, cases=None, grids=None, methods=METHODS):
    levels = tuple(grids or (STANDARD_LEVELS[:2] if preset=='smoke' else STANDARD_LEVELS))
    if preset == 'extended' and not grids:
        levels += ((18,48,48),)
    names = tuple(cases or (manufactured_cases() if suite=='manufactured' else ('frozen_device',)))
    for name in names:
        these_levels = levels
        if suite=='device' and preset != 'smoke' and not grids:
            these_levels += DIRECTIONAL_LEVELS
        for shape in these_levels:
            for method in methods:
                yield {'suite':suite,'case':name,'method':method,'mesh':list(shape)}


def summarize(records, output_dir):
    accepted = [r for r in records if r['status']=='accepted']
    paired=[];refinements=[];directional=[]
    for row in accepted:
        if row['method'] != 'legacy':
            reference = next((x for x in accepted if x['suite']==row['suite'] and x['case']==row['case'] and x['method']=='legacy' and x['mesh']==row['mesh']),None)
            if reference is not None:
                if reference['state_and_forcing_sha256'] != row['state_and_forcing_sha256']:
                    raise RuntimeError('Methods were given different state or continuum forcing')
                pair = {'suite':row['suite'],'case':row['case'],'mesh':row['mesh'],'method':row['method'],
                        'legacy_current_A':reference['anode_current_A'],
                        row['method']+'_current_A':row['anode_current_A'],
                        'identical_state_and_forcing':True}
                for field in ('potential_error_rms_V','electron_flux_error_relative','wall_adjacent_transverse_radial_gradient_error_rms_V_m'):
                    if field in row:
                        pair[field+'_improved_over_legacy'] = row[field]/max(reference[field],1e-30)
                paired.append(pair)
    keys = sorted({(r['suite'],r['case'],r['method']) for r in accepted})
    for key in keys:
        group = {tuple(r['mesh']):r for r in accepted if (r['suite'],r['case'],r['method'])==key}
        ordered = [group[shape] for shape in (*STANDARD_LEVELS,(18,48,48)) if shape in group]
        for coarse,fine in zip(ordered[:-1],ordered[1:]):
            item = {'suite':key[0],'case':key[1],'method':key[2],
                    'coarse_mesh':coarse['mesh'],'fine_mesh':fine['mesh'],
                    'current_change_relative_to_finer':abs(fine['anode_current_A']-coarse['anode_current_A'])/max(abs(fine['anode_current_A']),1e-30)}
            if 'potential_error_rms_V' in fine:
                item['potential_error_ratio_coarse_over_fine'] = coarse['potential_error_rms_V']/fine['potential_error_rms_V']
                factor = fine['mesh'][0]/coarse['mesh'][0]
                item['local_potential_order_diagnostic'] = float(np.log(item['potential_error_ratio_coarse_over_fine'])/np.log(factor))
            cm = CylindricalMesh(*coarse['mesh'],.03,.05,.03)
            fm = CylindricalMesh(*fine['mesh'],.03,.05,.03)
            with np.load(Path(output_dir)/coarse['artifact']) as data:
                cp = data['potential_V']
            with np.load(Path(output_dir)/fine['artifact']) as data:
                fp = data['potential_V']
            interpolated = periodic_interpolator(fm,fp)(cm.centers)
            difference = weighted_rms(cm,interpolated-cp)
            item['potential_difference_at_coarse_centers_rms_V'] = difference
            item['potential_difference_at_coarse_centers_relative'] = difference/max(weighted_rms(cm,interpolated),1e-30)
            refinements.append(item)
        if key[0]=='device':
            for a,b,direction in (((6,16,16),(6,16,32),'axial'),((6,16,16),(12,16,16),'radial'),
                                  ((6,16,32),(12,16,32),'radial'),((12,16,16),(12,16,32),'axial'),
                                  ((12,16,32),(12,32,32),'azimuthal')):
                if a in group and b in group:
                    before,after=group[a],group[b]
                    directional.append({'method':key[2],'direction':direction,'coarse_mesh':list(a),'fine_mesh':list(b),
                        'coarse_current_A':before['anode_current_A'],'fine_current_A':after['anode_current_A'],
                        'current_change_relative_to_finer':abs(after['anode_current_A']-before['anode_current_A'])/max(abs(after['anode_current_A']),1e-30)})
    return {'paired_methods':paired,'successive_refinements':refinements,'directional_refinements':directional,
            'interpretation':'Local orders and pair differences are diagnostics. A small pair difference alone is not evidence of an asymptotic range or a physically accurate device current.'}


def run_study(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    started = perf_counter()
    hashes = source_hashes()
    grids = [tuple(int(x) for x in s.split('x')) for s in args.grids] if args.grids else None
    jobs = list(job_matrix(args.suite,args.preset,args.cases,grids,args.methods))
    report = {'scope':'Independent continuum boundary-current PDE and prescribed device-state diagnostics; not a full thruster convergence or hardware validation.',
              'suite':args.suite,'preset':args.preset,'particles':False,'cnn':False,'time_evolution':False,
              'linear_solver':'direct','rtol':RTOL,'atol':ATOL,'per_case_wall_time_limit_s':args.timeout_s,
              'study_wall_time_budget_s':args.budget_s,'source_hashes_at_start':hashes,
              'requested_case_count':len(jobs),'records':[]}
    destination = output/(args.suite+'_report.json')
    for spec in jobs:
        remaining = args.budget_s-(perf_counter()-started)
        case_path = output/(case_id(spec)+'.json')
        if args.resume and case_path.exists():
            saved = json.loads(case_path.read_text())
            if saved.get('source_hashes_at_start')==hashes and saved.get('source_hashes_at_end')==hashes and saved.get('status')=='accepted':
                saved['reused_unchanged_case_artifact'] = True
                report['records'].append(saved)
                continue
        if remaining <= 0:
            row = dict(spec,status='study_budget_exhausted')
        else:
            limit = min(args.timeout_s,remaining)
            command = [sys.executable,str(Path(__file__).resolve()),'--worker-json',json.dumps(spec),
                       '--output',str(output)]
            tick = perf_counter()
            try:
                result = subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=limit)
                if result.returncode:
                    row = dict(spec,status='failed',returncode=result.returncode,
                               elapsed_s=perf_counter()-tick,error=result.stderr[-6000:])
                else:
                    row = json.loads(case_path.read_text())
                    row['subprocess_elapsed_s'] = perf_counter()-tick
            except subprocess.TimeoutExpired:
                row = dict(spec,status='wall_time_limit',wall_time_limit_s=limit,elapsed_s=perf_counter()-tick)
        report['records'].append(row)
        fields=('case','method','mesh','status','anode_current_A','potential_error_rms_V','electron_flux_error_relative','elapsed_s')
        print(json.dumps({k:row[k] for k in fields if k in row}),flush=True)
        write_json(destination,report)
    report['elapsed_s'] = perf_counter()-started
    report['source_hashes_at_end'] = source_hashes()
    report['sources_changed_during_study'] = [s for s in hashes if hashes[s]!=report['source_hashes_at_end'][s]]
    report['summary'] = summarize(report['records'],output)
    report['all_requested_cases_accepted'] = all(r['status']=='accepted' for r in report['records'])
    report['all_paired_work_accepted'] = all(r.get('paired_work_accepted',False) for r in report['records'])
    write_json(destination,report)
    print(json.dumps({'report':str(destination),'accepted':sum(r['status']=='accepted' for r in report['records']),
                      'requested':len(jobs),'elapsed_s':report['elapsed_s'],'sources_changed':report['sources_changed_during_study']}),flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',choices=('manufactured','device'),default='manufactured')
    parser.add_argument('--preset',choices=('smoke','standard','extended'),default='standard')
    parser.add_argument('--cases',nargs='+')
    parser.add_argument('--grids',nargs='+',help='Explicit nrxnthetaxnz values; overrides preset levels')
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    parser.add_argument('--output',default=str(DEFAULT_OUT))
    parser.add_argument('--timeout-s',type=float,default=90.)
    parser.add_argument('--budget-s',type=float,default=900.)
    parser.add_argument('--resume',action='store_true',help='Reuse only successful artifacts with exact current source hashes')
    parser.add_argument('--worker-json',help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_json:
        run_case(json.loads(args.worker_json),args.output)
    else:
        run_study(args)


if __name__=='__main__':
    main()
