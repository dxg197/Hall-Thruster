"""Native cylindrical 3D electrostatic PIC verification driver.

Electrons plus a declared uniform immobile positive background; conducting
radial field boundaries, specular radial particle reflection, periodic theta
and z. These reference boundaries are not a ceramic Hall discharge.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict, fields
from pathlib import Path
import csv
import json
import platform
import time
import numpy as np
import scipy
from .constants import QE, ME, EPS0
from .mesh import CylindricalMesh
from .fields import CylindricalPoisson
from .coupling import deposit_charge, gather_electric_from_potential
from .particles import local_boris_velocity, drift_reflecting


@dataclass
class CylPICConfig:
    nr: int = 8
    ntheta: int = 32
    nz: int = 12
    r_inner_m: float = 0.04
    r_outer_m: float = 0.05
    length_m: float = 0.03
    number_density_m3: float = 1e12
    temperature_eV: float = 0.0
    theta_displacement_rad: float = 0.015
    axial_displacement_fraction: float = 0.001
    azimuthal_mode: int = 2
    axial_mode: int = 1
    dt_omega_pe: float = 0.04
    steps: int = 240
    output_every: int = 2
    magnetic_model: str = 'none'
    magnetic_reference_T: float = 0.0
    max_particle_cell_crossing: float = 0.4
    random_seed: int = 197
    positive_background: str = 'uniform_immobile'
    particle_shape: str = 'tsc'

    @property
    def mesh(self):
        return CylindricalMesh(self.nr, self.ntheta, self.nz, self.r_inner_m,
                               self.r_outer_m, self.length_m)

    @property
    def omega_pe_s_1(self):
        return float(np.sqrt(self.number_density_m3 * QE**2/(EPS0*ME)))

    @property
    def dt_s(self):
        return self.dt_omega_pe / self.omega_pe_s_1

    def validate(self):
        mesh = self.mesh
        for name in ['steps', 'output_every', 'azimuthal_mode', 'axial_mode']:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not isinstance(self.random_seed, int) or isinstance(self.random_seed, bool) or self.random_seed < 0:
            raise ValueError('random_seed must be a nonnegative integer')
        if 2*self.azimuthal_mode >= self.ntheta or 2*self.axial_mode >= self.nz:
            raise ValueError('Initial perturbation modes must lie strictly below Nyquist')
        if not np.isfinite(self.number_density_m3) or self.number_density_m3 <= 0:
            raise ValueError('number_density_m3 must be finite and positive')
        if not np.isfinite(self.temperature_eV) or self.temperature_eV < 0:
            raise ValueError('temperature_eV must be finite and nonnegative')
        if not np.isfinite(self.theta_displacement_rad) or abs(self.theta_displacement_rad)*self.azimuthal_mode > 0.2:
            raise ValueError('Require finite |theta_displacement_rad| * azimuthal_mode <= 0.2')
        if not np.isfinite(self.axial_displacement_fraction) or abs(self.axial_displacement_fraction)*2*np.pi*self.axial_mode > 0.2:
            raise ValueError('Require finite |axial_displacement_fraction| * 2*pi*axial_mode <= 0.2')
        if not np.isfinite(self.dt_omega_pe) or not 0 < self.dt_omega_pe <= 0.2:
            raise ValueError('Require 0 < omega_pe*dt <= 0.2 for the explicit reference')
        if not np.isfinite(self.max_particle_cell_crossing) or not 0 < self.max_particle_cell_crossing <= 1:
            raise ValueError('max_particle_cell_crossing must be in (0,1]')
        if self.magnetic_model not in ['none', 'uniform_axial', 'radial_inverse_r']:
            raise ValueError('Unknown magnetic model')
        if not np.isfinite(self.magnetic_reference_T):
            raise ValueError('magnetic_reference_T must be finite')
        if self.magnetic_model == 'none' and self.magnetic_reference_T != 0:
            raise ValueError('magnetic_model=none requires magnetic_reference_T=0')
        maximum_B = abs(self.magnetic_reference_T)
        if self.magnetic_model == 'radial_inverse_r':
            maximum_B *= (self.r_inner_m+self.r_outer_m)/(2*self.r_inner_m)
        if QE*maximum_B/ME*self.dt_s > 0.2:
            raise ValueError('Electron gyrofrequency*dt exceeds 0.2; reduce dt_omega_pe')
        if self.positive_background != 'uniform_immobile':
            raise ValueError('The reference requires an explicit uniform_immobile positive background')
        if self.particle_shape not in ('cic', 'tsc'):
            raise ValueError("particle_shape must be 'cic' or 'tsc'")
        if self.temperature_eV > 0:
            debye = np.sqrt(EPS0*self.temperature_eV/(self.number_density_m3*QE))
            if max(mesh.dr_m, mesh.r_outer_m*mesh.dtheta_rad, mesh.dz_m) > debye:
                raise ValueError('Warm reference requires every physical cell spacing <= initial Debye length')
        return self

    def to_dict(self):
        return asdict(self)


def load_config(path):
    data = json.loads(Path(path).read_text())
    unknown = set(data)-{f.name for f in fields(CylPICConfig)}
    if unknown:
        raise ValueError(f'Unknown cylindrical configuration keys: {sorted(unknown)}')
    # Historical JSON predates selectable shapes and must retain its CIC
    # interpretation even if the default for newly created configurations moves.
    data.setdefault('particle_shape', 'cic')
    return CylPICConfig(**data).validate()


def imposed_magnetic_field(config, positions_rtheta_z):
    """Physical cylindrical components; each included analytic map is solenoidal."""
    result = np.zeros_like(positions_rtheta_z)
    if config.magnetic_model == 'uniform_axial':
        result[:, 2] = config.magnetic_reference_T
    elif config.magnetic_model == 'radial_inverse_r':
        rref = 0.5*(config.r_inner_m+config.r_outer_m)
        result[:, 0] = config.magnetic_reference_T*rref/positions_rtheta_z[:, 0]
    return result


def initial_particles(config):
    """One cold quiet-start macro per cell; weights follow exact physical volume.

    Clamped TSC spreads the boundary-cell weights differently from CIC, so this
    shared physical inventory is not an exactly uniform deposited TSC density
    at the two radial boundaries. No weights/background are silently adjusted.
    """
    cfg = config.validate()
    mesh = cfg.mesh
    positions = mesh.centers_rtheta_z.reshape(-1, 3).copy()
    weights = cfg.number_density_m3*mesh.volumes_m3.ravel().copy()
    r, theta, z = positions.T.copy()
    envelope = np.sin(np.pi*(r-cfg.r_inner_m)/(cfg.r_outer_m-cfg.r_inner_m))
    positions[:, 1] += cfg.theta_displacement_rad*envelope*np.sin(cfg.azimuthal_mode*theta)*np.cos(2*np.pi*cfg.axial_mode*z/cfg.length_m)
    positions[:, 2] += cfg.axial_displacement_fraction*cfg.length_m*envelope*np.cos(cfg.azimuthal_mode*theta)*np.sin(2*np.pi*cfg.axial_mode*z/cfg.length_m)
    positions[:, 1] %= 2*np.pi
    positions[:, 2] %= cfg.length_m
    rng = np.random.default_rng(cfg.random_seed)
    velocity = rng.normal(0, np.sqrt(QE*cfg.temperature_eV/ME), positions.shape)
    return positions, velocity, weights


LIMITATIONS = [
    'Native full-3D cylindrical r-theta-z electrostatic PIC reference, not a validated Hall discharge.',
    'Mobile electrons and a declared uniform immobile positive background; no kinetic xenon chemistry.',
    'Radial electric boundaries are grounded conductors and particles reflect specularly; these are reference boundaries, not ceramic walls.',
    'Theta covers the full 2*pi; axial z is periodic, with no anode/cathode or open plume.',
    'One quiet-start macroparticle per cell with radius-dependent physical weights; no claim of adequate production particle statistics.',
    'Particle force is the variational gradient of the deposited shape potential; finite-step errors and particle/grid resolution still require refinement.',
    'Radial shape support is clamped to boundary cells; this reference boundary extension must be improved before sheath/wall-power studies.',
    'Uniform axial or inverse-radius radial imposed B is optional; no self-consistent magnetic, thermal or circuit feedback.',
    'CPU NumPy/SciPy sparse-direct reference; no WarpX, GPU, Metal, MPI or whole-device runtime claim.',
]


@dataclass
class CylPICResult:
    positions_rtheta_z: np.ndarray
    velocities_rtheta_z_m_s: np.ndarray
    weights_physical_particles: np.ndarray
    charge_density_C_m3: np.ndarray
    fields: object
    history: dict
    metadata: dict


def run_pic(config):
    cfg = config.validate()
    started = time.perf_counter()
    mesh = cfg.mesh
    solver = CylindricalPoisson(mesh, inner_potential_V=0.0, outer_potential_V=0.0)
    position, velocity, weights = initial_particles(cfg)
    charges = -QE*weights
    background = QE*cfg.number_density_m3
    particle_charge = float(np.sum(charges))
    charge_scale = abs(particle_charge)+background*mesh.volume_m3
    rho_e = deposit_charge(mesh, position, charges, particle_shape=cfg.particle_shape)
    rho = rho_e+background
    solution = solver.solve(rho)
    records = []
    initial_energy = None
    max_transit = 0.0
    hits = {'inner_wall_hits': 0, 'outer_wall_hits': 0}

    def record(step):
        nonlocal initial_energy
        kinetic = float(0.5*ME*np.sum(weights[:, None]*velocity**2))
        field_energy = solution.field_energy_J
        total = kinetic+field_energy
        if initial_energy is None:
            initial_energy = total
        center = mesh.centers_rtheta_z
        projection = np.cos(cfg.azimuthal_mode*center[..., 1])*np.cos(2*np.pi*cfg.axial_mode*center[..., 2]/cfg.length_m)
        values = {'step': step, 'time_s': step*cfg.dt_s,
                  'time_omega_pe': step*cfg.dt_omega_pe,
                  'kinetic_energy_J': kinetic, 'electric_field_energy_J': field_energy,
                  'total_energy_J': total,
                  'relative_energy_change': (total-initial_energy)/max(initial_energy, np.finfo(float).tiny),
                  'net_charge_C': mesh.integrate(rho),
                  'relative_net_charge': mesh.integrate(rho)/charge_scale,
                  'charge_deposition_relative_error': (mesh.integrate(rho_e)-particle_charge)/abs(particle_charge),
                  'relative_gauss_residual': solution.relative_gauss_residual,
                  'absolute_gauss_residual_C_m3': solution.absolute_gauss_residual_C_m3,
                  'boundary_flux_minus_charge_C': solution.boundary_flux_minus_charge_C,
                  'angular_momentum_z_kg_m2_s': float(ME*np.sum(weights*position[:, 0]*velocity[:, 1])),
                  'axial_momentum_kg_m_s': float(ME*np.sum(weights*velocity[:, 2])),
                  'rho_mode_mk_C_m3': 4*mesh.integrate(rho*projection)/mesh.volume_m3,
                  'inner_wall_hits': hits['inner_wall_hits'], 'outer_wall_hits': hits['outer_wall_hits'],
                  'max_particle_cell_crossing_so_far': max_transit}
        for i, axis in enumerate(['r', 'theta', 'z']):
            values[f'electric_{axis}_rms_V_m'] = mesh.volume_weighted_l2(solution.electric_rtheta_z_V_m[..., i])
        records.append(values)

    record(0)
    for step in range(1, cfg.steps+1):
        electric = gather_electric_from_potential(mesh, solution.potential_V, position, particle_shape=cfg.particle_shape)
        magnetic = imposed_magnetic_field(cfg, position)
        velocity_half = local_boris_velocity(velocity, electric, magnetic, -QE/ME, cfg.dt_s/2)
        transverse_speed = np.sqrt(np.sum(velocity_half[:, :2]**2, axis=1))
        transit = max(float(np.max(transverse_speed))*cfg.dt_s/min(mesh.dr_m, mesh.r_inner_m*mesh.dtheta_rad),
                      float(np.max(np.abs(velocity_half[:, 2])))*cfg.dt_s/mesh.dz_m)
        max_transit = max(max_transit, transit)
        if transit > cfg.max_particle_cell_crossing:
            raise RuntimeError(f'Particle transit bound {transit:.6g} exceeds configured cell fraction; reduce timestep')
        position, velocity_drift, events = drift_reflecting(position, velocity_half, cfg.dt_s,
                                                         cfg.r_inner_m, cfg.r_outer_m, cfg.length_m)
        for name in hits:
            hits[name] += int(events[name])
        rho_e = deposit_charge(mesh, position, charges, particle_shape=cfg.particle_shape)
        rho = rho_e+background
        solution = solver.solve(rho)
        electric = gather_electric_from_potential(mesh, solution.potential_V, position, particle_shape=cfg.particle_shape)
        magnetic = imposed_magnetic_field(cfg, position)
        velocity = local_boris_velocity(velocity_drift, electric, magnetic, -QE/ME, cfg.dt_s/2)
        if step % cfg.output_every == 0 or step == cfg.steps:
            record(step)
    history = {key: np.array([row[key] for row in records]) for key in records[0]}
    metadata = {
        'version': '0.5.0', 'fidelity': 'native_cylindrical_3d3v_electrostatic_pic_reference',
        'coordinate_system': 'cylindrical_r_theta_z', 'theta_period_rad': float(2*np.pi),
        'position_components_units': ['r_m', 'theta_rad', 'z_m'],
        'velocity_components_units': ['v_r_m_s', 'v_theta_m_s', 'v_z_m_s'],
        'v_theta_is_angular_velocity': False,
        'dimensions_position': 3, 'dimensions_velocity': 3,
        'axisymmetric': False, 'self_consistent_electric_field': True, 'hall_thruster_discharge': False,
        'config': cfg.to_dict(), 'particle_count': len(position),
        'particle_shape': cfg.particle_shape,
        'particle_loading': 'one macro per cell; unequal physical weights proportional to cylindrical cell volume',
        'physical_electrons': float(np.sum(weights)),
        'positive_background_charge_density_C_m3': background,
        'dt_s': cfg.dt_s, 'omega_pe_s_1': cfg.omega_pe_s_1,
        'boundaries': {'theta': 'periodic full 2*pi', 'z': 'periodic',
                       'radial_field': 'grounded conducting inner and outer cylinders',
                       'radial_particles': 'specular reflection'},
        'method': {'field_mesh': 'native cylindrical finite volume with exact cell volumes and metric face conductances',
                   'field_solve': 'reused SciPy sparse direct factorization',
                   'coupling': f'{cfg.particle_shape.upper()} charge deposition and variational particle force from same potential shape, native 1/r angular derivative; clamped radial support',
                   'diagnostic_cell_field': 'Centered finite-volume physical field for plots/residuals; not the particle-force gather',
                   'particle_motion': 'symmetric half local-Boris kick, exact native cylindrical drift with reflection, half kick',
                   'velocity_time': 'integer time, same time as positions and fields'},
        'max_abs_relative_energy_change': float(np.max(np.abs(history['relative_energy_change']))),
        'max_charge_deposition_relative_error': float(np.max(np.abs(history['charge_deposition_relative_error']))),
        'max_abs_relative_net_charge': float(np.max(np.abs(history['relative_net_charge']))),
        'max_relative_gauss_residual': float(np.max(history['relative_gauss_residual'])),
        'max_boundary_flux_minus_charge_C': float(np.max(np.abs(history['boundary_flux_minus_charge_C']))),
        'max_particle_cell_crossing': max_transit,
        'diagnostic_extrema_scope': 'Energy/charge/Gauss maxima over recorded samples; transit bound checked every step.',
        'limitations': LIMITATIONS,
        'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                        'scipy': scipy.__version__, 'platform': platform.platform()},
        'wall_clock_seconds': time.perf_counter()-started, 'completed': True,
    }
    return CylPICResult(position, velocity, weights, rho, solution, history, metadata)


def write_results(result, output):
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    with (path/'history.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(result.history)
        writer.writerows(zip(*result.history.values()))
    np.savez_compressed(path/'result.npz', positions_rtheta_z=result.positions_rtheta_z,
                        velocities_rtheta_z_m_s=result.velocities_rtheta_z_m_s,
                        weights_physical_particles=result.weights_physical_particles,
                        charge_density_C_m3=result.charge_density_C_m3,
                        potential_V=result.fields.potential_V,
                        electric_rtheta_z_V_m=result.fields.electric_rtheta_z_V_m,
                        **{f'history__{k}': v for k, v in result.history.items()})
    (path/'metadata.json').write_text(json.dumps(result.metadata, indent=2, allow_nan=False)+'\n')
    return path
