"""Native cylindrical particle motion and neutral injection, in SI units.

Position columns are (r [m], theta [rad], z [m]); velocity columns are the
physical orthonormal components (v_r, v_theta, v_z), all in m/s. In particular,
v_theta is NOT dtheta/dt. No Cartesian position is stored or advanced here.

The free drift is exact in the absence of forces. The reflecting drift finds
the first radial-wall event from the quadratic r(t)**2, reflects locally, and
uses the remaining time. It is intended for the closed radial / periodic axial
verification problem; conducting or dielectric Hall walls need other policies.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


BOLTZMANN_J_K = 1.380649e-23
ATOMIC_MASS_KG = 1.66053906660e-27
XENON_MASS_KG = 131.293 * ATOMIC_MASS_KG
TWO_PI = 2.0 * np.pi


class ParticleBoundaryError(RuntimeError):
    """A radial billiard step cannot be completed under the stated event limit."""


def _vectors(value, name):
    array = np.asarray(value, dtype=float)
    if array.ndim < 1 or array.shape[-1] != 3 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite with final dimension 3.")
    return array


def _state(position, velocity):
    position = _vectors(position, "position")
    velocity = _vectors(velocity, "velocity")
    if position.shape != velocity.shape:
        raise ValueError("Position and velocity arrays must have matching shapes.")
    if np.any(position[..., 0] <= 0):
        raise ValueError("Native cylindrical positions require positive radius.")
    return position, velocity


def local_boris_velocity(velocity_rtheta_z_m_s, electric_rtheta_z_V_m,
                         magnetic_rtheta_z_T, charge_to_mass_C_kg, dt_s):
    """Boris velocity update in the fixed local (e_r,e_theta,e_z) basis.

    Position stays fixed during this force substep. E and B can each have shape
    (3,) or broadcast to the velocity shape. q/m is scalar or broadcasts over
    the particle dimensions. Negative dt is allowed for a reversed kick.
    The drift, separately, rotates physical velocity components with the basis.
    """
    velocity = _vectors(velocity_rtheta_z_m_s, "velocity")
    electric = _vectors(electric_rtheta_z_V_m, "electric field")
    magnetic = _vectors(magnetic_rtheta_z_T, "magnetic field")
    if not np.isfinite(dt_s):
        raise ValueError("dt must be finite.")
    electric = np.broadcast_to(electric, velocity.shape)
    magnetic = np.broadcast_to(magnetic, velocity.shape)
    qm = np.broadcast_to(np.asarray(charge_to_mass_C_kg, dtype=float), velocity.shape[:-1])
    if not np.all(np.isfinite(qm)):
        raise ValueError("Charge-to-mass ratio must be finite.")
    half_qmdt = (0.5*dt_s*qm)[..., np.newaxis]
    minus = velocity + half_qmdt*electric
    rotation = half_qmdt*magnetic
    scale = 2*rotation / (1+np.sum(rotation*rotation, axis=-1, keepdims=True))
    intermediate = minus + np.cross(minus, rotation)
    plus = minus + np.cross(intermediate, scale)
    return plus + half_qmdt*electric


def free_drift_cylindrical(position_rtheta_z, velocity_rtheta_z_m_s, dt_s):
    """Exact force-free drift in native cylindrical coordinates.

    Theta is reduced modulo 2*pi; z is not wrapped here. This unbounded helper
    has no wall handling. An exact endpoint on the coordinate axis is rejected
    because the local basis is undefined. The annular reflecting routine below
    stops at the inner wall before such a trajectory reaches the axis.
    """
    position, velocity = _state(position_rtheta_z, velocity_rtheta_z_m_s)
    if not np.isfinite(dt_s):
        raise ValueError("dt must be finite.")
    radius = position[..., 0]
    vr, vt, vz = (velocity[..., i] for i in range(3))
    radial_projection = radius + vr*dt_s
    azimuthal_projection = vt*dt_s
    new_radius = np.hypot(radial_projection, azimuthal_projection)
    if np.any(new_radius == 0):
        raise ValueError("Drift ends on the cylindrical coordinate axis.")
    angle_increment = np.arctan2(azimuthal_projection, radial_projection)
    new_position = np.stack((new_radius,
                             np.mod(position[..., 1]+angle_increment, TWO_PI),
                             position[..., 2]+vz*dt_s), axis=-1)
    new_velocity = np.stack(((radial_projection*vr+azimuthal_projection*vt)/new_radius,
                             radius*vt/new_radius, vz), axis=-1)
    return new_position, new_velocity


def _wall_times(position, velocity, ri, ro):
    """Earliest radial exit times; wall code 0=inner, 1=outer, -1=no event.

    Uses r(t)^2 = r^2 + 2*r*vr*t + (vr^2+vtheta^2)*t^2. Selecting the inward
    inner root detects a central-hole chord even when the final radius lies
    back in the allowed annulus. Inner tangencies do not cross the boundary.
    """
    radius = position[..., 0]
    vr = velocity[..., 0]
    vt = velocity[..., 1]
    quadratic = vr*vr+vt*vt
    radial_product = radius*vr
    inner_offset = np.maximum(radius*radius-ri*ri, 0.0)
    outer_offset = np.maximum(ro*ro-radius*radius, 0.0)
    active = quadratic > 0
    inner_time = np.full(radius.shape, np.inf)
    outer_time = np.full(radius.shape, np.inf)

    inner_disc = radial_product*radial_product-quadratic*inner_offset
    inner_crossing = active & (vr < 0) & (inner_disc > 0)
    denominator = -radial_product+np.sqrt(np.maximum(inner_disc, 0.0))
    np.divide(inner_offset, denominator, out=inner_time, where=inner_crossing)

    outer_root = np.sqrt(radial_product*radial_product+quadratic*outer_offset)
    # These branches avoid subtraction of two nearly equal positive numbers.
    np.divide(outer_offset, radial_product+outer_root,
              out=outer_time, where=active & (vr >= 0) & (radial_product+outer_root > 0))
    np.divide(-radial_product+outer_root, quadratic,
              out=outer_time, where=active & (vr < 0))
    # A pure tangent beginning on the outer boundary is a singular grazing
    # billiard state. Return t=0 so the caller reports it explicitly.
    outer_time = np.where(active & (vr == 0) & (outer_offset == 0), 0.0, outer_time)
    inner_first = inner_time < outer_time
    time = np.minimum(inner_time, outer_time)
    wall = np.where(np.isfinite(time), np.where(inner_first, 0, 1), -1)
    return time, wall


def drift_reflecting(pos, vel, dt, ri, ro, L, *, max_bounces=64):
    """Exact free drift with specular radial walls and periodic theta/z.

    Return ``(newpos, newvel, stats)`` with arrays of the original shape and a
    stats dict containing inner_wall_hits, outer_wall_hits, particles_with_hits,
    and max_bounces. Each boundary event flips physical v_r at its own theta;
    remaining time is then advanced using the new local components.

    No-hit particles use a vectorized fast path. Wall-hit particles are handled
    individually. The routine raises ParticleBoundaryError if the event budget
    is exceeded, or for exact outer-wall tangency with nonzero v_theta. It never
    silently discards remaining time. dt must be nonnegative.
    """
    position, velocity = _state(pos, vel)
    if not all(np.isfinite(value) for value in (dt, ri, ro, L)):
        raise ValueError("Step and domain dimensions must be finite.")
    if dt < 0 or not 0 < ri < ro or L <= 0:
        raise ValueError("Require dt >= 0, 0 < ri < ro, and L > 0.")
    if not isinstance(max_bounces, (int, np.integer)) or isinstance(max_bounces, bool) or max_bounces < 1:
        raise ValueError("max_bounces must be a positive integer.")
    shape = position.shape
    position = position.reshape(-1, 3).copy()
    velocity = velocity.reshape(-1, 3).copy()
    radial_tolerance = 32*np.finfo(float).eps*ro
    if np.any(position[:, 0] < ri-radial_tolerance) or np.any(position[:, 0] > ro+radial_tolerance):
        raise ValueError("Particle starts outside the annular radial domain.")
    position[:, 0] = np.clip(position[:, 0], ri, ro)
    position[:, 1] %= TWO_PI
    position[:, 2] %= L
    stats = dict(inner_wall_hits=0, outer_wall_hits=0, particles_with_hits=0, max_bounces=0)
    if dt == 0 or position.shape[0] == 0:
        return position.reshape(shape), velocity.reshape(shape), stats

    event_time, event_wall = _wall_times(position, velocity, ri, ro)
    time_tolerance = 32*np.finfo(float).eps*dt
    event_mask = event_time <= dt+time_tolerance
    safe = ~event_mask
    if np.any(safe):
        position[safe], velocity[safe] = free_drift_cylindrical(position[safe], velocity[safe], dt)
    for particle in np.flatnonzero(event_mask):
        p = position[particle].copy()
        v = velocity[particle].copy()
        remaining = float(dt)
        bounces = 0
        first = True
        while remaining > 0:
            if first:
                hit_time = float(event_time[particle])
                wall = int(event_wall[particle])
                first = False
            else:
                hit_time_array, wall_array = _wall_times(p, v, ri, ro)
                hit_time, wall = float(hit_time_array), int(wall_array)
            if hit_time > remaining+time_tolerance:
                p, v = free_drift_cylindrical(p, v, remaining)
                remaining = 0.0
                break
            if bounces >= max_bounces:
                raise ParticleBoundaryError(
                    f"Particle {particle} exceeds max_bounces={max_bounces}; reduce dt or raise the explicit event budget.")
            if wall == 1 and hit_time == 0 and v[0] == 0 and v[1] != 0:
                raise ParticleBoundaryError(
                    f"Particle {particle} starts exactly tangent to the outer wall; this singular grazing billiard state needs a contact policy.")
            elapsed = min(hit_time, remaining)
            if elapsed > 0:
                p, v = free_drift_cylindrical(p, v, elapsed)
            p[0] = ri if wall == 0 else ro
            v[0] = -v[0]
            remaining = max(0.0, remaining-elapsed)
            bounces += 1
            stats["inner_wall_hits" if wall == 0 else "outer_wall_hits"] += 1
        position[particle], velocity[particle] = p, v
        stats["particles_with_hits"] += 1
        stats["max_bounces"] = max(stats["max_bounces"], bounces)
    # Correct only roundoff at an accepted event or an endpoint; large excursions
    # indicate a failed boundary calculation and must not be hidden by clipping.
    if np.any(position[:, 0] < ri-radial_tolerance) or np.any(position[:, 0] > ro+radial_tolerance):
        raise ParticleBoundaryError("Completed drift lies outside radial domain beyond floating-point tolerance.")
    position[:, 0] = np.clip(position[:, 0], ri, ro)
    position[:, 1] %= TWO_PI
    position[:, 2] %= L
    return position.reshape(shape), velocity.reshape(shape), stats


@dataclass(frozen=True)
class NativeInjectionBatch:
    position_rtheta_z: np.ndarray
    velocity_rtheta_z_m_s: np.ndarray
    weights_atoms: np.ndarray
    atom_mass_kg: float
    metadata: dict

    @property
    def injected_mass_kg(self):
        return self.atom_mass_kg*float(np.sum(self.weights_atoms))


def sample_neutral_injection(particle_count, mass_flow_kg_s, dt_s,
                             temperature_K, *, ri=0.04, ro=0.05,
                             amplitude=0.0, mode=1, phase_rad=0.0,
                             atom_mass_kg=XENON_MASS_KG, seed=None):
    """Native (r,theta,z=0) thermal-reservoir neutral inlet, with equal weights.

    Uniform annular area in r; positive theta profile 1+a*cos(m*theta+phase).
    Local v_r/v_theta are Gaussian, and incoming v_z is flux-weighted Rayleigh.
    This is an injector, not a plasma or neutral-transport solver. The periodic
    axial boundary in drift_reflecting is for the PIC verification box, not the
    physical open-anode/open-plume injection problem.
    """
    if not isinstance(particle_count, (int, np.integer)) or isinstance(particle_count, bool) or particle_count < 1:
        raise ValueError("particle_count must be a positive integer.")
    if any(not np.isfinite(v) or v <= 0 for v in (mass_flow_kg_s, dt_s, temperature_K, atom_mass_kg, ri, ro)) or ro <= ri:
        raise ValueError("Positive finite parameters and ri < ro are required.")
    if not np.isfinite(amplitude) or abs(amplitude) >= 1:
        raise ValueError("Require abs(amplitude) < 1 for strictly positive flux.")
    if not isinstance(mode, (int, np.integer)) or isinstance(mode, bool) or mode < 1 or not np.isfinite(phase_rad):
        raise ValueError("Mode must be a positive integer and phase finite.")
    random = np.random.default_rng(seed)
    theta = np.empty(particle_count)
    filled = 0
    while filled < particle_count:
        candidates = random.uniform(0.0, TWO_PI, 2*(particle_count-filled)+16)
        accepted = candidates[random.random(candidates.size)*(1+abs(amplitude))
                              < 1+amplitude*np.cos(mode*candidates+phase_rad)]
        count = min(accepted.size, particle_count-filled)
        theta[filled:filled+count] = accepted[:count]
        filled += count
    radius = np.sqrt(ri*ri+random.random(particle_count)*(ro*ro-ri*ri))
    position = np.column_stack((radius, theta, np.zeros(particle_count)))
    scale = np.sqrt(BOLTZMANN_J_K*temperature_K/atom_mass_kg)
    velocity = np.empty_like(position)
    velocity[:, :2] = random.normal(0.0, scale, (particle_count, 2))
    velocity[:, 2] = scale*np.sqrt(-2*np.log1p(-random.random(particle_count)))
    weights = np.full(particle_count, mass_flow_kg_s*dt_s/(atom_mass_kg*particle_count))
    flux = mass_flow_kg_s/(atom_mass_kg*np.pi*(ro*ro-ri*ri))
    metadata = {
        "coordinates": "native cylindrical (r [m], theta [rad], z [m])",
        "velocity_components": "physical (v_r, v_theta, v_z) [m/s]; v_theta is not angular speed",
        "fidelity": "neutral thermal-reservoir injection only",
        "self_consistent_plasma_solved": False,
        "particle_count": int(particle_count), "mass_flow_kg_s": mass_flow_kg_s,
        "dt_s": dt_s, "temperature_K": temperature_K, "atom_mass_kg": atom_mass_kg,
        "ri_m": ri, "ro_m": ro, "amplitude": amplitude, "mode": int(mode),
        "phase_rad": phase_rad, "seed": seed,
        "mean_surface_number_flux_per_m2_s": flux,
        "implied_mean_reservoir_density_per_m3": flux/(scale/np.sqrt(TWO_PI)),
    }
    return NativeInjectionBatch(position, velocity, weights, atom_mass_kg, metadata)
