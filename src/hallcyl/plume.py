"""Ballistic far-field plume diagnostics from ions that cross the exit plane.

The device domain ends at the open axial exit. This module projects each
exhausted ion along a straight line (collisionless, no plume electric field)
from its exit position and velocity to a far-field hemisphere, and reports
beam current, mass utilization, divergence angles, divergence efficiency and
the angular current-density profile.

It does not solve the plume: plume potential (which further accelerates
ions by roughly the exit-plane potential), charge exchange with background
or plume neutrals, the cathode plume and facility effects are absent. The
estimate of how much the remaining exit potential changes the axial energy is
reported separately as a sensitivity, not as a corrected result.
"""
import numpy as np

from .constants import QE
from .particles import XENON_MASS_KG


def cartesian_velocity(theta, velocity_rtheta_z):
    """Native (r, theta, z) components at angle theta -> Cartesian (x, y, z)."""
    c, s = np.cos(theta), np.sin(theta)
    vr, vt, vz = velocity_rtheta_z.T
    return np.stack([vr*c-vt*s, vr*s+vt*c, vz], axis=-1)


def plume_diagnostics(weights_atoms, position_rtheta_z, velocity_rtheta_z_m_s, duration_s, *,
                      anode_mass_flow_kg_s=None, exit_potential_V=None, far_field_radius_m=1.0, bins=18):
    w = np.asarray(weights_atoms, float); n = len(w)
    out = {'exhausted_ion_macroparticles': int(n), 'window_s': float(duration_s),
           'model': 'ballistic straight-line projection of exhausted ions; no plume field, CEX or cathode plume',
           'far_field_radius_m': float(far_field_radius_m)}
    if n == 0 or duration_s <= 0:
        out['status'] = 'no exhausted ions in the averaging window'
        return out
    pos = np.asarray(position_rtheta_z, float); vel = cartesian_velocity(pos[:, 1], np.asarray(velocity_rtheta_z_m_s, float))
    speed = np.linalg.norm(vel, axis=1); vz = vel[:, 2]
    polar = np.arctan2(np.hypot(vel[:, 0], vel[:, 1]), vz)          # angle from the thrust axis
    current = QE*w/duration_s                                       # A carried by each macroparticle (Xe+)
    beam = float(current.sum())
    order = np.argsort(polar); cumulative = np.cumsum(current[order])/beam
    def quantile_angle(q):
        return float(np.degrees(polar[order][min(np.searchsorted(cumulative, q), n-1)]))
    mass_rate = XENON_MASS_KG*w/duration_s
    axial_momentum = float(np.sum(mass_rate*vz)); total_momentum = float(np.sum(mass_rate*speed))
    forward = vz > 0
    forward_axial = float(np.sum(mass_rate[forward]*vz[forward])); forward_total = float(np.sum(mass_rate[forward]*speed[forward]))
    edges = np.linspace(0, np.pi/2, bins+1)
    # Forward hemisphere only: backward/sideways current is reported separately, not clipped into the 90 deg bin.
    hist, _ = np.histogram(polar[forward], bins=edges, weights=current[forward])
    solid = 2*np.pi*(np.cos(edges[:-1])-np.cos(edges[1:]))
    out.update({
        'beam_current_A': beam,
        'beam_mass_flow_kg_s': float(mass_rate.sum()),
        'ion_axial_momentum_flux_N': axial_momentum,
        'mean_ion_energy_eV': float(np.sum(current*.5*XENON_MASS_KG*speed**2/QE)/beam),
        'backward_or_sideways_fraction': float(current[vz <= 0].sum()/beam),
        'divergence_half_angle_50_deg': quantile_angle(.5),
        'divergence_half_angle_90_deg': quantile_angle(.9),
        'divergence_half_angle_95_deg': quantile_angle(.95),
        'current_weighted_mean_cos': float(np.sum(current*np.cos(polar))/beam),
        # Forward ions only, so a backward beam cannot score as perfectly collimated; scaled by the forward share
        # of momentum so backward ions still lower it.
        'divergence_efficiency': (float((forward_axial/forward_total)**2*max(axial_momentum, 0.)/forward_axial)
                                  if forward_total > 0 and forward_axial > 0 else None),
        'far_field_polar_bin_edges_deg': np.degrees(edges).tolist(),
        'far_field_current_density_A_m2': (hist/(solid*far_field_radius_m**2)).tolist(),
        'status': 'diagnostic; transient start-up statistics' })
    if anode_mass_flow_kg_s:
        out['mass_utilization'] = float(mass_rate.sum()/anode_mass_flow_kg_s)
    if exit_potential_V is not None:
        # Sensitivity only: all remaining exit potential converted to axial energy.
        gain = 2*QE*max(float(exit_potential_V), 0.)/XENON_MASS_KG
        vz_far = np.sign(vz)*np.sqrt(np.maximum(vz**2+gain, 0.))
        out['exit_potential_V'] = float(exit_potential_V)
        out['axial_momentum_flux_if_exit_potential_fully_converted_N'] = float(np.sum(mass_rate*vz_far))
    return out
