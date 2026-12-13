"""Current-driven closed circular windings in native cylindrical components.

The source is a set of coaxial circular turn paths in vacuum. Fields are direct
Biot--Savart / vector-potential line integrals, not a fitted B-versus-I multiplier.
Positions are (r [m], theta [rad], z [m]); returned physical components are
(r, theta, z). No Cartesian particle state is constructed or advanced.

Each winding models N coincident circular paths at its mean radius and axial
location. Wire area determines conductor length/resistance/mass, and excludes
field queries inside the wire tube. It does NOT supply an internal finite-wire
field, winding-pack layers, lead geometry, iron, saturation, or plasma response.
Copper-like material defaults and all example dimensions are illustrative.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


MU0 = 1.25663706212e-6  # H/m; same constant as the independent vacuum-coil reference.


@dataclass(frozen=True)
class CircularWinding:
    radius_m: float
    axial_position_m: float
    turns: int
    wire_radius_m: float | None = None
    wire_cross_section_m2: float | None = None
    resistivity_ref_ohm_m: float = 1.68e-8
    resistance_reference_K: float = 293.15
    alpha_per_K: float = 0.00393
    density_kg_m3: float = 8960.0
    specific_heat_J_kg_K: float = 385.0

    def __post_init__(self):
        if not np.isfinite(self.radius_m) or self.radius_m <= 0 or not np.isfinite(self.axial_position_m):
            raise ValueError("Coil radius must be positive and all positions finite.")
        if not isinstance(self.turns, (int, np.integer)) or isinstance(self.turns, bool) or self.turns == 0:
            raise ValueError("turns must be a nonzero integer; its sign sets winding polarity.")
        if (self.wire_radius_m is None) == (self.wire_cross_section_m2 is None):
            raise ValueError("Specify exactly one of wire_radius_m and wire_cross_section_m2.")
        wire_size = self.wire_radius_m if self.wire_radius_m is not None else self.wire_cross_section_m2
        if not np.isfinite(wire_size) or wire_size <= 0:
            raise ValueError("Wire radius or area must be positive and finite.")
        if self.effective_wire_radius_m >= self.radius_m:
            raise ValueError("Wire radius must be smaller than the circular turn radius.")
        for name in ("resistivity_ref_ohm_m", "resistance_reference_K", "density_kg_m3", "specific_heat_J_kg_K"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")
        if not np.isfinite(self.alpha_per_K) or self.alpha_per_K < 0:
            raise ValueError("alpha_per_K must be nonnegative and finite.")

    @property
    def effective_wire_radius_m(self):
        return float(self.wire_radius_m if self.wire_radius_m is not None
                     else np.sqrt(self.wire_cross_section_m2/np.pi))

    @property
    def conductor_area_m2(self):
        return float(self.wire_cross_section_m2 if self.wire_cross_section_m2 is not None
                     else np.pi*self.wire_radius_m**2)

    @property
    def conductor_length_m(self):
        """Total circular path length; lead length and winding layers are omitted."""
        return float(abs(self.turns)*2*np.pi*self.radius_m)

    @property
    def resistance_ref_ohm(self):
        return self.resistivity_ref_ohm_m*self.conductor_length_m/self.conductor_area_m2

    def resistance(self, temperature_K):
        temperature = np.asarray(temperature_K, dtype=float)
        value = self.resistance_ref_ohm*(1+self.alpha_per_K*(temperature-self.resistance_reference_K))
        if np.any(~np.isfinite(temperature)) or np.any(temperature <= 0) or np.any(value <= 0):
            raise ValueError("Temperature is nonphysical or outside the positive-resistance material law.")
        return float(value) if value.ndim == 0 else value

    @property
    def conductor_mass_kg(self):
        return self.density_kg_m3*self.conductor_length_m*self.conductor_area_m2

    @property
    def thermal_capacity_J_K(self):
        return self.conductor_mass_kg*self.specific_heat_J_kg_K

    def thin_wire_self_inductance_H(self, *, include_internal=False):
        """Thin circular-path estimate, NOT a calibrated complete coil inductance.

        L_ext ~= mu0*N^2*a*[log(8*a/b)-2]. The optional internal term is
        mu0*abs(N)*a/4 for separate uniform-current round conductors. N^2 assumes
        coincident turn paths; real pack spacing/lead/core geometry changes L.
        The external-only value does not include a second stored field energy.
        Select either this lumped estimate or a field-resolved port convention.
        """
        b = self.effective_wire_radius_m
        if b/self.radius_m > 0.1:
            raise ValueError("Thin-wire inductance estimate requires wire_radius/coil_radius <= 0.1.")
        external = MU0*self.turns**2*self.radius_m*(np.log(8*self.radius_m/b)-2)
        internal = MU0*abs(self.turns)*self.radius_m/4 if include_internal else 0.0
        return float(external+internal)

    def field_per_amp(self, positions_rtheta_z, *, n_phi=512, rtol=1e-8, max_n_phi=16384,
                      interior='reject'):
        """Return (B [T/A], A [T*m/A]) from converged azimuthal quadrature.

        Positive current with positive turns is counterclockwise viewed from
        +z. Ar=Az=Btheta=0. The Atheta integral is mu0*N*a/(4*pi) times
        integral(cos(phi)/distance dphi), in a vector-potential gauge regular
        at the axis and vanishing at infinity. Geometry is static: callers
        should cache these unit-current maps.

        ``interior`` selects points inside/on the round-wire tube:
        'reject' (default) raises instead of silently smoothing a filament;
        'uniform_current' uses the filament field at the tube surface point
        along the same minor-radius direction plus the exact self-field change
        of a straight round conductor with uniform current,
        dA_theta = mu0*N/(4*pi)*(1-rho^2/a^2), dB = mu0*N/(2*pi*a)*(rho/a-1)
        around the wire. A and B are continuous at the surface; the omitted
        curvature terms are O(a/R) of the self part.
        """
        if interior not in ('reject','uniform_current'):
            raise ValueError("interior must be 'reject' or 'uniform_current'")
        positions = np.asarray(positions_rtheta_z, dtype=float)
        if positions.ndim < 1 or positions.shape[-1] != 3 or not np.all(np.isfinite(positions)):
            raise ValueError("Positions must be finite native vectors with final dimension 3.")
        if np.any(positions[..., 0] < 0):
            raise ValueError("Field radius must be nonnegative.")
        if not isinstance(n_phi, (int, np.integer)) or isinstance(n_phi, bool) or n_phi < 32:
            raise ValueError("n_phi must be an integer >= 32.")
        if not isinstance(max_n_phi, (int, np.integer)) or max_n_phi < 2*n_phi:
            raise ValueError("max_n_phi must allow at least one quadrature doubling.")
        if not np.isfinite(rtol) or not 0 < rtol < 1:
            raise ValueError("Quadrature rtol must lie between zero and one.")
        shape = positions.shape
        points = positions.reshape(-1, 3)
        radius, dz = points[:, 0], points[:, 2]-self.axial_position_m
        distance_to_path = np.hypot(radius-self.radius_m, dz)
        wire = self.effective_wire_radius_m
        inside = distance_to_path <= wire
        if np.any(inside) and interior == 'reject':
            raise ValueError("Requested field point is inside/on the finite-wire exclusion tube.")
        if np.any(inside):
            rho = distance_to_path[inside]
            safe = np.where(rho > 0, rho, 1.)
            unit_r = np.where(rho > 0, (radius[inside]-self.radius_m)/safe, 1.)
            unit_z = np.where(rho > 0, dz[inside]/safe, 0.)
            radius, dz = radius.copy(), dz.copy()
            # Evaluate the filament just outside the exclusion tube, then add the in-wire self-field change.
            surface = wire*(1+1e-12)
            radius[inside] = self.radius_m+surface*unit_r; dz[inside] = surface*unit_z
        b, a = self._converged(radius, dz, n_phi, rtol, max_n_phi)
        if np.any(inside):
            fraction = rho/wire
            a[inside, 1] += MU0*self.turns/(4*np.pi)*(1-fraction**2)
            change = MU0*self.turns/(2*np.pi*wire)*(fraction-1)
            b[inside, 0] += change*unit_z; b[inside, 2] -= change*unit_r
        return b.reshape(shape), a.reshape(shape)

    def _converged(self, radius, dz, n_phi, rtol, max_n_phi):
        coarse_b, coarse_a = self._quadrature(radius, dz, n_phi)
        while n_phi < max_n_phi:
            n_phi = min(2*n_phi, max_n_phi)
            fine_b, fine_a = self._quadrature(radius, dz, n_phi)
            b_error = np.linalg.norm(fine_b-coarse_b, axis=1)
            a_error = np.linalg.norm(fine_a-coarse_a, axis=1)
            bad = ((b_error > rtol*np.linalg.norm(fine_b, axis=1))
                   | (a_error > rtol*np.linalg.norm(fine_a, axis=1)))
            if not np.any(bad):
                return fine_b, fine_a
            coarse_b, coarse_a = fine_b, fine_a
        # Unconverged points near the path (thin wires: the trapezoid rule needs n_phi*a/R >~ 28) use the
        # closed form (complete elliptic integrals, K from 1-m), which is exact as m -> 1. Far from the wire
        # non-convergence only means rtol is below the roundoff floor; the closed form cancels there (m -> 0),
        # so the finest quadrature is kept.
        a = self.radius_m
        m1 = ((a-radius)**2+dz**2)/((a+radius)**2+dz**2)
        near = bad & (m1 < .01)
        if np.any(near):
            fine_b[near], fine_a[near] = self._elliptic(radius[near], dz[near])
        return fine_b, fine_a

    def _elliptic(self, radius, dz):
        from scipy.special import ellipe, ellipkm1
        a = self.radius_m
        far2 = (a+radius)**2+dz**2; near2 = (a-radius)**2+dz**2
        m1 = near2/far2; m = 1-m1
        K, E = ellipkm1(m1), ellipe(m)
        c = MU0*self.turns/(2*np.pi*np.sqrt(far2))
        b = np.zeros((radius.size, 3)); vector = np.zeros_like(b)
        b[:, 0] = c*dz/radius*(-K+(a*a+radius**2+dz**2)/near2*E)
        b[:, 2] = c*(K+(a*a-radius**2-dz**2)/near2*E)
        vector[:, 1] = MU0*self.turns/np.pi*np.sqrt(a/radius)/np.sqrt(m)*((1-m/2)*K-E)
        return b, vector

    def _quadrature(self, radius, dz, n_phi):
        b = np.zeros((radius.size, 3))
        a_vector = np.zeros_like(b)
        a = self.radius_m
        phi = 2*np.pi*np.arange(n_phi)/n_phi
        cosine = np.cos(phi)[None, :]
        prefactor = MU0*self.turns*a/(2*n_phi)
        for start in range(0, radius.size, 128):
            sl = slice(start, min(start+128, radius.size))
            rr, zz = radius[sl, None], dz[sl, None]
            # This form avoids cancellation in r^2+a^2-2*a*r near a wire.
            distance2 = (rr-a)**2+zz**2+2*a*rr*(1-cosine)
            inv_distance = 1/np.sqrt(distance2)
            inv_distance3 = inv_distance/distance2
            b[sl, 0] = prefactor*np.sum(zz*cosine*inv_distance3, axis=1)
            b[sl, 2] = prefactor*np.sum((a-rr*cosine)*inv_distance3, axis=1)
            a_vector[sl, 1] = prefactor*np.sum(cosine*inv_distance, axis=1)
        # Atheta tends to zero linearly at the axis. A direct sum of positive
        # and negative cos(phi) terms loses relative precision there. The
        # regular on-axis series avoids that cancellation; its omitted terms
        # are O((r/scale)^4) ~ 1e-16 relative at this threshold (1e-7 left cancellation noise ~1e-7).
        near_axis = radius <= 1e-4*np.sqrt(a*a+dz*dz)
        rr, zz = radius[near_axis], dz[near_axis]
        scale = a*a+zz*zz
        coefficient = MU0*self.turns*a*a/2
        b_axis = coefficient/scale**1.5
        b_axis_second = 3*coefficient*(4*zz*zz-a*a)/scale**3.5
        b_axis_third = 3*coefficient*zz*(15*a*a-20*zz*zz)/scale**4.5
        b[near_axis, 0] = 1.5*coefficient*zz*rr/scale**2.5+rr**3*b_axis_third/16
        b[near_axis, 2] = b_axis-rr*rr*b_axis_second/4
        a_vector[near_axis, 1] = rr*b_axis/2-rr**3*b_axis_second/16
        return b, a_vector


def fields_from_currents(windings, currents_A, positions_rtheta_z, **quadrature_options):
    """Superpose closed-winding B and A with their actual signed currents."""
    windings = tuple(windings)
    currents = np.asarray(currents_A, dtype=float)
    if currents.shape != (len(windings),) or not np.all(np.isfinite(currents)):
        raise ValueError("Provide one finite current per winding.")
    positions = np.asarray(positions_rtheta_z, dtype=float)
    if positions.ndim < 1 or positions.shape[-1] != 3 or not np.all(np.isfinite(positions)):
        raise ValueError("Positions must be finite native vectors with final dimension 3.")
    if np.any(positions[..., 0] < 0):
        raise ValueError("Field radius must be nonnegative.")
    magnetic, potential = np.zeros_like(positions), np.zeros_like(positions)
    for winding, current in zip(windings, currents):
        b_unit, a_unit = winding.field_per_amp(positions, **quadrature_options)
        magnetic += current*b_unit
        potential += current*a_unit
    return magnetic, potential


def inductive_electric_field(vector_potential_per_amp, current_old_A, current_new_A, dt_s):
    """Return -dA/dt for a static winding shape, in physical cylindrical V/m."""
    potential = np.asarray(vector_potential_per_amp, dtype=float)
    if potential.ndim < 1 or potential.shape[-1] != 3 or not np.all(np.isfinite(potential)):
        raise ValueError("Vector potential must be finite with final dimension 3.")
    if not all(np.isfinite(value) for value in (current_old_A, current_new_A, dt_s)) or dt_s <= 0:
        raise ValueError("Currents must be finite and dt positive.")
    return -potential*((current_new_A-current_old_A)/dt_s)


def series_inductance_approx(windings, *, include_internal=False, **quadrature_options):
    """Approximate series L including mutual linkage; never sum self-L alone.

    Self terms use the documented thin-wire cutoff estimate. Mutual terms use
    lambda_j = N_j*2*pi*a_j*A_theta_from_i(a_j,z_j) for one amp in i. All coils
    carry the same series current, and signed turns set relative polarity.
    This remains a vacuum, coincident-turn-path approximation, not measured L.
    """
    coils = tuple(windings)
    if not coils:
        raise ValueError("At least one winding is required.")
    value = sum(coil.thin_wire_self_inductance_H(include_internal=include_internal) for coil in coils)
    for i, first in enumerate(coils):
        for second in coils[i+1:]:
            separation = np.hypot(first.radius_m-second.radius_m, first.axial_position_m-second.axial_position_m)
            if separation <= first.effective_wire_radius_m+second.effective_wire_radius_m:
                raise ValueError("Modeled winding wire tubes overlap.")
            _, potential = first.field_per_amp([second.radius_m, 0.0, second.axial_position_m], **quadrature_options)
            mutual = second.turns*2*np.pi*second.radius_m*potential[1]
            value += 2*mutual
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Approximate series inductance is not positive; revise winding geometry/model.")
    return float(value)
