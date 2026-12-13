"""Small conservative operators, exposed for independent verification."""
from __future__ import annotations
import numpy as np
from .constants import XENON_ATOM_MASS_KG as MI, ELEMENTARY_CHARGE_C as QE


def velocity(density, momentum_density):
    # momentum_density denotes n*u, not SI mass-momentum density.
    return np.divide(momentum_density, density, out=np.zeros_like(density), where=density > 0)


def kinetic_energy(density, momentum_density, cell_volume_m3):
    u = velocity(density, momentum_density)
    return float(0.5 * MI * np.sum(density * u**2) * cell_volume_m3)


def electric_kick(density, momentum_density, electric_field_V_m, dt_s):
    """Exact constant-position cold singly charged ion acceleration substep."""
    return momentum_density + density*(QE*np.asarray(electric_field_V_m)/MI)*dt_s


def conservative_ionization(nn, ni, ion_flux_density, rate_m3_s, dt_s, neutral_speed_m_s):
    """Exact frozen-rate reaction: d ni/dt = k*ni*nn and nn+ni conserved.

    Quasineutrality ne=ni is a local rate approximation only. Momentum of
    newly created ions starts at the neutral directed speed. Return numerical
    momentum-mixing loss per unit volume [J/m3], not a modeled heat source.
    """
    if dt_s < 0 or np.any(nn < 0) or np.any(ni < 0) or np.any(np.asarray(rate_m3_s) < 0):
        raise ValueError("Reaction inputs must be nonnegative")
    total = nn + ni
    attenuation = np.exp(-np.asarray(rate_m3_s) * total * dt_s)
    denom = ni + nn * attenuation
    reacted = np.divide(ni * nn * (-np.expm1(-np.asarray(rate_m3_s)*total*dt_s)), denom, out=np.zeros_like(total), where=denom > 0)
    reacted = np.minimum(reacted, nn)  # roundoff guard; analytical result is bounded by nn
    old_u = velocity(ni, ion_flux_density)
    next_ni = ni + reacted
    next_p = ion_flux_density + reacted * neutral_speed_m_s
    new_u = velocity(next_ni, next_p)
    mixing_loss = 0.5 * MI * (ni*old_u**2 + reacted*neutral_speed_m_s**2 - next_ni*new_u**2)
    return nn-reacted, next_ni, next_p, reacted, mixing_loss


def advect_positive(nn, ni, pi, un, inlet, dt_s, dx_m):
    """Donor-cell finite-volume transport for positive axial velocities.

    Outlet is free outflow; anode inflow is specified as number flux. This
    reduced operator deliberately cannot represent ion backflow or pressure.
    """
    u = velocity(ni, pi)
    if un < 0 or np.any(u < 0):
        raise ValueError("Reduced advection supports positive axial velocities only")
    if dt_s * max(un, float(np.max(u))) / dx_m > 1 + 1e-12:
        raise ValueError("Advection positivity CFL exceeded")
    fn = np.concatenate(([inlet["neutral_number_flux_m2_s"]], nn*un))
    fi = np.concatenate(([inlet["ion_number_flux_m2_s"]], pi))
    fp = np.concatenate(([inlet["ion_number_flux_m2_s"] * inlet["ion_speed_m_s"]], pi*u))
    result = (nn - dt_s/dx_m*np.diff(fn), ni - dt_s/dx_m*np.diff(fi), pi - dt_s/dx_m*np.diff(fp))
    if any(np.any(a < -1e-10) for a in result):
        raise FloatingPointError("Negative conservative state; refusing silent density floors")
    return (*result, fn, fi, fp)
