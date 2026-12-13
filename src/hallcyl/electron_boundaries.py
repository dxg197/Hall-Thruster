"""Explicit electron-energy reservoir closures at the axial terminals.

These are boundary conditions on the quasineutral electron-fluid energy
equation, not a resolved electrode sheath or cathode attachment model.
Temperatures are in eV (k_B T / e); currents are conventional electrical
currents in A, and face power is positive along the native face orientation.
Radial wall/sheath closures are deliberately outside this module.
"""
from dataclasses import dataclass
from numbers import Real

import numpy as np


def _positive_scalar(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or value <= 0):
        raise ValueError(f'{name} must be a finite positive scalar')
    return float(value)


@dataclass(frozen=True)
class ElectronTerminalBoundary:
    """Thermal closure for one axial terminal.

    ``inflow_temperature_eV`` is required even for a normally outgoing
    terminal: a face can reverse its electron-flow direction. It represents
    the external *plasma* reservoir, not the electrode solid temperature.

    ``fixed_temperature`` applies a conductive Dirichlet reservoir. If its
    temperature is omitted, the explicitly supplied inflow temperature is
    also used for conduction. ``zero_flux`` suppresses only conductive heat
    flow; fluid enthalpy still crosses the boundary with the electrons.

    A distinct conduction temperature describes an independently specified
    thermal reservoir; it is not a silently imposed energy source. Its
    signed energy exchange must be retained in the terminal energy ledger.
    """
    inflow_temperature_eV: float
    conduction: str = 'fixed_temperature'
    conduction_temperature_eV: float | None = None

    def __post_init__(self):
        object.__setattr__(self, 'inflow_temperature_eV',
                           _positive_scalar(self.inflow_temperature_eV,
                                            'inflow_temperature_eV'))
        if self.conduction not in ('fixed_temperature', 'zero_flux'):
            raise ValueError('conduction must be fixed_temperature or zero_flux')
        if self.conduction == 'zero_flux':
            if self.conduction_temperature_eV is not None:
                raise ValueError('zero_flux has no conduction_temperature_eV')
        elif self.conduction_temperature_eV is not None:
            object.__setattr__(self, 'conduction_temperature_eV',
                               _positive_scalar(self.conduction_temperature_eV,
                                                'conduction_temperature_eV'))

    @property
    def fixed_temperature_eV(self):
        """Effective conductive reservoir temperature, or None at zero flux."""
        if self.conduction == 'zero_flux':
            return None
        if self.conduction_temperature_eV is None:
            return self.inflow_temperature_eV
        return self.conduction_temperature_eV

    def as_dict(self):
        return {'inflow_temperature_eV': self.inflow_temperature_eV,
                'conduction': self.conduction,
                'conduction_temperature_eV': self.fixed_temperature_eV}


@dataclass(frozen=True)
class ElectronEnergyBoundaries:
    """Independently configured anode-side and cathode-side reservoirs."""
    anode: ElectronTerminalBoundary
    cathode: ElectronTerminalBoundary

    def __post_init__(self):
        if not isinstance(self.anode, ElectronTerminalBoundary):
            raise TypeError('anode must be an ElectronTerminalBoundary')
        if not isinstance(self.cathode, ElectronTerminalBoundary):
            raise TypeError('cathode must be an ElectronTerminalBoundary')

    @classmethod
    def legacy_fixed_temperature(cls, temperature_eV=2.):
        """Selectable historical baseline: equal fixed reservoirs at both ends."""
        terminal = ElectronTerminalBoundary(temperature_eV)
        return cls(anode=terminal, cathode=terminal)

    def as_dict(self):
        return {'anode': self.anode.as_dict(), 'cathode': self.cathode.as_dict(),
                'model': 'quasineutral fluid thermal reservoir closure',
                'enthalpy': 'upwind 5/2 electron-temperature fluid enthalpy',
                'resolved_sheath': False, 'resolved_cathode_attachment': False,
                'automatic_emitter_temperature_link': False}


@dataclass(frozen=True)
class BoundElectronEnergyBoundaries:
    """Native-face data for conservative energy assembly.

    Arrays are read-only. Inflow temperatures are NaN away from the two axial
    terminals so accidental use for a radial wall is detectable. The
    conduction multiplier changes only the selected axial boundary rows;
    the existing interior thermal operator and radial sheath model remain
    the caller's responsibility.
    """
    inflow_temperature_eV: np.ndarray
    conduction_multiplier: np.ndarray
    temperature_gradient_offset_eV_m: np.ndarray
    metadata: dict


def _terminal_masks(faces):
    n = faces.nfaces
    anode = np.asarray(faces.anode, dtype=bool)
    cathode = np.asarray(faces.cathode, dtype=bool)
    left = np.asarray(faces.left)
    right = np.asarray(faces.right)
    axis = np.asarray(faces.axis)
    if any(a.shape != (n,) for a in (anode, cathode, left, right, axis)):
        raise ValueError('Terminal face arrays must match nfaces')
    if (np.any(anode & cathode)
            or np.any(anode & ~((left < 0) & (right >= 0) & (axis == 2)))
            or np.any(cathode & ~((right < 0) & (left >= 0) & (axis == 2)))
            or not np.any(anode) or not np.any(cathode)):
        raise ValueError('Expected disjoint oriented axial anode/cathode faces')
    return anode, cathode


def bind_electron_energy_boundaries(faces, boundaries):
    """Build thermal boundary data for an OpenCylindricalFaces topology.

    With the existing normal derivative ``D`` and conductivity ``kappa``::

        kappa = kappa * bound.conduction_multiplier
        flux_operator = -diag(kappa * faces.area) @ faces.D
        flux_offset = -kappa * faces.area * bound.temperature_gradient_offset_eV_m

    This applies a true zero *conductive flux* by zeroing the entire relevant
    boundary row, not just its reservoir offset. It must not zero the
    upwind advective term. Use the normal thermal derivative D, not an
    electrical Hall-current boundary elimination or reconstruction.
    """
    if not isinstance(boundaries, ElectronEnergyBoundaries):
        raise TypeError('boundaries must be ElectronEnergyBoundaries')
    anode, cathode = _terminal_masks(faces)
    distance = np.asarray(faces.distance, dtype=float)
    if (distance.shape != (faces.nfaces,)
            or np.any(~np.isfinite(distance)) or np.any(distance <= 0)):
        raise ValueError('Face distances must be finite positive meters')
    inflow = np.full(faces.nfaces, np.nan)
    multiplier = np.ones(faces.nfaces)
    gradient = np.zeros(faces.nfaces)
    for mask, policy, sign in ((anode, boundaries.anode, -1.),
                               (cathode, boundaries.cathode, 1.)):
        inflow[mask] = policy.inflow_temperature_eV
        if policy.conduction == 'zero_flux':
            multiplier[mask] = 0.
        else:
            gradient[mask] = sign * policy.fixed_temperature_eV / distance[mask]
    for array in (inflow, multiplier, gradient):
        array.setflags(write=False)
    return BoundElectronEnergyBoundaries(inflow, multiplier, gradient,
                                         boundaries.as_dict())


def terminal_energy_ledger(faces, advective_flux_W, conductive_flux_W, dt_s):
    """Separate signed axial energy exchange into enthalpy and conduction.

    Input fluxes are *integrated face powers*, not W/m^2: positive along
    +z at either terminal. The result is positive out of the plasma domain,
    negative into it. Incoming/outgoing enthalpy are also returned separately
    as positive magnitudes. Conduction may independently heat or cool a
    reservoir. All entries are energy in joules over this step.

    Pass the same evaluated flux arrays used by the energy update; this
    diagnostic must not reconstruct a different numerical boundary flux.
    """
    dt = _positive_scalar(dt_s, 'dt_s')
    anode, cathode = _terminal_masks(faces)
    adv = np.asarray(faces.flatten(advective_flux_W), dtype=float)
    cond = np.asarray(faces.flatten(conductive_flux_W), dtype=float)
    if (adv.shape != (faces.nfaces,) or cond.shape != (faces.nfaces,)
            or not np.all(np.isfinite(adv)) or not np.all(np.isfinite(cond))):
        raise ValueError('Energy fluxes must be finite face powers in W')
    ledger = {}
    for name, mask, sign in (('anode', anode, -1.), ('cathode', cathode, 1.)):
        adv_out = sign * adv[mask] * dt
        cond_out = sign * cond[mask] * dt
        adv_total = float(np.sum(adv_out))
        cond_total = float(np.sum(cond_out))
        ledger[name] = {
            'advective_outward_J': adv_total,
            'conductive_outward_J': cond_total,
            'total_outward_J': adv_total + cond_total,
            'advective_incoming_J': float(np.sum(np.maximum(-adv_out, 0.))),
            'advective_outgoing_J': float(np.sum(np.maximum(adv_out, 0.))),
        }
    return ledger
