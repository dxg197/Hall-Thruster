"""Paired electron/sheath/material exchange at an unresolved floating wall.

This is a classical Maxwellian, electron-repelling sheath closure. Its ion
current is a supplied physical current, which may be estimated from weighted
particle events. An empty event bin does not establish an infinite physical
sheath: it receives zero exchange here and is explicitly marked inactive.
Sparse event estimates require particle/time-averaging convergence studies.
"""
from dataclasses import dataclass
import numpy as np
from .constants import QE, ME


@dataclass(frozen=True)
class FloatingWallExchange:
    sheath_drop_V: np.ndarray
    ion_count: np.ndarray
    incident_electron_count: np.ndarray
    emitted_electron_count: np.ndarray
    electron_energy_out_J: np.ndarray
    ion_sheath_work_J: np.ndarray
    incident_electron_material_energy_J: np.ndarray
    emitted_electron_energy_J: np.ndarray
    material_net_additional_energy_J: np.ndarray
    exchange_residual_J: float


@dataclass(frozen=True)
class FloatingWallCoefficients:
    ion_current_A: np.ndarray
    secondary_yield: np.ndarray
    secondary_temperature_eV: np.ndarray
    log_current_ratio: np.ndarray
    coefficient_W_eV: np.ndarray
    constant_W: np.ndarray
    active: np.ndarray

    def evaluate(self, electron_temperature_eV, dt_s):
        """Evaluate the same lagged-ratio closure at the accepted fluid Te.

        Electron energy removed at the sheath edge equals ion acceleration
        through the unresolved sheath plus net electron energy left in the
        material. Ion kinetic energy already in the particle and recombination
        energy are additional, separate entries in the material ledger.
        """
        te=np.broadcast_to(np.asarray(electron_temperature_eV,float),self.ion_current_A.shape)
        if np.any(~np.isfinite(te)) or np.any(te<=0) or not np.isfinite(dt_s) or dt_s<=0:
            raise ValueError('Require positive finite Te and dt for wall exchange')
        ni=self.ion_current_A*dt_s/QE
        primary=ni/(1-self.secondary_yield)
        secondary=self.secondary_yield*primary
        drop=self.log_current_ratio*te
        sheath=self.ion_current_A*dt_s*drop
        incoming=2*QE*primary*te
        outgoing=2*QE*secondary*self.secondary_temperature_eV
        fluid=(self.coefficient_W_eV*te+self.constant_W)*dt_s
        material=sheath+incoming-outgoing
        return FloatingWallExchange(drop,ni,primary,secondary,fluid,sheath,
            incoming,outgoing,material,float(np.sum(fluid-material)))


BOHM_EDGE_DENSITY_FACTOR = float(np.exp(-.5))


def bohm_ion_current(electron_density_m3, electron_temperature_eV, area_m2, ion_mass_kg):
    """Cold-ion Bohm current e*n*exp(-1/2)*sqrt(e*Te/m_i)*A at a sheath edge."""
    ne,te,area=np.broadcast_arrays(*[np.asarray(x,float) for x in (electron_density_m3,electron_temperature_eV,area_m2)])
    if np.any(~np.isfinite(ne)) or np.any(ne<=0) or np.any(~np.isfinite(te)) or np.any(te<=0) or np.any(area<=0) or not ion_mass_kg>0:
        raise ValueError('Invalid Bohm-current density, temperature, area or ion mass')
    return QE*ne*BOHM_EDGE_DENSITY_FACTOR*np.sqrt(QE*te/ion_mass_kg)*area


def floating_wall_coefficients(ion_current_A,electron_density_m3,electron_temperature_eV,
                               area_m2,*,secondary_yield=0.,secondary_temperature_eV=2.,
                               sheath_current_A=None):
    """Coefficients for outward wall heat P = a*Te_new+b, with frozen log ratio.

    Positive ion current enters the material. The current balance is
    I_i = (1-gamma)*I_primary. A retarding sheath requires
    (1-gamma)*I_saturation/I_i > 1. The logarithmic ratio uses the supplied
    old/predicted temperature; accepting Te_new without iteration is an
    explicit partitioning approximation, exposed by this API.

    The electron loss is I_i*[DeltaV + 2*Te/(1-gamma)
                              -2*gamma*T_secondary/(1-gamma)].
    This includes precisely the ion sheath work that SurfaceModel must add
    only when it is unresolved in the particle trajectory.

    ``sheath_current_A`` (default: ``ion_current_A``) is the current that sets
    the drop DeltaV = Te*ln((1-gamma)*I_sat/I_sheath). Passing a time-averaged
    physical estimate removes macro-particle shot noise from DeltaV while the
    exchanged energy still pairs with the ions that actually reached the wall
    (``ion_current_A``), so the material ledger receives sheath work only in
    cells with incident ions. It must be positive wherever ion current is.
    """
    inputs=np.broadcast_arrays(*[np.asarray(x,float) for x in (ion_current_A,
        electron_density_m3,electron_temperature_eV,area_m2,secondary_yield,secondary_temperature_eV)])
    ii,ne,te,area,gamma,tsec=[x.copy() for x in inputs]
    if any(np.any(~np.isfinite(x)) for x in inputs) or np.any(ii<0) or np.any(ne<=0) or np.any(te<=0) or np.any(area<=0) or np.any(tsec<0):
        raise ValueError('Invalid floating-wall current, density, temperature or area')
    if np.any(gamma<0) or np.any(gamma>=1):
        raise ValueError('Classical floating closure needs 0<=gamma<1; SCL/inverse model required otherwise')
    if sheath_current_A is None:
        drive=ii
    else:
        drive=np.broadcast_to(np.asarray(sheath_current_A,float),ii.shape).copy()
        if np.any(~np.isfinite(drive)) or np.any(drive<0) or np.any((ii>0)&(drive<=0)):
            raise ValueError('Sheath-drive current must be finite, nonnegative and positive where ions arrive')
    saturation=QE*ne*area*np.sqrt(QE*te/(2*np.pi*ME))
    active=ii>0
    ratio=np.divide((1-gamma)*saturation,drive,out=np.ones_like(ii),where=active)
    if np.any(active&(ratio<=1)):
        raise ValueError('Ion-current estimate exceeds classical retarding-sheath capacity; inspect sampling or use a dynamic/sheath-resolved boundary')
    logratio=np.log(ratio)
    coefficient=ii*(logratio+2/(1-gamma))
    constant=-2*ii*gamma*tsec/(1-gamma)
    return FloatingWallCoefficients(ii,gamma,tsec,logratio,coefficient,constant,active)


def pooled_sheath_flux(factor_ring, ion_current_A, bohm_current_A, weight, floor=1e-3):
    """Theta-pooled, Bohm-normalized wall ion flux average for the floating-sheath drop.

    ``factor_ring`` (nz,) is the exponential average F of (ring ion current)/(ring Bohm current) at each
    axial position; ``ion_current_A`` and ``bohm_current_A`` are (ntheta, nz) wall-cell values and ``weight``
    is 1-exp(-dt/tau). Returns (drive_A, new_factor_ring, diagnostics). The drive uses the pre-step average
    F*I_Bohm (a cell is evaluated because it was hit, so folding that hit in first biased the drop low),
    floored at ``floor`` to stay positive. Pooling over theta multiplies the hits per averaging time by
    ntheta; the leading pre-hit bias is +K/(4F) Te with K the per-hit jump of F.
    """
    factor_ring = np.asarray(factor_ring, float); ion = np.asarray(ion_current_A, float)
    bohm = np.asarray(bohm_current_A, float)
    if ion.shape != bohm.shape or factor_ring.shape != ion.shape[1:] or not 0 < weight <= 1:
        raise ValueError('pooled_sheath_flux needs (ntheta,nz) currents, an (nz,) average and 0<weight<=1')
    if np.any(bohm <= 0) or np.any(ion < 0) or not np.all(np.isfinite(ion)):
        raise ValueError('Bohm currents must be positive and ion currents finite and nonnegative')
    ring_bohm = bohm.sum(axis=0); ring_ion = ion.sum(axis=0)
    new = (1-weight)*factor_ring+weight*ring_ion/ring_bohm
    drive = np.maximum(factor_ring, floor)[None, :]*bohm
    jump = weight*ion/ring_bohm[None, :]
    hit = ion > 0
    kick = float(jump.max()) if hit.any() else 0.
    ratio = np.broadcast_to(new, ion.shape)[hit]/jump[hit]
    return drive, new, {'kick_max': kick, 'hits_per_tau_min': float(ratio.min()) if hit.any() else None}
