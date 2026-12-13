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


def floating_wall_coefficients(ion_current_A,electron_density_m3,electron_temperature_eV,
                               area_m2,*,secondary_yield=0.,secondary_temperature_eV=2.):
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
    """
    inputs=np.broadcast_arrays(*[np.asarray(x,float) for x in (ion_current_A,
        electron_density_m3,electron_temperature_eV,area_m2,secondary_yield,secondary_temperature_eV)])
    ii,ne,te,area,gamma,tsec=[x.copy() for x in inputs]
    if any(np.any(~np.isfinite(x)) for x in inputs) or np.any(ii<0) or np.any(ne<=0) or np.any(te<=0) or np.any(area<=0) or np.any(tsec<0):
        raise ValueError('Invalid floating-wall current, density, temperature or area')
    if np.any(gamma<0) or np.any(gamma>=1):
        raise ValueError('Classical floating closure needs 0<=gamma<1; SCL/inverse model required otherwise')
    saturation=QE*ne*area*np.sqrt(QE*te/(2*np.pi*ME))
    active=ii>0
    ratio=np.divide((1-gamma)*saturation,ii,out=np.ones_like(ii),where=active)
    if np.any(active&(ratio<=1)):
        raise ValueError('Ion-current estimate exceeds classical retarding-sheath capacity; inspect sampling or use a dynamic/sheath-resolved boundary')
    logratio=np.log(ratio)
    coefficient=ii*(logratio+2/(1-gamma))
    constant=-2*ii*gamma*tsec/(1-gamma)
    return FloatingWallCoefficients(ii,gamma,tsec,logratio,coefficient,constant,active)
