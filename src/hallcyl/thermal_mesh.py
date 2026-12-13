"""Spatial finite-volume heat flow in an annular solid wall.

Coordinates and all metric factors are native cylindrical. Theta is periodic;
axial end faces are insulated. The plasma face receives *energy per timestep*,
not an independently prescribed temperature. The opposite radial face exchanges
heat with a reservoir through contact conductance and nonlinear radiation.
Material parameters supplied by examples are illustrative unless characterized.
"""
from dataclasses import dataclass
from functools import cached_property
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

SIGMA_SB = 5.670374419e-8


@dataclass(frozen=True)
class ThermalMaterial:
    density_kg_m3: float
    heat_capacity_J_kg_K: float
    conductivity_W_m_K: float
    name: str = "illustrative homogeneous material"
    calibrated: bool = False
    temperature_K: tuple | None = None
    heat_capacity_table_J_kg_K: tuple | None = None
    conductivity_table_W_m_K: tuple | None = None
    source: str = "User supplied; no device characterization implied"

    def __post_init__(self):
        values = [self.density_kg_m3, self.heat_capacity_J_kg_K, self.conductivity_W_m_K]
        if not np.all(np.isfinite(values)) or min(values) <= 0:
            raise ValueError("Thermal density, heat capacity and conductivity must be positive")
        tables = [self.temperature_K, self.heat_capacity_table_J_kg_K, self.conductivity_table_W_m_K]
        if any(x is not None for x in tables):
            if any(x is None for x in tables):
                raise ValueError("Supply temperature, heat-capacity and conductivity tables together")
            t, cp, k = map(lambda x: np.asarray(x, float), tables)
            if (t.ndim != 1 or len(t)<2 or cp.shape!=t.shape or k.shape!=t.shape
                    or np.any(~np.isfinite(np.concatenate([t,cp,k])))
                    or np.any(np.diff(t)<=0) or np.min(t)<=0 or np.min(cp)<=0 or np.min(k)<=0):
                raise ValueError("Invalid positive monotone-temperature thermal-property table")

    def _temperature(self, temperature):
        t=np.asarray(temperature,float)
        if np.any(~np.isfinite(t)) or np.any(t<=0):
            raise ValueError("Absolute temperature must be finite and positive")
        if self.temperature_K is not None:
            knots=np.asarray(self.temperature_K)
            if np.any(t<knots[0]) or np.any(t>knots[-1]):
                raise ValueError("Temperature outside characterized thermal-property range")
        return t

    def cp(self, temperature):
        t=self._temperature(temperature)
        return np.full_like(t,self.heat_capacity_J_kg_K) if self.temperature_K is None else np.interp(t,self.temperature_K,self.heat_capacity_table_J_kg_K)

    def k(self, temperature):
        t=self._temperature(temperature)
        return np.full_like(t,self.conductivity_W_m_K) if self.temperature_K is None else np.interp(t,self.temperature_K,self.conductivity_table_W_m_K)

    def enthalpy_J_kg(self, temperature):
        """Exact primitive of constant or linearly interpolated cp(T)."""
        t=self._temperature(temperature)
        if self.temperature_K is None:
            return self.heat_capacity_J_kg_K*t
        knots=np.asarray(self.temperature_K,float); cp=np.asarray(self.heat_capacity_table_J_kg_K,float)
        integrated=np.r_[0,np.cumsum(.5*(cp[:-1]+cp[1:])*np.diff(knots))]
        index=np.clip(np.searchsorted(knots,t,side='right')-1,0,len(knots)-2)
        delta=t-knots[index]
        slope=(cp[index+1]-cp[index])/(knots[index+1]-knots[index])
        return integrated[index]+cp[index]*delta+.5*slope*delta**2

    def enthalpy_change_J_kg(self, old, new):
        old,new=np.broadcast_arrays(self._temperature(old),self._temperature(new))
        if self.temperature_K is None:
            return self.heat_capacity_J_kg_K*(new-old)
        # The primitive difference is exact to floating-point accuracy for tables.
        return self.enthalpy_J_kg(new)-self.enthalpy_J_kg(old)


@dataclass(frozen=True)
class CylindricalWallMesh:
    radial_edges_m: tuple
    ntheta: int
    nz: int
    length_m: float
    plasma_side: str = "inner"

    def __post_init__(self):
        edges=np.asarray(self.radial_edges_m,float)
        if (edges.ndim!=1 or len(edges)<2 or np.any(~np.isfinite(edges))
                or np.min(edges)<=0 or np.any(np.diff(edges)<=0)):
            raise ValueError("Wall radial edges must be finite, positive and increasing")
        if self.ntheta<3 or self.nz<1 or not isinstance(self.ntheta,int) or not isinstance(self.nz,int):
            raise ValueError("Require integer ntheta>=3 and nz>=1")
        if not np.isfinite(self.length_m) or self.length_m<=0 or self.plasma_side not in ('inner','outer'):
            raise ValueError("Invalid wall length or plasma_side")

    @property
    def shape(self): return (len(self.radial_edges_m)-1,self.ntheta,self.nz)
    @property
    def surface_shape(self): return (self.ntheta,self.nz)
    @property
    def dtheta(self): return 2*np.pi/self.ntheta
    @property
    def dz(self): return self.length_m/self.nz
    @property
    def plasma_index(self): return 0 if self.plasma_side=='inner' else self.shape[0]-1
    @property
    def back_index(self): return self.shape[0]-1 if self.plasma_side=='inner' else 0
    @property
    def plasma_radius_m(self): return float(self.radial_edges_m[0 if self.plasma_side=='inner' else -1])
    @property
    def back_radius_m(self): return float(self.radial_edges_m[-1 if self.plasma_side=='inner' else 0])
    @property
    def plasma_area_m2(self): return np.full(self.surface_shape,self.plasma_radius_m*self.dtheta*self.dz)
    @property
    def back_area_m2(self): return np.full(self.surface_shape,self.back_radius_m*self.dtheta*self.dz)
    @cached_property
    def volumes_m3(self):
        r=np.asarray(self.radial_edges_m)
        return np.broadcast_to((.5*np.diff(r*r)*self.dtheta*self.dz)[:,None,None],self.shape).copy()

    def laplacian_W_K(self, conductivity):
        """Symmetric positive-semidefinite -div(k grad) integrated per cell."""
        k=np.broadcast_to(np.asarray(conductivity,float),self.shape)
        if np.any(k<=0) or np.any(~np.isfinite(k)): raise ValueError("Invalid conductivity")
        ids=np.arange(np.prod(self.shape)).reshape(self.shape)
        r=np.asarray(self.radial_edges_m,float); rc=.5*(r[:-1]+r[1:])
        rr=[];cc=[];vv=[]
        def connect(a,b,g):
            a=np.asarray(a).ravel();b=np.asarray(b).ravel();g=np.broadcast_to(g,np.shape(a) if np.ndim(g)==0 else np.shape(g)).ravel()
            rr.extend([a,b,a,b]);cc.extend([a,b,b,a]);vv.extend([g,g,-g,-g])
        if self.shape[0]>1:
            dleft=r[1:-1]-rc[:-1];dright=rc[1:]-r[1:-1]
            g=r[1:-1,None,None]*self.dtheta*self.dz/(dleft[:,None,None]/k[:-1]+dright[:,None,None]/k[1:])
            connect(ids[:-1],ids[1:],g)
        kt=2*k*np.roll(k,-1,axis=1)/(k+np.roll(k,-1,axis=1))
        connect(ids,np.roll(ids,-1,axis=1),kt*(np.log(r[1:]/r[:-1])*self.dz/self.dtheta)[:,None,None])
        if self.nz>1:
            kz=2*k[:,:,:-1]*k[:,:,1:]/(k[:,:,:-1]+k[:,:,1:])
            connect(ids[:,:,:-1],ids[:,:,1:],kz*(.5*np.diff(r*r)*self.dtheta/self.dz)[:,None,None])
        n=int(np.prod(self.shape))
        return sparse.coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(n,n)).tocsr()


@dataclass
class ThermalStep:
    temperature_K: np.ndarray
    surface_temperature_K: np.ndarray
    incident_energy_J: float
    stored_energy_change_J: float
    contact_energy_out_J: float
    radiation_energy_out_J: float
    energy_residual_J: float
    max_cell_residual_J: float
    nonlinear_iterations: int


class WallThermalModel:
    def __init__(self, mesh, material, initial_temperature_K=300., ambient_K=300.,
                 contact_h_W_m2_K=0., emissivity=0.):
        if not isinstance(mesh,CylindricalWallMesh) or not isinstance(material,ThermalMaterial):
            raise TypeError("Require CylindricalWallMesh and ThermalMaterial")
        self.mesh,self.material=mesh,material
        self.temperature_K=np.broadcast_to(np.asarray(initial_temperature_K,float),mesh.shape).copy()
        material._temperature(self.temperature_K)
        self.ambient_K=float(ambient_K);self.contact_h_W_m2_K=float(contact_h_W_m2_K);self.emissivity=float(emissivity)
        if not np.all(np.isfinite([ambient_K,contact_h_W_m2_K,emissivity])) or ambient_K<=0 or contact_h_W_m2_K<0 or not 0<=emissivity<=1:
            raise ValueError("Invalid thermal reservoir/contact/radiation inputs")
        self.mass_kg=material.density_kg_m3*mesh.volumes_m3
        self.pending_energy_J=np.zeros(mesh.shape)

    @property
    def surface_temperature_K(self): return self.temperature_K[self.mesh.plasma_index].copy()

    def step(self, dt_s, incident_energy_J, *, volumetric_energy_J=None, rtol=1e-10, max_iterations=50):
        """Backward-Euler heat solve; negative source denotes explicitly modeled cooling.

        Sub-ULP heat is retained in pending_energy_J and included in the energy
        ledger, so picosecond plasma steps do not silently lose deposited heat.
        Radiation/contact are evaluated at the accepted new temperature.
        """
        if not np.isfinite(dt_s) or dt_s<=0: raise ValueError("dt_s must be positive")
        surface=np.asarray(incident_energy_J,float)
        if surface.shape!=self.mesh.surface_shape or np.any(~np.isfinite(surface)):
            raise ValueError("Incident wall energy requires one finite J value per theta-z cell")
        source=np.zeros(self.mesh.shape);source[self.mesh.plasma_index]=surface
        if volumetric_energy_J is not None:
            volume=np.asarray(volumetric_energy_J,float)
            if volume.shape!=source.shape or np.any(~np.isfinite(volume)): raise ValueError("Invalid volumetric heat")
            source+=volume
        old=self.temperature_K.copy();pending_old=self.pending_energy_J.copy()
        rhs=source+pending_old
        t=old.copy();flatmass=self.mass_kg.ravel()
        back=np.arange(t.size).reshape(t.shape)[self.mesh.back_index].ravel()
        area=self.mesh.back_area_m2.ravel()
        g=self.contact_h_W_m2_K*area
        radiation=self.emissivity*SIGMA_SB*area
        energy_scale=max(float(np.sum(np.abs(rhs))),float(dt_s*np.sum(g)*max(np.max(old),self.ambient_K)),1e-24)
        tolerance=rtol*energy_scale
        for iteration in range(1,max_iterations+1):
            lap=self.mesh.laplacian_W_K(self.material.k(t))
            # Subtract a constant reference before the sparse product. This
            # makes uniform-temperature conduction exactly zero and prevents
            # cancellation of O(300 K) terms from swamping sub-ULP input heat.
            rate=lap@(t.ravel()-t.ravel()[0])
            tb=t.ravel()[back]
            contact=g*(tb-self.ambient_K)
            rad=radiation*(tb-self.ambient_K)*(tb+self.ambient_K)*(tb*tb+self.ambient_K**2)
            rate[back]+=contact+rad
            delta_h=self.material.enthalpy_change_J_kg(old,t)
            residual=self.mass_kg*delta_h+dt_s*rate.reshape(t.shape)-rhs
            diagonal=flatmass*self.material.cp(t).ravel()
            diagonal[back]+=dt_s*(g+4*radiation*tb**3)
            # For very small heat increments, temperature cannot move by an ULP.
            ulp=self.mass_kg*self.material.cp(t)*np.spacing(t)
            if np.max(np.abs(residual))<=max(tolerance,float(8*np.max(ulp))): break
            jac=sparse.diags(diagonal)+dt_s*lap
            correction=spsolve(jac,-residual.ravel()).reshape(t.shape)
            fraction=1.
            for _ in range(30):
                trial=t+fraction*correction
                try: self.material._temperature(trial)
                except ValueError: fraction*=.5;continue
                break
            else: raise RuntimeError("Thermal Newton step leaves the material validity range")
            t=trial
        else: raise RuntimeError("Spatial thermal solve did not converge")
        # The final residual is retained as a subcell energy remainder. It may
        # only be roundoff-sized; unresolved nonlinear error is not hidden here.
        allowed=max(tolerance,float(8*np.max(ulp)))
        if np.max(np.abs(residual))>allowed: raise RuntimeError("Unresolved thermal residual")
        pending_new=-residual
        self.temperature_K=t
        self.pending_energy_J=pending_new
        stored=float(np.sum(self.mass_kg*self.material.enthalpy_change_J_kg(old,t)+pending_new-pending_old))
        contact_energy=float(dt_s*np.sum(contact));rad_energy=float(dt_s*np.sum(rad));input_energy=float(np.sum(source))
        balance=stored+contact_energy+rad_energy-input_energy
        return ThermalStep(t.copy(),self.surface_temperature_K,input_energy,stored,contact_energy,rad_energy,
                           balance,float(np.max(np.abs(residual))),iteration)
