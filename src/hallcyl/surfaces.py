"""Dielectric charging, sheath/secondary emission and tabulated surface wear.

All arrays live on native theta-z material faces. Surface data are explicit
inputs. Synthetic fixtures are supported for verification but cannot pass the
require_calibrated gate for lifetime or real-material predictions.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq
from .constants import QE, ME, EPS0


@dataclass(frozen=True)
class DielectricSheathStep:
    charge_C: np.ndarray
    wall_potential_V: np.ndarray
    sheath_drop_V: np.ndarray
    incident_electron_count: np.ndarray
    emitted_electron_count: np.ndarray
    net_wall_current_A: np.ndarray
    capacitor_energy_change_J: np.ndarray
    wall_charge_work_J: np.ndarray
    backing_electrode_work_J: np.ndarray
    numerical_dissipation_J: np.ndarray
    electron_attracting: np.ndarray
    max_charge_residual_C: float


def dielectric_sheath_step(charge_C,capacitance_F,area_m2,electron_density_m3,
                           electron_temperature_eV,plasma_potential_V,ion_current_A,dt_s,
                           *,backing_potential_V=0.,secondary_yield=0.,time_centering='midpoint'):
    """Implicit capacitive dielectric wall with Maxwellian electron saturation.

    Positive ion_current_A enters the wall. Incident electron current is
    e*n*A*sqrt(e*Te/(2*pi*me))*exp(min((Vwall-phi)/Te,0)). Secondary yield is
    emitted/incident electron count and must be <1; space-charge-limited and
    inverse sheaths require a separate model. Incoming ion current is supplied
    by actual particle events or a justified sheath closure.

    Midpoint charge gives exact capacitor-work pairing. Backward Euler evaluates
    at new charge and reports its nonnegative numerical dissipation separately.
    Fields, particle impacts and these currents must share a common boundary
    ledger in a complete plasma coupling; this helper does not supply that field
    solve. Electron-attracting saturation is flagged, not called a classical
    ion sheath. Add ion sheath acceleration only if it was unresolved upstream.
    """
    arrays=np.broadcast_arrays(*[np.asarray(x,float) for x in (charge_C,capacitance_F,area_m2,
        electron_density_m3,electron_temperature_eV,plasma_potential_V,ion_current_A,backing_potential_V,secondary_yield)])
    q,c,area,ne,te,phi,ii,back,gamma=[x.copy() for x in arrays]
    if any(np.any(~np.isfinite(x)) for x in arrays) or np.any(c<=0) or np.any(area<=0) or np.any(ne<0) or np.any(te<=0) or np.any(ii<0):
        raise ValueError("Invalid dielectric/sheath inputs")
    if np.any(gamma<0) or np.any(gamma>=1):
        raise ValueError("Secondary yield must be 0<=gamma<1; SCL/inverse sheaths need an explicit model")
    if not np.isfinite(dt_s) or dt_s<=0 or time_centering not in ('midpoint','backward_euler'):
        raise ValueError("Invalid sheath timestep or time centering")
    alpha=.5 if time_centering=='midpoint' else 1.
    saturation=QE*ne*area*np.sqrt(QE*te/(2*np.pi*ME))
    delta=np.empty_like(q);electron=np.empty_like(q)
    for index in np.ndindex(q.shape):
        ion=ii[index];sat=saturation[index];g=gamma[index]
        scale=c[index]*te[index]
        lower=dt_s*(ion-(1-g)*sat)/scale;upper=dt_s*ion/scale
        initial_v=back[index]+q[index]/c[index]
        def ef(x): return sat*np.exp(min((initial_v+alpha*te[index]*x-phi[index])/te[index],0.))
        def residual(x): return x-dt_s*(ion-(1-g)*ef(x))/scale
        if upper==lower: x=upper
        else: x=brentq(residual,lower,upper,xtol=1e-13,rtol=4*np.finfo(float).eps)
        delta[index]=scale*x;electron[index]=ef(x)
    qnew=q+delta;veval=back+(q+alpha*delta)/c
    drop=phi-veval;net=ii-(1-gamma)*electron
    cap=.5*delta*(qnew+q)/c
    work=veval*delta;backwork=back*delta
    diss=(alpha-.5)*delta**2/c
    charge_residual=float(np.max(np.abs(delta-dt_s*net))) if q.size else 0.
    return DielectricSheathStep(qnew,back+qnew/c,drop,electron*dt_s/QE,
        gamma*electron*dt_s/QE,net,cap,work,backwork,diss,veval>phi,charge_residual)


def floating_sheath_drop_V(electron_temperature_eV,ion_mass_kg,secondary_yield=0.,density_ratio=1.):
    """Maxwellian-electron/Bohm-ion classical floating-wall approximation.

    density_ratio=ne/ni. Reject parameters that require an inverse or SCL sheath.
    This is a closure at an unresolved sheath edge, not a sheath-resolving PIC
    calculation. Secondary yield must be supplied from valid surface data.
    """
    te,gamma,ratio=np.broadcast_arrays(electron_temperature_eV,secondary_yield,density_ratio)
    if np.any(te<=0) or ion_mass_kg<=0 or np.any(gamma<0) or np.any(gamma>=1) or np.any(ratio<=0):
        raise ValueError("Invalid classical floating-sheath input")
    argument=(1-gamma)*ratio*np.sqrt(ion_mass_kg/(2*np.pi*ME))
    if np.any(argument<=1): raise ValueError("Parameters leave classical electron-repelling sheath regime")
    return te*np.log(argument)


def linear_secondary_yield(incident_energy_eV,crossover_energy_eV=51.1):
    """Published reduced BN reference closure delta=E/51.1 eV.

    Troyetsky, Boegel and Hara (2026), J. Electric Propulsion,
    doi:10.1007/s44205-026-00210-z, equation 28. This is a model parameter,
    not a surface-specific measured table. It deliberately does not clip delta;
    dielectric_sheath_step rejects delta>=1 without a separate SCL model.
    """
    energy=np.asarray(incident_energy_eV,float)
    if np.any(~np.isfinite(energy)) or np.any(energy<0) or crossover_energy_eV<=0:
        raise ValueError("Invalid secondary-emission energy")
    return energy/crossover_energy_eV


@dataclass(frozen=True)
class Smith2015HBNYield:
    """Primary-literature h-BN total-atom sputter reference, not calibrated life.

    Smith, Boyd & Kamhawi, IEPC-2015-252, equations 11-12 and tables 2-3.
    Fit a: gamma=.4, threshold36eV. Fit b: gamma1.3, threshold48eV.
    Angular A=-3.5,B=1.7 is the 100eV fit used across energy in that paper.
    Below threshold the yield is zero. The implemented comparison domain is
    0-400eV and 0-90deg; outside it fails. The paper identifies unresolved
    temperature dependence, so no warm-material calibration is implied.
    """
    fit: str = 'a'
    calibrated: bool = False
    process: str = 'sputtering'
    source_name: str = 'Smith, Boyd and Kamhawi, IEPC-2015-252, published MD-derived fit'
    source_url: str = 'https://ntrs.nasa.gov/api/citations/20160000938/downloads/20160000938.pdf?attachment=true'

    def __post_init__(self):
        if self.fit not in ('a','b'):raise ValueError("Choose published sputter fit a or b")
        if self.calibrated:raise ValueError("Published reference fit cannot be relabeled device-calibrated; supply characterized YieldTable")

    def evaluate(self,energy_eV,angle_rad,temperature_K=300.,*,require_calibrated=False):
        if require_calibrated:raise ValueError("Published reference fit is not calibrated for the user's wall or lifetime")
        e,angle,temp=np.broadcast_arrays(energy_eV,angle_rad,temperature_K)
        if (np.any(~np.isfinite(e)) or np.any(~np.isfinite(angle)) or np.any(~np.isfinite(temp))
                or np.any(e<0) or np.any(e>400) or np.any(angle<0) or np.any(angle>np.pi/2) or np.any(temp<=0)):
            raise ValueError("Outside published-fit comparison domain (0-400eV, 0-90deg), or invalid temperature")
        gamma,threshold=(.4,36.) if self.fit=='a' else (1.3,48.)
        ratio=threshold/np.maximum(e,threshold)
        normal=gamma*(1-ratio**(2/3))*(1-ratio)**2
        cosine=np.maximum(np.cos(angle),np.finfo(float).tiny)
        log_angular=-3.5*np.log(cosine)-1.7*(1/cosine-1)
        return normal*np.exp(log_angular)


@dataclass(frozen=True)
class YieldTable:
    energy_eV: tuple
    angle_deg: tuple
    yield_per_incident: tuple
    source_name: str
    source_url: str
    calibrated: bool = False
    process: str = 'sputtering'
    temperature_range_K: tuple = (1.,10000.)

    def __post_init__(self):
        e=np.asarray(self.energy_eV,float);a=np.asarray(self.angle_deg,float);y=np.asarray(self.yield_per_incident,float)
        if (e.ndim!=1 or a.ndim!=1 or len(e)<2 or len(a)<2 or y.shape!=(len(e),len(a))
            or np.any(~np.isfinite(np.r_[e,a,y.ravel()])) or e[0]<0 or np.any(np.diff(e)<=0)
            or a[0]<0 or a[-1]>90 or np.any(np.diff(a)<=0) or np.any(y<0)):
            raise ValueError("Invalid energy-angle yield table")
        if not self.source_name or not self.source_url: raise ValueError("Yield data require source and provenance")
        if self.process not in ('sputtering','secondary_electron'): raise ValueError("Unknown surface process")
        t=np.asarray(self.temperature_range_K,float)
        if t.shape!=(2,) or t[0]<=0 or t[1]<=t[0]: raise ValueError("Invalid yield temperature range")

    @classmethod
    def from_json(cls,path):
        data=json.loads(Path(path).read_text())
        return cls(**data)

    def evaluate(self,energy_eV,angle_rad,temperature_K=300.,*,require_calibrated=False):
        if require_calibrated and not self.calibrated:
            raise ValueError("Uncalibrated/synthetic yield data cannot support a real-material or lifetime prediction")
        energy,angle,temp=np.broadcast_arrays(energy_eV,np.degrees(angle_rad),temperature_K)
        if np.any(~np.isfinite(energy)) or np.any(~np.isfinite(angle)) or np.any(~np.isfinite(temp)):
            raise ValueError("Nonfinite yield query")
        e=np.asarray(self.energy_eV);a=np.asarray(self.angle_deg)
        if np.any(energy<e[0]) or np.any(energy>e[-1]) or np.any(angle<a[0]) or np.any(angle>a[-1]):
            raise ValueError("Impact outside supplied yield energy/angle range; extrapolation is forbidden")
        if np.any(temp<self.temperature_range_K[0]) or np.any(temp>self.temperature_range_K[1]):
            raise ValueError("Impact outside supplied yield temperature range")
        interpolate=RegularGridInterpolator((e,a),np.asarray(self.yield_per_incident),method='linear',bounds_error=True)
        return interpolate(np.stack([energy.ravel(),angle.ravel()],axis=-1)).reshape(energy.shape)


@dataclass(frozen=True)
class SurfaceAgingLaw:
    fluence_ions_m2: tuple
    sputter_multiplier: tuple
    secondary_multiplier: tuple
    source: str
    calibrated: bool = False

    def __post_init__(self):
        f,s,e=map(lambda x:np.asarray(x,float),(self.fluence_ions_m2,self.sputter_multiplier,self.secondary_multiplier))
        if len(f)<2 or s.shape!=f.shape or e.shape!=f.shape or np.any(np.diff(f)<=0) or min(np.min(f),np.min(s),np.min(e))<0 or not self.source:
            raise ValueError("Invalid fluence-dependent aging table")

    def factors(self,fluence,*,require_calibrated=False):
        f=np.asarray(fluence,float);knots=np.asarray(self.fluence_ions_m2)
        if require_calibrated and not self.calibrated: raise ValueError("Aging law is not calibrated")
        if np.any(~np.isfinite(f)) or np.any(f<knots[0]) or np.any(f>knots[-1]): raise ValueError("Fluence outside aging table")
        return np.interp(f,knots,self.sputter_multiplier),np.interp(f,knots,self.secondary_multiplier)


@dataclass
class SurfaceState:
    charge_C: np.ndarray
    recession_m: np.ndarray
    removed_mass_kg: np.ndarray
    redeposited_mass_kg: np.ndarray
    fluence_ions_m2: np.ndarray

    @classmethod
    def zeros(cls,ntheta,nz): return cls(*[np.zeros((ntheta,nz)) for _ in range(5)])


@dataclass
class SurfaceImpactStep:
    state: SurfaceState
    deposited_heat_J: np.ndarray
    incident_kinetic_energy_J: np.ndarray
    unresolved_sheath_work_J: np.ndarray
    sputtered_atoms: np.ndarray
    sputtered_mass_kg: np.ndarray
    surface_binding_energy_J: np.ndarray
    sputtered_kinetic_energy_J: np.ndarray
    emitted_electron_energy_J: np.ndarray
    energy_residual_J: float
    new_radius_m: np.ndarray
    max_geometry_change_fraction: float
    calibration_complete: bool
    material_impact_energy_eV: np.ndarray
    material_impact_angle_rad: np.ndarray


@dataclass(frozen=True)
class SurfaceModel:
    radius_m: float
    length_m: float
    ntheta: int
    nz: int
    wall_kind: str
    density_kg_m3: float
    target_atom_mass_kg: float
    thickness_m: float
    relative_permittivity: float = 4.
    binding_energy_eV: float = 0.
    sputtered_energy_eV: float = 0.
    sputter_yield: YieldTable | None = None
    aging: SurfaceAgingLaw | None = None
    calibrated_geometry_material: bool = False

    def __post_init__(self):
        values=[self.radius_m,self.length_m,self.density_kg_m3,self.target_atom_mass_kg,self.thickness_m,self.relative_permittivity]
        if not np.all(np.isfinite(values)) or min(values)<=0 or self.ntheta<3 or self.nz<1 or self.wall_kind not in ('inner','outer'):
            raise ValueError("Invalid cylindrical surface geometry/material")
        if self.wall_kind=='inner' and self.thickness_m>=self.radius_m: raise ValueError("Inner wall thickness reaches the axis")
        if self.binding_energy_eV<0 or self.sputtered_energy_eV<0: raise ValueError("Surface loss energies must be nonnegative")
        if self.sputter_yield is not None and self.sputter_yield.process!='sputtering': raise ValueError("Wrong yield table process")

    @property
    def shape(self): return (self.ntheta,self.nz)
    @property
    def angular_axial_measure_m(self): return 2*np.pi/self.ntheta*self.length_m/self.nz
    @property
    def area_m2(self): return np.full(self.shape,self.radius_m*self.angular_axial_measure_m)
    @property
    def capacitance_F(self):
        # Exact coaxial capacitance per angular/axial patch, neglecting fringing.
        if self.wall_kind=='outer': ratio=(self.radius_m+self.thickness_m)/self.radius_m
        else: ratio=self.radius_m/(self.radius_m-self.thickness_m)
        return np.full(self.shape,EPS0*self.relative_permittivity*self.angular_axial_measure_m/np.log(ratio))

    def radius_from_recession(self,recession):
        rec=np.asarray(recession,float)
        if rec.shape!=self.shape: raise ValueError("Incorrect surface map shape")
        return self.radius_m+rec if self.wall_kind=='outer' else self.radius_m-rec

    def apply_impacts(self,state,cell_theta,cell_z,physical_ion_count,energy_eV,angle_rad,
                      *,wall_temperature_K=300.,unresolved_sheath_work_J=None,
                      electron_heat_in_J=None,emitted_electron_energy_J=None,
                      redeposited_mass_kg=None,radial_cell_width_m=None,
                      max_geometry_change_fraction=.2,require_calibrated=False):
        """Update a surface from actual weighted ion events and explicit energy.

        energy_eV is each ion's kinetic energy represented at the numerical
        boundary. Optional unresolved sheath work is distributed per ion in
        each surface cell, added to normal kinetic energy, and included in the
        material energy/angle used for sputtering. It must be debited from the
        plasma/field ledger exactly once. If sheath acceleration was resolved
        already, leave this extra work zero. Secondary-electron
        energy leaving the material is an explicit input. Binding energy is
        retained in a separate material-removal ledger, not counted as heat.

        Radius updates conserve removed/redeposited material exactly using
        annular volumes. They are a remeshing contract: callers must rebuild
        geometry/field metrics before using changed walls in the plasma solve.
        A per-step motion exceeding the stated cell fraction fails; the model
        also rejects loss of the complete remaining wall thickness.
        """
        if any(np.shape(getattr(state,n))!=self.shape for n in ('charge_C','recession_m','removed_mass_kg','redeposited_mass_kg','fluence_ions_m2')):
            raise ValueError("Surface state shape mismatch")
        it,iz,count,energy,angle=np.broadcast_arrays(cell_theta,cell_z,physical_ion_count,energy_eV,angle_rad)
        if np.any(it!=np.floor(it)) or np.any(iz!=np.floor(iz)) or np.any(it<0) or np.any(it>=self.ntheta) or np.any(iz<0) or np.any(iz>=self.nz):
            raise ValueError("Invalid wall impact cell index")
        if np.any(~np.isfinite(count)) or np.any(count<0) or np.any(~np.isfinite(energy)) or np.any(energy<0) or np.any(~np.isfinite(angle)) or np.any(angle<0) or np.any(angle>np.pi/2):
            raise ValueError("Invalid weighted ion event")
        it=it.astype(int);iz=iz.astype(int)
        incident=np.zeros(self.shape);impacts=np.zeros(self.shape);atoms=np.zeros(self.shape)
        np.add.at(incident,(it,iz),count*energy*QE)
        np.add.at(impacts,(it,iz),count)
        def cell_energy(value,name):
            if value is None:return np.zeros(self.shape)
            array=np.asarray(value,float)
            if array.shape!=self.shape or np.any(~np.isfinite(array)) or np.any(array<0):raise ValueError(f"Invalid {name}")
            return array
        sheath=cell_energy(unresolved_sheath_work_J,'unresolved sheath work')
        electron_heat=cell_energy(electron_heat_in_J,'electron heat')
        emitted=cell_energy(emitted_electron_energy_J,'emitted electron energy')
        redeposited=cell_energy(redeposited_mass_kg,'redeposited mass')
        if np.any((sheath>0)&(impacts==0)):raise ValueError("Unresolved ion sheath work requires incident ions in that surface cell")
        per_ion_extra=np.divide(sheath,impacts*QE,out=np.zeros(self.shape),where=impacts>0)[it,iz]
        material_energy=energy+per_ion_extra
        normal_fraction=np.divide(energy*np.cos(angle)**2+per_ion_extra,material_energy,
            out=np.ones_like(material_energy),where=material_energy>0)
        material_angle=np.arccos(np.sqrt(np.clip(normal_fraction,0,1)))
        temp=np.broadcast_to(wall_temperature_K,self.shape)[it,iz]
        yield_value=np.zeros_like(energy,float) if self.sputter_yield is None else self.sputter_yield.evaluate(material_energy,material_angle,temp,require_calibrated=require_calibrated)
        if require_calibrated and (self.sputter_yield is None or not self.calibrated_geometry_material):
            raise ValueError("Real-material/lifetime mode needs calibrated surface yield, density and geometry")
        if self.aging is not None:
            factor,_=self.aging.factors(state.fluence_ions_m2[it,iz],require_calibrated=require_calibrated)
            yield_value=yield_value*factor
        np.add.at(atoms,(it,iz),count*yield_value)
        binding=atoms*self.binding_energy_eV*QE
        sputtered_kinetic=atoms*self.sputtered_energy_eV*QE
        heat=incident+sheath+electron_heat-binding-sputtered_kinetic-emitted
        if np.any(heat < -1e-12*np.maximum(incident+sheath+electron_heat,1e-300)):
            raise ValueError("Surface loss/emission energy exceeds incident energy; revise data/model")
        removed=atoms*self.target_atom_mass_kg
        oldradius=self.radius_from_recession(state.recession_m)
        net_volume=(removed-redeposited)/self.density_kg_m3
        sign=1. if self.wall_kind=='outer' else -1.
        radius_squared=oldradius**2+sign*2*net_volume/self.angular_axial_measure_m
        if np.any(radius_squared<=0):raise ValueError("Surface update reaches axis/nonphysical radius")
        # Rationalized radius increment retains wear far below an ULP of the
        # nominal radius; subtracting two ~centimeter radii would lose it.
        radius_increment=sign*2*net_volume/self.angular_axial_measure_m/(np.sqrt(radius_squared)+oldradius)
        recession=state.recession_m+sign*radius_increment
        newradius=self.radius_from_recession(recession)
        if np.any(recession>=self.thickness_m):raise ValueError("Wear consumes wall thickness; stop and rebuild the physical geometry")
        if np.any(recession<0):raise ValueError("Redeposition exceeds material removed; explicit coating growth geometry is required")
        fraction=0. if radial_cell_width_m is None else float(np.max(np.abs(radius_increment))/radial_cell_width_m)
        if radial_cell_width_m is not None and (radial_cell_width_m<=0 or fraction>max_geometry_change_fraction):
            raise ValueError("Surface motion exceeds geometry update fraction; reduce erosion step and remesh")
        current_area=oldradius*self.angular_axial_measure_m
        new=SurfaceState(state.charge_C.copy(),recession,state.removed_mass_kg+removed,
                         state.redeposited_mass_kg+redeposited,state.fluence_ions_m2+impacts/current_area)
        residual=float(np.sum(heat+binding+sputtered_kinetic+emitted-incident-sheath-electron_heat))
        calibrated=bool(self.calibrated_geometry_material and self.sputter_yield is not None and self.sputter_yield.calibrated and (self.aging is None or self.aging.calibrated))
        return SurfaceImpactStep(new,heat,incident,sheath,atoms,removed,binding,sputtered_kinetic,emitted,residual,newradius,fraction,calibrated,material_energy,material_angle)


def impact_histogram(physical_count,energy_eV,angle_rad,energy_edges_eV,angle_edges_rad):
    count,energy,angle=np.broadcast_arrays(physical_count,energy_eV,angle_rad)
    if np.any(count<0):raise ValueError("Negative physical impact weight")
    histogram,ee,aa=np.histogram2d(energy.ravel(),angle.ravel(),bins=[energy_edges_eV,angle_edges_rad],weights=count.ravel())
    if not np.isclose(np.sum(histogram),np.sum(count),rtol=1e-13,atol=0):
        raise ValueError("Impact histogram range loses events")
    return histogram,ee,aa
