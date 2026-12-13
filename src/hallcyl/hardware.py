"""Reduced feed, finite-bandwidth discharge supply, and cathode components.

These are explicit dynamical engineering models with SI terminal/mass/energy
ledgers. Example coefficients are not measurements of a particular thruster.
The discharge output capacitor is distinct from the winding circuit in power.py.
"""
from dataclasses import dataclass, asdict
from functools import lru_cache
import numpy as np
from scipy.optimize import brentq
from scipy.linalg import expm
from .constants import QE, ME

KB=1.380649e-23
SIGMA_SB=5.670374419e-8
XENON_MASS_KG=131.293*1.66053906660e-27


@lru_cache(maxsize=32)
def _feed_transition(outflow_rate_per_s,valve_rate_per_s,dt_s):
    # Exact linear evolution of [inventory, valve flow, command, input integral].
    # The augmented exponential avoids subtracting two O(dt) terms to obtain
    # O(dt^2) mass during startup at a plasma-sized timestep.
    a,b=outflow_rate_per_s,valve_rate_per_s
    matrix=np.array([[-a,1.,0.,0.],[0.,-b,b,0.],[0.,0.,0.,0.],[0.,1.,0.,0.]])
    return expm(dt_s*matrix)


@dataclass(frozen=True)
class PlenumState:
    mass_kg: float
    valve_flow_kg_s: float = 0.


@dataclass(frozen=True)
class PlenumStep:
    state: PlenumState
    mass_to_inject_kg: float
    input_mass_kg: float
    pressure_Pa: float
    mass_residual_kg: float
    isothermal_reservoir_heat_in_J: float
    model: str


@dataclass(frozen=True)
class PlenumModel:
    volume_m3: float
    gas_temperature_K: float
    outlet_area_m2: float
    discharge_coefficient: float = 1.
    valve_time_constant_s: float = .01
    outlet_model: str = "effusive"
    molecule_mass_kg: float = XENON_MASS_KG
    heat_capacity_ratio: float = 5/3
    downstream_pressure_Pa: float = 0.
    calibrated: bool = False

    def __post_init__(self):
        values=[self.volume_m3,self.gas_temperature_K,self.outlet_area_m2,self.discharge_coefficient,
                self.valve_time_constant_s,self.molecule_mass_kg,self.heat_capacity_ratio]
        if not np.all(np.isfinite(values)) or min(values)<=0 or self.heat_capacity_ratio<=1:
            raise ValueError("Positive physical feed parameters and gamma>1 are required")
        if self.outlet_model not in ('effusive','choked') or self.downstream_pressure_Pa<0:
            raise ValueError("Invalid outlet model or downstream pressure")
        if self.outlet_model=='effusive' and self.downstream_pressure_Pa!=0:
            raise ValueError("The one-way effusive model assumes a vacuum downstream; backflow needs another model")

    @property
    def specific_gas_constant(self): return KB/self.molecule_mass_kg
    @property
    def outflow_rate_per_s(self):
        rt=self.specific_gas_constant*self.gas_temperature_K
        if self.outlet_model=='effusive': velocity=np.sqrt(rt/(2*np.pi))
        else:
            g=self.heat_capacity_ratio
            velocity=np.sqrt(g*rt)*(2/(g+1))**((g+1)/(2*(g-1)))
        return self.discharge_coefficient*self.outlet_area_m2/self.volume_m3*velocity

    def pressure(self,state): return state.mass_kg*self.specific_gas_constant*self.gas_temperature_K/self.volume_m3

    def step(self,state,dt_s,commanded_mass_flow_kg_s):
        """Exact update for isothermal inventory and a first-order inlet valve.

        m'=flow-a*m and tau*flow'=command-flow. Choked flow requires the
        downstream/upstream critical-pressure condition throughout the step.
        The effusive law assumes molecular flow; users must establish Knudsen
        validity for their actual aperture/plenum, which is not inferred here.
        """
        values=[state.mass_kg,state.valve_flow_kg_s,dt_s,commanded_mass_flow_kg_s]
        if not np.all(np.isfinite(values)) or min(values[0],values[1],values[3])<0 or dt_s<=0:
            raise ValueError("Invalid inventory, valve flow, timestep or feed command")
        a=self.outflow_rate_per_s;b=1/self.valve_time_constant_s;t=dt_s
        command=commanded_mass_flow_kg_s
        mass,flow,_,input_mass=_feed_transition(a,b,t)@np.array([state.mass_kg,state.valve_flow_kg_s,command,0.])
        if mass<0 and mass>-64*np.finfo(float).eps*max(state.mass_kg,input_mass,1e-300): mass=0.
        if mass<0: raise RuntimeError("Feed integration produced negative inventory")
        new=PlenumState(float(mass),float(flow))
        if self.outlet_model=='choked':
            critical=(2/(self.heat_capacity_ratio+1))**(self.heat_capacity_ratio/(self.heat_capacity_ratio-1))
            samples=[self.pressure(state),self.pressure(new)]
            candidates=[]
            if abs(a-b)*t<1e-7:
                if state.valve_flow_kg_s!=command:
                    candidates.append((state.valve_flow_kg_s-a*state.mass_kg)/(a*(state.valve_flow_kg_s-command)))
            else:
                bb=(state.valve_flow_kg_s-command)/(a-b)
                aa=state.mass_kg-command/a-bb
                if aa!=0 and -b*bb/(a*aa)>0:
                    candidates.append(np.log(-b*bb/(a*aa))/(b-a))
            for tt in candidates:
                if not 0<tt<t:continue
                f=np.exp(-a*tt)*tt if abs(a-b)*tt<1e-7 else (np.exp(-b*tt)-np.exp(-a*tt))/(a-b)
                mm=state.mass_kg*np.exp(-a*tt)+command*(-np.expm1(-a*tt))/a+(state.valve_flow_kg_s-command)*f
                samples.append(mm*self.specific_gas_constant*self.gas_temperature_K/self.volume_m3)
            if self.downstream_pressure_Pa>critical*min(samples):
                raise ValueError("Pressure ratio leaves choked-flow regime; use a subsonic/backflow model")
        out=state.mass_kg+input_mass-mass
        if out<-64*np.finfo(float).eps*max(state.mass_kg,input_mass,1e-300):
            raise RuntimeError("Negative one-way outlet mass")
        out=max(0.,out)
        residual=mass-state.mass_kg-input_mass+out
        # All gas streams are at the specified T. Q = Delta U-Hin+Hout.
        reservoir=-self.specific_gas_constant*self.gas_temperature_K*(mass-state.mass_kg)
        return PlenumStep(new,float(out),float(input_mass),float(self.pressure(new)),float(residual),float(reservoir),self.outlet_model)


def angular_mass_distribution(total_mass_kg,ntheta,amplitude=0.,mode=1,phase_rad=0.):
    """Mass per full-annulus angular bin; normalization conserves injected mass."""
    if total_mass_kg<0 or not np.isfinite(total_mass_kg) or ntheta<3 or not isinstance(ntheta,int):
        raise ValueError("Invalid injected mass or angular count")
    if not 0<=amplitude<1 or not isinstance(mode,int) or mode<1 or 2*mode>=ntheta:
        raise ValueError("Require a nonnegative resolved angular modulation")
    theta=(np.arange(ntheta)+.5)*2*np.pi/ntheta
    # Exact bin integral of the continuous density 1+A cos(m theta+phase) that sample_neutral_injection draws
    # from: the bin average of the cosine carries sin(m pi/N)/(m pi/N) (point values overstated the modulation).
    x=mode*np.pi/ntheta
    weights=1+amplitude*np.sin(x)/x*np.cos(mode*theta+phase_rad)
    masses=total_mass_kg*weights/np.sum(weights)
    masses[-1]+=total_mass_kg-float(np.sum(masses))
    return masses


class SupplyLimitError(RuntimeError): pass


@dataclass(frozen=True)
class SupplyState:
    voltage_V: float
    controller_current_A: float = 0.


@dataclass(frozen=True)
class SupplyStep:
    state: SupplyState
    terminal_voltage_V: float
    source_current_A: float
    load_current_A: float
    dump_current_A: float
    input_energy_J: float
    load_energy_J: float
    capacitor_energy_change_J: float
    bleeder_energy_J: float
    dump_energy_J: float
    energy_residual_J: float
    current_limited: bool
    power_limited: bool
    voltage_clamped: bool


@dataclass(frozen=True)
class DischargeSupply:
    voltage_setpoint_V: float = 300.
    max_voltage_V: float = 350.
    max_current_A: float = 10.
    max_input_power_W: float = 3000.
    output_capacitance_F: float = 1e-5
    controller_time_constant_s: float = 1e-4
    controller_conductance_A_V: float = .2
    bleeder_conductance_S: float = 0.
    allow_regeneration: bool = False
    max_regeneration_power_W: float = 0.
    calibrated: bool = False

    def __post_init__(self):
        values=[self.voltage_setpoint_V,self.max_voltage_V,self.max_current_A,self.max_input_power_W,
                self.output_capacitance_F,self.controller_time_constant_s,self.controller_conductance_A_V,
                self.bleeder_conductance_S,self.max_regeneration_power_W]
        if not np.all(np.isfinite(values)) or min(values)<0 or min(values[1:3]+values[4:7])<=0:
            raise ValueError("Invalid supply parameters")
        if self.voltage_setpoint_V>self.max_voltage_V: raise ValueError("Setpoint exceeds voltage compliance")

    def step(self,state,dt_s,load_current_A):
        """Implicit-midpoint capacitor balance with exact controller relaxation.

        Load current is held constant over this step; coupled plasma/circuit
        iteration or timestep refinement is the caller's responsibility. The
        source can be nonregenerative; returned energy then charges the output
        capacitor and an ideal overvoltage dump removes any excess. Current and
        power limits apply to *source* current, not an arbitrary imposed load.
        """
        if not np.all(np.isfinite([state.voltage_V,state.controller_current_A,dt_s,load_current_A])) or dt_s<=0:
            raise ValueError("Invalid supply state/timestep/load")
        if not 0<=state.voltage_V<=self.max_voltage_V: raise ValueError("Initial voltage outside compliance")
        c=self.output_capacitance_F;old=state.voltage_V;dt=dt_s
        decay=np.exp(-dt/self.controller_time_constant_s)
        averaged=-np.expm1(-dt/self.controller_time_constant_s)/(dt/self.controller_time_constant_s)
        def source(v):
            command=self.controller_conductance_A_V*(self.voltage_setpoint_V-v)
            lower=-self.max_current_A if self.allow_regeneration else 0.
            command=float(np.clip(command,lower,self.max_current_A))
            filtered=averaged*state.controller_current_A+(1-averaged)*command
            bounded=float(np.clip(filtered,lower,self.max_current_A))
            current_limit=(bounded!=filtered or abs(command)>=self.max_current_A*(1-1e-12))
            if self.max_input_power_W==0:
                bounded=min(bounded,0.)
            if v>0:
                bounded=float(np.clip(bounded,-self.max_regeneration_power_W/v if self.allow_regeneration else 0.,self.max_input_power_W/v))
            power_limit=abs(bounded-float(np.clip(filtered,lower,self.max_current_A)))>1e-14*max(self.max_current_A,1.)
            final_control=command+(state.controller_current_A-command)*decay
            return bounded,final_control,current_limit,power_limit
        def residual(new):
            mid=.5*(old+new);src,_,_,_=source(mid)
            return c*(new-old)/dt-src+load_current_A+self.bleeder_conductance_S*mid
        low=residual(0.);high=residual(self.max_voltage_V)
        if low>1e-12*max(self.max_current_A,abs(load_current_A),1.):
            raise SupplyLimitError("Demanded load would empty the output capacitor below zero voltage; reduce timestep or couple load response")
        clamped=high<0
        # 0 < residual(0) <= tolerance: zero voltage is the root to within the accepted tolerance.
        new=self.max_voltage_V if clamped else 0. if low>=0 else brentq(residual,0.,self.max_voltage_V,xtol=1e-300,rtol=4*np.finfo(float).eps)
        mid=.5*(old+new);src,control,current_limit,power_limit=source(mid)
        dump=max(0.,src-load_current_A-self.bleeder_conductance_S*mid-c*(new-old)/dt) if clamped else 0.
        supplied=dt*mid*src;load=dt*mid*load_current_A
        stored=.5*c*(new-old)*(new+old)
        bleed=dt*self.bleeder_conductance_S*mid**2;dump_energy=dt*mid*dump
        balance=stored+load+bleed+dump_energy-supplied
        return SupplyStep(SupplyState(float(new),float(control)),float(mid),float(src),float(load_current_A),float(dump),
                          float(supplied),float(load),float(stored),float(bleed),float(dump_energy),float(balance),
                          bool(current_limit),bool(power_limit),bool(clamped))


@dataclass(frozen=True)
class CathodeState:
    temperature_K: float


@dataclass(frozen=True)
class CathodeStep:
    state: CathodeState
    emitted_current_A: float
    unmet_current_A: float
    emission_capacity_A: float
    heater_energy_J: float
    keeper_energy_J: float
    plasma_heat_in_J: float
    emitted_energy_J: float
    cooling_energy_J: float
    stored_energy_change_J: float
    energy_residual_J: float


@dataclass(frozen=True)
class CathodeModel:
    emitting_area_m2: float
    work_function_eV: float
    effective_richardson_A_m2_K2: float
    heat_capacity_J_K: float
    conductance_W_K: float
    ambient_temperature_K: float = 300.
    emissivity: float = .3
    radiating_area_m2: float = 1e-4
    max_heater_power_W: float = 100.
    keeper_voltage_V: float = 15.
    max_keeper_current_A: float = 2.
    max_emission_current_A: float = 20.
    calibrated: bool = False

    def __post_init__(self):
        values=list(vars(self).values())[:-1]
        if not np.all(np.isfinite(values)) or min(values)<0 or min(self.emitting_area_m2,self.work_function_eV,self.effective_richardson_A_m2_K2,self.heat_capacity_J_K,self.ambient_temperature_K)<=0 or self.emissivity>1:
            raise ValueError("Invalid reduced cathode parameters")

    def emission_capacity(self,temperature_K):
        if not np.isfinite(temperature_K) or temperature_K<=0: raise ValueError("Invalid cathode temperature")
        current=self.emitting_area_m2*self.effective_richardson_A_m2_K2*temperature_K**2*np.exp(-self.work_function_eV*QE/(KB*temperature_K))
        return float(min(current,self.max_emission_current_A))

    def step(self,state,dt_s,required_electron_current_A,*,heater_power_W=0.,keeper_current_A=0.,plasma_heat_in_J=0.):
        """Reduced thermionic capacity plus heater/keeper thermal response.

        Richardson emission is a boundary capacity, not a resolved hollow-cathode
        plasma model. Actual emission is min(request, capacity). Keeper power is
        assumed thermalized in this component; characterize that fraction for a
        real cathode. Work function and effective Richardson coefficient must be
        provided and characterized before device predictions.
        """
        values=[state.temperature_K,dt_s,required_electron_current_A,heater_power_W,keeper_current_A,plasma_heat_in_J]
        if not np.all(np.isfinite(values)) or min(values[:2])<=0 or min(values[2:5])<0:
            raise ValueError("Invalid cathode inputs")
        heater=min(heater_power_W,self.max_heater_power_W)
        keeper=min(keeper_current_A,self.max_keeper_current_A)*self.keeper_voltage_V
        old=state.temperature_K;dt=dt_s
        def quantities(new):
            mid=.5*(old+new)
            capacity=self.emission_capacity(mid)
            emitted=min(required_electron_current_A,capacity)
            emission_power=emitted*(self.work_function_eV+2*KB*mid/QE)
            cooling=self.conductance_W_K*(mid-self.ambient_temperature_K)+self.emissivity*SIGMA_SB*self.radiating_area_m2*(mid-self.ambient_temperature_K)*(mid+self.ambient_temperature_K)*(mid*mid+self.ambient_temperature_K**2)
            return emitted,capacity,emission_power,cooling
        def residual(new):
            _,_,emission,cooling=quantities(new)
            return self.heat_capacity_J_K*(new-old)-dt*(heater+keeper-emission-cooling)-plasma_heat_in_J
        lower=max(1e-6,old*.1);upper=max(old*2,self.ambient_temperature_K*2)
        while residual(lower)>0 and lower>1e-5: lower*=.1
        while residual(upper)<0 and upper<1e7: upper*=2
        if residual(lower)>0 or residual(upper)<0: raise RuntimeError("Cathode thermal step has no positive bracket")
        new=brentq(residual,lower,upper,xtol=1e-10,rtol=4*np.finfo(float).eps)
        emitted,capacity,emission,cooling=quantities(new)
        stored=self.heat_capacity_J_K*(new-old)
        balance=stored+dt*(emission+cooling)-dt*(heater+keeper)-plasma_heat_in_J
        return CathodeStep(CathodeState(float(new)),float(emitted),float(required_electron_current_A-emitted),float(capacity),
                           dt*heater,dt*keeper,float(plasma_heat_in_J),dt*emission,dt*cooling,float(stored),float(balance))


def run_component_demo(output='outputs/thermal_hardware_wear_v5'):
    """Execute bounded component evidence for priorities 7-9.

    The imposed ion-impact maps and hardware commands are illustrative test
    inputs. The five studies use their own time intervals; they are not claimed
    to be a single physical discharge, measured wall or lifetime prediction.
    """
    from pathlib import Path
    import csv,json,platform,time,hashlib
    from .thermal_mesh import CylindricalWallMesh,ThermalMaterial,WallThermalModel
    from .surfaces import (SurfaceModel,SurfaceState,Smith2015HBNYield,
        dielectric_sheath_step,floating_sheath_drop_V)
    destination=Path(output);destination.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    def save_csv(name,rows):
        with (destination/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    ntheta,nz=12,8;length=.03;radius=.05
    theta=(np.arange(ntheta)+.5)*2*np.pi/ntheta
    axial=(np.arange(nz)+.5)/nz
    pattern=(1+.45*np.cos(theta[:,None]))*(.3+np.sin(np.pi*axial[None,:])**2)
    pattern/=np.sum(pattern)
    energy_eV=np.broadcast_to(100+30*np.cos(theta[:,None])*np.sin(np.pi*axial[None,:]),(ntheta,nz))
    angle=np.full((ntheta,nz),np.deg2rad(20))
    tmesh=CylindricalWallMesh((radius,radius+.0006,radius+.0012,radius+.002),ntheta,nz,length)
    thermal=WallThermalModel(tmesh,ThermalMaterial(2000.,800.,3.,name='illustrative ceramic-like thermal fixture'),350.,
        ambient_K=300.,contact_h_W_m2_K=100.,emissivity=.6)
    surface=SurfaceModel(radius,length,ntheta,nz,'outer',2000.,12.409e-3/6.02214076e23,.002,
        binding_energy_eV=4.5,sputtered_energy_eV=3.,sputter_yield=Smith2015HBNYield('a'))
    wear=SurfaceState.zeros(ntheta,nz);it,iz=np.meshgrid(np.arange(ntheta),np.arange(nz),indexing='ij')
    wall_rows=[];dt=.02;total_incident=total_binding=total_sputtered=total_heat=total_stored=total_cooling=0.
    for step in range(100):
        current=1. if step<50 else 1.5
        ions=current/QE*dt*pattern
        impact=surface.apply_impacts(wear,it,iz,ions,energy_eV,angle,wall_temperature_K=thermal.surface_temperature_K,
            radial_cell_width_m=.002,max_geometry_change_fraction=.2)
        heat=thermal.step(dt,impact.deposited_heat_J)
        wear=impact.state
        total_incident+=np.sum(impact.incident_kinetic_energy_J);total_binding+=np.sum(impact.surface_binding_energy_J)
        total_sputtered+=np.sum(impact.sputtered_kinetic_energy_J);total_heat+=heat.incident_energy_J
        total_stored+=heat.stored_energy_change_J;total_cooling+=heat.contact_energy_out_J+heat.radiation_energy_out_J
        wall_rows.append({'time_s':(step+1)*dt,'ion_current_A':current,'mean_surface_temperature_K':float(np.mean(heat.surface_temperature_K)),
            'max_surface_temperature_K':float(np.max(heat.surface_temperature_K)),'min_surface_temperature_K':float(np.min(heat.surface_temperature_K)),
            'maximum_recession_m':float(np.max(wear.recession_m)),'removed_mass_kg':float(np.sum(wear.removed_mass_kg)),
            'cumulative_incident_kinetic_J':float(total_incident),'cumulative_binding_J':float(total_binding),
            'cumulative_sputtered_kinetic_J':float(total_sputtered),'cumulative_wall_heat_J':float(total_heat),
            'cumulative_thermal_stored_J':float(total_stored),'cumulative_environment_heat_J':float(total_cooling),
            'combined_component_energy_residual_J':float(total_incident-total_binding-total_sputtered-total_stored-total_cooling),
            'thermal_cell_residual_J':heat.max_cell_residual_J})
    save_csv('spatial_wall_wear.csv',wall_rows)
    np.savez(destination/'spatial_wall_wear_fields.npz',temperature_K=thermal.temperature_K,recession_m=wear.recession_m,
        removed_mass_kg=wear.removed_mass_kg,incident_energy_eV=energy_eV,angular_axial_current_pattern=pattern)
    supply=DischargeSupply(voltage_setpoint_V=300,max_voltage_V=330,max_current_A=5,max_input_power_W=1200,
        output_capacitance_F=2e-5,controller_time_constant_s=5e-5,controller_conductance_A_V=.5)
    supply_state=SupplyState(296,2);supply_rows=[];supply_energy=load_energy=dump_energy=cap_energy=bleed_energy=0.
    for step in range(1000):
        load=2. if step<300 else 4.
        value=supply.step(supply_state,1e-6,load);supply_state=value.state
        supply_energy+=value.input_energy_J;load_energy+=value.load_energy_J;dump_energy+=value.dump_energy_J
        cap_energy+=value.capacitor_energy_change_J;bleed_energy+=value.bleeder_energy_J
        if step%5==0 or step==999:
            supply_rows.append({'time_s':(step+1)*1e-6,'voltage_V':value.state.voltage_V,'source_current_A':value.source_current_A,
                'load_current_A':load,'input_power_W':value.input_energy_J/1e-6,
                'cumulative_source_J':supply_energy,'cumulative_load_J':load_energy,'capacitor_change_J':cap_energy,
                'energy_residual_J':supply_energy-load_energy-dump_energy-cap_energy-bleed_energy})
    save_csv('discharge_supply.csv',supply_rows)
    feed=PlenumModel(1e-5,300,1e-5,valve_time_constant_s=.003)
    feed_state=PlenumState(5e-6/feed.outflow_rate_per_s,5e-6);initial_mass=feed_state.mass_kg
    input_mass=output_mass=0.;feed_rows=[]
    for step in range(200):
        command=5e-6 if step<50 else 8e-6
        value=feed.step(feed_state,1e-4,command);feed_state=value.state
        input_mass+=value.input_mass_kg;output_mass+=value.mass_to_inject_kg
        feed_rows.append({'time_s':(step+1)*1e-4,'command_kg_s':command,'valve_kg_s':value.state.valve_flow_kg_s,
            'outlet_kg_s':value.mass_to_inject_kg/1e-4,'pressure_Pa':value.pressure_Pa,'inventory_kg':value.state.mass_kg,
            'cumulative_input_kg':input_mass,'cumulative_output_kg':output_mass,
            'mass_residual_kg':value.state.mass_kg-initial_mass-input_mass+output_mass})
    save_csv('plenum_valve.csv',feed_rows)
    cathode=CathodeModel(1e-5,2.,1.2e6,.2,.01,max_heater_power_W=30.)
    cathode_state=CathodeState(1600.);cathode_rows=[];cathode_energy_residual=0.
    for step in range(100):
        value=cathode.step(cathode_state,.01,2.,heater_power_W=25.,keeper_current_A=.5)
        cathode_state=value.state;cathode_energy_residual+=value.energy_residual_J
        cathode_rows.append({'time_s':(step+1)*.01,'temperature_K':value.state.temperature_K,
            'emission_capacity_A':value.emission_capacity_A,'emitted_current_A':value.emitted_current_A,
            'unmet_current_A':value.unmet_current_A,'cumulative_energy_residual_J':cathode_energy_residual})
    save_csv('cathode_response.csv',cathode_rows)
    charge=np.array([0.]);cap=np.array([1e-10]);area=np.array([1e-5]);ne=1e17;te=10.;phi=100.;gamma=.2
    ion=QE*ne*area*np.sqrt(QE*te/XENON_MASS_KG);sheath_rows=[]
    for step in range(500):
        value=dielectric_sheath_step(charge,cap,area,ne,te,phi,ion,1e-7,secondary_yield=gamma,time_centering='backward_euler')
        charge=value.charge_C
        sheath_rows.append({'time_s':(step+1)*1e-7,'charge_C':float(charge[0]),'wall_potential_V':float(value.wall_potential_V[0]),
            'sheath_drop_V':float(value.sheath_drop_V[0]),'wall_current_A':float(value.net_wall_current_A[0]),
            'capacitor_change_J':float(value.capacitor_energy_change_J[0]),'numerical_dissipation_J':float(value.numerical_dissipation_J[0]),
            'charge_residual_C':value.max_charge_residual_C})
    save_csv('dielectric_charging.csv',sheath_rows)
    summaries={'wall':wall_rows[-1],'supply':supply_rows[-1],'feed':feed_rows[-1],'cathode':cathode_rows[-1],
        'dielectric':sheath_rows[-1], 'floating_equilibrium_drop_V':float(floating_sheath_drop_V(te,XENON_MASS_KG,gamma))}
    metadata={'version':'0.5.0','scope':'Separate component examples; not a physical coupled Hall discharge or lifetime prediction',
        'calibration':'Published Smith2015 sputter fit a; all geometry/thermal/feed/supply/cathode inputs illustrative and not device-calibrated',
        'geometry_feedback':'Wear radius is computed conservatively; the demo does not remesh the plasma or thermal solid. Tiny wear keeps fixed-solid geometry approximation explicit.',
        'input_parameters':{'thermal_mesh':asdict(tmesh),'thermal_material':asdict(thermal.material),
            'thermal_initial_temperature_K':350.,'thermal_ambient_K':300.,'thermal_contact_h_W_m2_K':100.,'thermal_emissivity':.6,
            'surface':asdict(surface),'supply':asdict(supply),'feed':asdict(feed),'cathode':asdict(cathode),
            'dielectric':{'initial_charge_C':0.,'capacitance_F':1e-10,'area_m2':1e-5,'ne_m3':ne,'Te_eV':te,
                          'plasma_potential_V':phi,'secondary_yield':gamma}},
        'sub_ulp_heat':'Pending energy is retained; uniform-temperature conduction is exactly zero in the numerical heat product',
        'studies':{'wall':'2s, 0.02s steps, 12theta by8z and3radial solid layers, ion-current step1to1.5A, energy70to130eV,20deg incidence',
                   'supply':'1ms,1us steps, loadstep2to4A at0.3ms,300V command,5A/1200W limits',
                   'feed':'20ms,0.1ms steps, command5to8mg/s at5ms,3ms inlet valve timeconstant,effusiveoutlet',
                   'cathode':'1s,0.01s steps,25W heater,7.5W keeper,2A emissionrequest,initial1600K',
                   'dielectric':'50us,0.1us steps,backwardEuler with numericaldissipation reported'},
        'source_hashes':{name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in ['thermal_mesh.py','hardware.py','surfaces.py']},
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform()},
        'summaries':summaries,'wall_clock_seconds':time.perf_counter()-started}
    (destination/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return metadata


def plot_component_demo(output='outputs/thermal_hardware_wear_v5'):
    """Plot saved component evidence; requires the optional Matplotlib extra."""
    from pathlib import Path
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=Path(output)
    wall=np.genfromtxt(folder/'spatial_wall_wear.csv',delimiter=',',names=True)
    power=np.genfromtxt(folder/'discharge_supply.csv',delimiter=',',names=True)
    feed=np.genfromtxt(folder/'plenum_valve.csv',delimiter=',',names=True)
    dielectric=np.genfromtxt(folder/'dielectric_charging.csv',delimiter=',',names=True)
    fields=np.load(folder/'spatial_wall_wear_fields.npz')
    fig,axes=plt.subplots(3,2,figsize=(12,10.5),layout='constrained')
    first=axes[0,0].imshow(fields['temperature_K'][0].T,origin='lower',extent=(0,360,0,30),aspect='auto',cmap='inferno')
    axes[0,0].set(xlabel='Angle (degrees)',ylabel='Axial position (mm)',title='Spatial wall temperature after 2 s')
    fig.colorbar(first,ax=axes[0,0],label='Temperature (K)')
    second=axes[0,1].imshow(fields['recession_m'].T*1e9,origin='lower',extent=(0,360,0,30),aspect='auto',cmap='viridis')
    axes[0,1].set(xlabel='Angle (degrees)',ylabel='Axial position (mm)',title='Wear from published reference fit')
    fig.colorbar(second,ax=axes[0,1],label='Recession (nm)')
    ax=axes[1,0];ax.plot(power['time_s']*1e3,power['voltage_V'],color='tab:blue',label='Terminal voltage')
    ax.set(xlabel='Time (ms)',ylabel='Voltage (V)',title='Finite-bandwidth supply load step')
    other=ax.twinx();other.plot(power['time_s']*1e3,power['load_current_A'],'--',color='tab:red',label='Load current')
    other.set_ylabel('Load current (A)');ax.legend(loc='lower left');other.legend(loc='upper right')
    ax=axes[1,1]
    for key,label,style in [('command_kg_s','Command','--'),('valve_kg_s','Valve','-'),('outlet_kg_s','Actual outlet','-')]:
        ax.plot(feed['time_s']*1e3,feed[key]*1e6,style,label=label)
    ax.set(xlabel='Time (ms)',ylabel='Xenon mass flow (mg/s)',title='Plenum and inlet-valve response');ax.legend()
    ax=axes[2,0];ax.plot(dielectric['time_s']*1e6,dielectric['wall_potential_V'],label='Charged surface')
    ax.axhline(49.4927755,color='0.3',linestyle='--',label='Classical equilibrium')
    ax.set(xlabel='Time (microseconds)',ylabel='Wall voltage (V)',title='Implicit dielectric charging');ax.legend()
    ax=axes[2,1]
    for key,label,style in [('cumulative_incident_kinetic_J','Incident ion energy','-'),('cumulative_thermal_stored_J','Stored thermal energy','-'),('cumulative_environment_heat_J','Environment transfer','-')]:
        ax.plot(wall['time_s'],wall[key],style,label=label)
    accounted=wall['cumulative_thermal_stored_J']+wall['cumulative_environment_heat_J']+wall['cumulative_binding_J']+wall['cumulative_sputtered_kinetic_J']
    ax.plot(wall['time_s'],accounted,'--',color='black',label='All accounted energy')
    ax.set(xlabel='Time (s)',ylabel='Energy (J)',title='Spatial thermal and wear energy ledger');ax.legend(fontsize=9)
    for ax in axes.ravel():ax.grid(alpha=.2)
    fig.suptitle('Executed thermal, hardware and surface component examples',fontsize=15)
    fig.supxlabel('Illustrative loads and hardware. Published sputter fit; no physical-discharge or lifetime validation.',fontsize=10)
    destination=folder/'thermal_hardware_wear_overview.png'
    fig.savefig(destination,dpi=180);plt.close(fig)
    return destination
