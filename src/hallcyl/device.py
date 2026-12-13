"""Native 3D xenon hybrid development driver with explicit approximation ledger.

Kinetic Xe/Xe+, inertialess quasineutral electron current/energy, physical open
particle ends, floating unresolved wall sheaths, material magnetostatics,
spatial wall heat, feed/supply/cathode dynamics and impact-based wear are linked.
This branch does not inherit the full-Maxwell reference's induction or exact
particle/field energy identity. Both the coupling defect and omitted induction
are reported; no operating-thruster, steady-state or lifetime claim is made.
"""
from dataclasses import dataclass,asdict,fields
from pathlib import Path
import csv,json,platform,time,hashlib
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from .mesh import CylindricalMesh
from .constants import QE,ME
from .particles import XENON_MASS_KG,BOLTZMANN_J_K,sample_neutral_injection
from .xenon import XenonParticles,XenonRates,ionize,charge_exchange,push_open,cell_indices,_rotate_basis,IONIZATION_ENERGY_EV
from .open_transport import HybridElectronCurrent,advance_electron_energy
from .windings import CircularWinding,series_inductance_approx,MU0
from .power import CircuitState,PowerDrive,midpoint_power_step
from .material_magnetics import (_cell_vectors_from_normal_faces,NativeMagnetostaticSolver,SaturatingMaterial,
    FreeCurrentField,winding_source_fields,magnetic_face_positions,NativeCurrentPath,
    rectangular_winding_pack)
from .thermal_mesh import CylindricalWallMesh,ThermalMaterial,WallThermalModel
from .hardware import (PlenumModel,PlenumState,DischargeSupply,SupplyState,
    CathodeModel,CathodeState)
from .surfaces import SurfaceModel,SurfaceState,Smith2015HBNYield
from .boundary_energy import pooled_sheath_flux,floating_wall_coefficients,bohm_ion_current
from .electron_boundaries import ElectronEnergyBoundaries,ElectronTerminalBoundary
from .current_graph import ConservativeCurrentGraph
from .cnn_solver import CurrentSolveController,CurrentSolveOptions
from .plume import plume_diagnostics


@dataclass
class DeviceConfig:
    nr:int=3
    ntheta:int=8
    nz:int=8
    r_inner_m:float=.03
    r_outer_m:float=.05
    length_m:float=.03
    dt_s:float=2e-9
    steps:int=200
    seed:int=197
    ion_particles_per_cell:int=64
    neutral_particles_per_cell:int=128
    injected_particles_per_step:int=8
    initial_ion_density_m3:float=1e17
    initial_neutral_density_m3:float=5e18
    initial_electron_temperature_eV:float=8.
    initial_ion_temperature_eV:float=.2
    initial_ion_axial_speed_m_s:float=1000.
    neutral_temperature_K:float=600.
    angular_modulation:float=.15
    mass_flow_kg_s:float=5e-6
    feed_final_multiplier:float=1.6
    discharge_voltage_V:float=100.
    discharge_current_limit_A:float=30.
    discharge_power_limit_W:float=3000.
    output_capacitance_F:float=1e-5
    electron_density_conditioning_floor_m3:float=1e14
    anomalous_collision_fraction:float=.02
    minimum_collision_frequency_s_1:float=1e5
    secondary_yield:float=.2
    secondary_temperature_eV:float=2.
    # Floating-wall sheath drop: 'time_averaged' uses an exponentially averaged,
    # Bohm-normalized wall ion flux (initialized at the Bohm value); 'per_step'
    # is the v0.7 per-step macro-ion shot current (dt and weight dependent).
    # The drop uses the average from before the current step's hits (folding a hit
    # in first biased the drop low by ln(1+K) Te, K = W*e/(tau*I_Bohm) ~ 1/ppc,
    # reported as wall_sheath_macro_kick_max). tau = 1 us (v8 first used 100 ns).
    wall_sheath_current:str='bohm'                 # classical: ion flux = Bohm flux; 'time_averaged' | 'per_step'
    # Particle field gather/current deposit basis: 'cylindrical' (cell r,theta,z components constant;
    # exact for axisymmetric fields) or 'cartesian_v7' (v0.7: Cartesian cell vector rotated to the particle).
    particle_field_basis:str='cylindrical'
    wall_sheath_averaging_time_s:float=1e-6
    coil_initial_current_A:float=2.
    coil_turns:int=200
    coil_radius_m:float=.04
    coil_axial_position_m:float=.014
    coil_geometry:str='pack'
    coil_radial_layers:int=20
    coil_axial_turns_per_layer:int=10
    coil_pack_radial_width_m:float=.02
    coil_pack_axial_height_m:float=.01
    coil_wire_radius_m:float=.0004
    coil_max_voltage_V:float=24.
    coil_max_current_A:float=5.
    coil_max_power_W:float=100.
    magnetic_refresh_every:int=20
    magnetic_nr:int=16
    magnetic_nz:int=20
    magnetic_response_cache_mb:int=1024
    magnetic_theta_symmetric_response:bool=True
    snapshot_every:int=0
    core_enabled:bool=True
    plasma_self_magnetic_field:bool=True
    plasma_current_source:str='closed_graph'
    return_radius_m:float=.08
    current_path_regularization_m:float=.002
    current_path_quadrature_m:float=.00125
    core_relative_permeability:float=30.
    wall_initial_temperature_K:float=350.
    wall_thickness_m:float=.003
    thermal_update_every:int=20
    cex_every:int=5
    cex_range_policy:str='endpoint'
    wear_enabled:bool=True
    require_calibrated:bool=False
    electron_current_reconstruction:str='legacy'
    electron_anode_inflow_temperature_eV:float=2.
    electron_cathode_inflow_temperature_eV:float=2.
    electron_anode_conduction:str='fixed_temperature'
    electron_cathode_conduction:str='fixed_temperature'
    electron_anode_conduction_temperature_eV:float|None=None
    electron_cathode_conduction_temperature_eV:float|None=None
    electron_solver:str='direct'
    electron_initial_guess:str='previous'
    electron_solver_rtol:float=1e-10
    electron_solver_atol:float=1e-14
    electron_solver_maxiter:int=50
    electron_solver_restart:int=40
    electron_preconditioner:str='jacobi'
    cnn_model_directory:str|None=None
    cnn_maximum_proposal_residual_ratio:float=1.

    @property
    def mesh(self):return CylindricalMesh(self.nr,self.ntheta,self.nz,self.r_inner_m,self.r_outer_m,self.length_m)

    def validate(self):
        # Types first, from the annotations: JSON strings such as "false" used to enable booleans, and
        # True passed as a number.
        for f in fields(self):
            value=getattr(self,f.name);kind=f.type if isinstance(f.type,str) else getattr(f.type,'__name__',str(f.type))
            optional=kind.replace(' ','').endswith('|None')
            base=kind.replace(' ','').replace('|None','')
            if value is None and optional:continue
            ok={'bool':isinstance(value,bool),
                'int':isinstance(value,(int,np.integer)) and not isinstance(value,bool),
                'float':isinstance(value,(int,float,np.integer,np.floating)) and not isinstance(value,bool),
                'str':isinstance(value,str)}.get(base,True)
            if not ok:raise ValueError(f'{f.name} must be of type {base}')
            if base=='float' and not np.isfinite(value):raise ValueError(f'{f.name} must be finite')
        for name in ('discharge_voltage_V','discharge_current_limit_A','discharge_power_limit_W','output_capacitance_F',
                     'coil_max_voltage_V','coil_max_current_A','coil_max_power_W','wall_initial_temperature_K',
                     'electron_density_conditioning_floor_m3','minimum_collision_frequency_s_1','return_radius_m',
                     'current_path_regularization_m','current_path_quadrature_m','coil_radius_m','coil_wire_radius_m',
                     'coil_pack_radial_width_m','coil_pack_axial_height_m','r_inner_m','r_outer_m','length_m'):
            if getattr(self,name)<=0:raise ValueError(f'{name} must be positive')
        for name in ('feed_final_multiplier','anomalous_collision_fraction','initial_ion_temperature_eV',
                     'initial_ion_axial_speed_m_s','secondary_temperature_eV','coil_initial_current_A'):
            if getattr(self,name)<0:raise ValueError(f'{name} must be nonnegative')
        if not self.r_inner_m<self.r_outer_m<self.return_radius_m<.085:
            raise ValueError('Require r_inner_m < r_outer_m < return_radius_m < 0.085 m (fixed magnetic domain 5-85 mm)')
        if self.r_inner_m<=.005:raise ValueError('r_inner_m must exceed the 5 mm magnetic-domain inner radius')
        if self.coil_geometry=='pack' and .2235*(self.coil_pack_radial_width_m+self.coil_pack_axial_height_m)>.5*self.coil_radius_m:
            raise ValueError('Winding pack too large for the lumped inductance estimate (GMD must be < coil_radius_m/2)')
        if self.coil_initial_current_A>self.coil_max_current_A:raise ValueError('coil_initial_current_A exceeds coil_max_current_A')
        if self.cex_range_policy not in ('endpoint','error'):raise ValueError("cex_range_policy must be 'endpoint' or 'error'")
        if self.magnetic_nr<4 or self.magnetic_nz<4:raise ValueError('magnetic_nr and magnetic_nz must be >= 4')
        if self.electron_solver=='cnn' and self.cnn_model_directory is None:
            raise ValueError("electron_solver='cnn' needs cnn_model_directory (without it the run would silently be GMRES)")
        if self.wall_sheath_averaging_time_s<self.dt_s:
            raise ValueError('wall_sheath_averaging_time_s must be at least dt_s (shorter averages reset every step)')
        self.mesh
        for name in ('steps','ion_particles_per_cell','neutral_particles_per_cell','injected_particles_per_step',
                     'magnetic_refresh_every','thermal_update_every','cex_every'):
            if isinstance(getattr(self,name),bool) or not isinstance(getattr(self,name),int) or getattr(self,name)<1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('dt_s','initial_ion_density_m3','initial_neutral_density_m3','initial_electron_temperature_eV',
                     'neutral_temperature_K','mass_flow_kg_s','wall_thickness_m'):
            if not np.isfinite(getattr(self,name)) or getattr(self,name)<=0:raise ValueError(f'Invalid {name}')
        if isinstance(self.snapshot_every,bool) or not isinstance(self.snapshot_every,int) or self.snapshot_every<0:
            raise ValueError('snapshot_every must be a nonnegative integer (0 disables snapshots)')
        if not np.isfinite(self.secondary_temperature_eV) or self.secondary_temperature_eV<0:
            raise ValueError('Invalid secondary_temperature_eV')
        # electron_preconditioner is the preconditioner for the iterative modes; with the direct solver it is
        # unused (one config serves direct/gmres/cnn comparisons). The CLI rejects an explicit flag with direct.
        if self.cnn_model_directory is not None and self.electron_solver!='cnn':
            raise ValueError("cnn_model_directory applies only with electron_solver='cnn'")
        if not 0<=self.angular_modulation<1 or not 0<=self.secondary_yield<.95:
            raise ValueError('Invalid injection modulation or classical-sheath yield')
        if self.particle_field_basis not in ('cylindrical','cartesian_v7'):
            raise ValueError("particle_field_basis must be 'cylindrical' or 'cartesian_v7'")
        if self.wall_sheath_current not in ('time_averaged','bohm','per_step'):
            raise ValueError("wall_sheath_current must be 'time_averaged', 'bohm' or 'per_step'")
        if not np.isfinite(self.wall_sheath_averaging_time_s) or self.wall_sheath_averaging_time_s<=0:
            raise ValueError('Invalid wall_sheath_averaging_time_s')
        if self.require_calibrated:
            raise ValueError('Generic device geometry, core, thermal, supply and surface inputs are uncalibrated; load characterized device data before prediction mode')
        if self.core_enabled and not 1<self.core_relative_permeability<=1000:raise ValueError('Invalid synthetic core permeability')
        if self.initial_electron_temperature_eV>100:raise ValueError('Initial temperature exceeds packaged rate range')
        if self.coil_geometry not in ('pack','mean_path'):raise ValueError('Unsupported winding geometry')
        if self.plasma_current_source not in ('closed_graph','volume_only'):raise ValueError('Unsupported plasma-current source')
        if self.coil_geometry=='pack' and self.coil_turns!=self.coil_radial_layers*self.coil_axial_turns_per_layer:
            raise ValueError('coil_turns must equal radial layers times axial turns per layer')
        if self.electron_current_reconstruction not in ('legacy','boundary_constrained','compatible_corner'):
            raise ValueError('Unsupported electron current reconstruction')
        self.electron_energy_boundaries
        self.current_solve_options.validate()
        return self

    @property
    def electron_energy_boundaries(self):
        return ElectronEnergyBoundaries(
            anode=ElectronTerminalBoundary(self.electron_anode_inflow_temperature_eV,
                self.electron_anode_conduction,self.electron_anode_conduction_temperature_eV),
            cathode=ElectronTerminalBoundary(self.electron_cathode_inflow_temperature_eV,
                self.electron_cathode_conduction,self.electron_cathode_conduction_temperature_eV))

    @property
    def current_solve_options(self):
        return CurrentSolveOptions(mode=self.electron_solver,initial_guess=self.electron_initial_guess,
            rtol=self.electron_solver_rtol,atol=self.electron_solver_atol,
            maxiter=self.electron_solver_maxiter,restart=self.electron_solver_restart,
            preconditioner=self.electron_preconditioner,model_directory=self.cnn_model_directory,
            maximum_proposal_residual_ratio=self.cnn_maximum_proposal_residual_ratio)


def load_device_config(path,overrides=None):
    """Load, apply overrides (e.g. CLI flags), then validate the final configuration once."""
    try:raw=json.loads(Path(path).read_text())
    except json.JSONDecodeError as error:raise ValueError(f'{path} is not valid JSON: {error}') from None
    if not isinstance(raw,dict):raise ValueError(f'{path} must hold a JSON object')
    raw={**raw,**(overrides or {})};unknown=set(raw)-{f.name for f in fields(DeviceConfig)}
    if unknown:raise ValueError(f'Unknown device inputs: {sorted(unknown)}')
    return DeviceConfig(**raw).validate()


class _OffsetMesh:
    def __init__(self,mesh,offset):self.original=mesh;self.offset=offset
    def __getattr__(self,name):return getattr(self.original,name)
    @property
    def centers_rtheta_z(self):
        p=self.original.centers_rtheta_z.copy();p[...,2]+=self.offset;return p
    @property
    def centers(self):return self.centers_rtheta_z
    @property
    def z_edges_m(self):return self.original.z_edges_m+self.offset
    @property
    def z_centers_m(self):return self.original.z_centers_m+self.offset


def initial_xenon(cfg,rng):
    m=cfg.mesh;batches=[]
    for charge,count,density in [(0,cfg.neutral_particles_per_cell,cfg.initial_neutral_density_m3),
                                 (1,cfg.ion_particles_per_cell,cfg.initial_ion_density_m3)]:
        indices=np.repeat(np.array(list(np.ndindex(m.shape))),count,axis=0)
        i,j,k=indices.T;u=rng.random((len(indices),3))
        r=np.sqrt(m.r_edges_m[i]**2+u[:,0]*(m.r_edges_m[i+1]**2-m.r_edges_m[i]**2))
        th=(j+u[:,1])*m.dtheta_rad;z=(k+u[:,2])*m.dz_m
        pos=np.column_stack((r,th,z))
        density_cells=density*(1+cfg.angular_modulation*np.cos(m.centers[...,1]))
        weight=(density_cells*m.volumes_m3/count)[i,j,k]
        thermal=(QE*cfg.initial_ion_temperature_eV if charge else BOLTZMANN_J_K*cfg.neutral_temperature_K)
        v=rng.normal(0,np.sqrt(thermal/XENON_MASS_KG),pos.shape)
        v[:,2]+=cfg.initial_ion_axial_speed_m_s if charge else np.sqrt(2*BOLTZMANN_J_K*cfg.neutral_temperature_K/XENON_MASS_KG)
        batches.append(XenonParticles(pos,v,weight,np.full(len(pos),charge)))
    return XenonParticles.concatenate(*batches)


class DeviceMagnetics:
    """Material magnetostatic refresh on a separate exterior cylindrical domain."""
    def __init__(self,cfg):
        self.cfg=cfg;self.offset=.02
        self.mesh=CylindricalMesh(cfg.magnetic_nr,cfg.ntheta,cfg.magnetic_nz,.005,.085,cfg.length_m+.05)
        self.solver=NativeMagnetostaticSolver(self.mesh)
        self.current=FreeCurrentField(_OffsetMesh(cfg.mesh,self.offset))
        self.current_graph=ConservativeCurrentGraph(HybridElectronCurrent(cfg.mesh).faces,
            z_offset_m=self.offset,return_radius_m=cfg.return_radius_m,
            regularization_radius_m=cfg.current_path_regularization_m,
            quadrature_max_step_m=cfg.current_path_quadrature_m,
            maximum_cache_bytes=int(cfg.magnetic_response_cache_mb)*1024**2,
            theta_symmetric_response=cfg.magnetic_theta_symmetric_response)
        mean_coil=CircularWinding(cfg.coil_radius_m,cfg.coil_axial_position_m,
                                 cfg.coil_turns,wire_radius_m=cfg.coil_wire_radius_m)
        if cfg.coil_geometry=='pack':
            self.coils=rectangular_winding_pack(
                cfg.coil_radius_m-cfg.coil_pack_radial_width_m/2,
                cfg.coil_radius_m+cfg.coil_pack_radial_width_m/2,
                cfg.coil_axial_position_m-cfg.coil_pack_axial_height_m/2,
                cfg.coil_axial_position_m+cfg.coil_pack_axial_height_m/2,
                cfg.coil_radial_layers,cfg.coil_axial_turns_per_layer,cfg.coil_wire_radius_m)
        else:self.coils=(mean_coil,)
        self.unit=winding_source_fields(self.mesh,self.coils,np.ones(len(self.coils)))
        # The field resolves a finite pack; this independent slow-drive circuit uses an approximate vacuum
        # inductance mu0 N^2 a [ln(8a/g)-2]. For a pack the N^2 turn-pair mutuals see the cross-section, so g is its
        # geometric mean distance 0.2235(w+h), not the wire radius (that overstated L ~2.5x for the default pack).
        if cfg.coil_geometry=='pack':
            g=.2235*(cfg.coil_pack_radial_width_m+cfg.coil_pack_axial_height_m);a=cfg.coil_radius_m
            self.inductance=float(MU0*cfg.coil_turns**2*a*(np.log(8*a/g)-2))
        else:
            self.inductance=mean_coil.thin_wire_self_inductance_H()
        self.R=sum(c.resistance_ref_ohm for c in self.coils)
        self.C=sum(c.thermal_capacity_J_K for c in self.coils)
        rlo=self.mesh.r_edges_m[:-1,None,None];rhi=self.mesh.r_edges_m[1:,None,None]
        zlo=self.mesh.z_edges_m[None,None,:-1];zhi=self.mesh.z_edges_m[None,None,1:]
        tol=1e-12
        def region(ri,ro,za,zb):
            return (rlo>=ri-tol)&(rhi<=ro+tol)&(zlo>=za-tol)&(zhi<=zb+tol)
        # Connected U-return, with physical clearances from the annular channel.
        # All occupied cell extents must fit; a center-only mask can overlap it.
        self.core=np.broadcast_to(region(.01,.025,.004,.068)|
            region(.055,.075,.004,.068)|region(.01,.075,.004,.008),self.mesh.shape).copy()
        occupied_plasma=(rhi>cfg.r_inner_m+tol)&(rlo<cfg.r_outer_m-tol)&\
            (zhi>self.offset+tol)&(zlo<self.offset+cfg.length_m-tol)
        if cfg.core_enabled and np.any(self.core&occupied_plasma):
            raise ValueError('Magnetic core cells overlap the plasma channel; resolve physical geometry')
        if cfg.core_enabled and (self.mesh.dr_m>.005+tol or self.mesh.dz_m>.004+tol):
            raise ValueError('Connected core fixture requires dr<=5mm and dz<=4mm; coarser geometry is unresolved')
        self.material=SaturatingMaterial(relative_permeability_initial=cfg.core_relative_permeability)
        self.result=None;self.previous_current=None
        self.points=magnetic_face_positions(self.mesh)
        self.last_metadata={}

    def _to_plasma(self,vector):
        m=self.mesh
        padded=np.concatenate([vector[:,-1:],vector,vector[:,:1]],axis=1)
        th=np.r_[m.theta_centers_rad[-1]-2*np.pi,m.theta_centers_rad,m.theta_centers_rad[0]+2*np.pi]
        interpolation=RegularGridInterpolator((m.r_centers_m,th,m.z_centers_m),padded,bounds_error=True)
        target=self.cfg.mesh.centers.copy();target[...,2]+=self.offset
        return interpolation(target)

    def refresh(self,total_current_A_m2,coil_current_A,core_temperature_K,*,total_face_current_A=None):
        if self.cfg.plasma_self_magnetic_field:
            if self.cfg.plasma_current_source=='closed_graph':
                if total_face_current_A is None:
                    if np.any(total_current_A_m2!=0):
                        raise ValueError('Closed current graph requires the conservative total face currents')
                    total_face_current_A={key:np.zeros(shape) for key,shape in self.current_graph.faces.shapes.items()}
                free,normal=self.current_graph.field_with_faces(total_face_current_A,self.mesh)
            else:
                free,normal=self.current.field_with_faces(total_current_A_m2,self.mesh)
            # Cell vectors from the exact Stokes face averages: magnetic cell centres share theta
            # with the graph filaments, so point values carry O(1) filament near-field bias
            # (inner-cell B_theta had the wrong sign); the coil part keeps exact point values.
            plasma_B=_cell_vectors_from_normal_faces(normal)
            source_metadata=free.metadata
        else:
            plasma_B=np.zeros(self.mesh.shape+(3,));normal={k:np.zeros(p.shape[:-1]) for k,p in self.points.items()}
            source_metadata={'plasma_self_field_enabled':False}
        source=self.unit.magnetic_rtheta_z_T*coil_current_A+plasma_B
        faces={k:self.unit.face_normal_B_T[k]*coil_current_A+normal[k] for k in normal}
        self.result=self.solver.solve(source,self.material if self.cfg.core_enabled else None,
            self.core if self.cfg.core_enabled else None,core_temperature_K,source_face_B_T=faces,
            initial_correction_A=None if self.result is None else self.result.scalar_correction_A,rtol=2e-8)
        self.last_metadata={**source_metadata,**self.result.metadata,
            'magnetic_mode':'quasistatic material refresh, no induction/back-EMF in this hybrid branch',
            'exterior_domain':asdict(self.mesh),'core_calibrated':False,
            'coil_field_geometry':self.cfg.coil_geometry,
            'resolved_circular_paths':len(self.coils),'total_turns':sum(c.turns for c in self.coils),
            'core_geometry':'connected U return; occupied-cell overlap guard; illustrative dimensions',
            'coil_lumped_inductance_model':('vacuum mu0 N^2 a [ln(8a/GMD)-2] with the pack cross-section GMD' if self.cfg.coil_geometry=='pack' else 'mean-path vacuum thin-wire estimate')+'; transient material linkage is not connected',
            'plasma_current_return_path':('closed conservative graph with illustrative terminal collectors and exterior return'
                if self.cfg.plasma_current_source=='closed_graph' else 'not included in explicitly selected truncated volume source'),
            'plasma_source_B_rms_T':self.mesh.volume_weighted_l2(plasma_B),
            'total_B_rms_T':self.mesh.volume_weighted_l2(self.result.magnetic_rtheta_z_T)}
        return self._to_plasma(self.result.magnetic_rtheta_z_T)


def _current_cells(faces,face_current):
    flux=faces.flatten(face_current)/faces.area
    return np.stack([a@flux for a in faces.cell_average],axis=1).reshape(faces.mesh.shape+(3,))


def coupled_supply_current(supply,state,dt_s,closure,*,rtol=1e-11,max_iterations=20):
    """Iterate the plasma load with the supply's work-conjugate midpoint voltage.

    ``closure(V)`` must return a current result with ``anode_current_A``.
    The source state is held fixed during iteration and committed only once.
    Failure is explicit; no voltage/current clipping substitutes for coupling.
    """
    voltage=state.voltage_V
    for iteration in range(1,max_iterations+1):
        current=closure(voltage)
        step=supply.step(state,dt_s,current.anode_current_A)
        error=abs(step.terminal_voltage_V-voltage)
        if error<=rtol*max(abs(voltage),abs(step.terminal_voltage_V),1.):
            return current,step,iteration,error
        voltage=step.terminal_voltage_V
    raise RuntimeError('Plasma/supply midpoint iteration did not converge; reduce timestep')


def _make_surfaces(cfg):
    surfaces=[];thermal=[]
    for kind,radius in [('inner',cfg.r_inner_m),('outer',cfg.r_outer_m)]:
        model=SurfaceModel(radius,cfg.length_m,cfg.ntheta,cfg.nz,kind,2100.,
            # Smith's yield counts sputtered atoms, not BN molecular pairs.
            12.41*1.66053906660e-27,cfg.wall_thickness_m,
            binding_energy_eV=4.,sputtered_energy_eV=2.,
            sputter_yield=Smith2015HBNYield() if cfg.wear_enabled else None)
        surfaces.append(model)
        edges=np.linspace(radius-cfg.wall_thickness_m,radius,4) if kind=='inner' else np.linspace(radius,radius+cfg.wall_thickness_m,4)
        wallmesh=CylindricalWallMesh(tuple(edges),cfg.ntheta,cfg.nz,cfg.length_m,
                                    plasma_side='outer' if kind=='inner' else 'inner')
        material=ThermalMaterial(2100.,800.,15.,name='illustrative ceramic thermal fixture')
        thermal.append(WallThermalModel(wallmesh,material,cfg.wall_initial_temperature_K,
            ambient_K=300.,contact_h_W_m2_K=100.,emissivity=.8))
    return surfaces,thermal




def axial_force_diagnostics(mesh,current,closure):
    """Volume-integrated axial (z) forces in the plasma at one closure state.

    z is a Cartesian direction, so native z components can be summed over cells.
    Electron momentum balance of the inertialess fluid:
        0 = -e n E - grad p_e + J_e x B + (m_e nu / e) J_e
    The drag splits into electron-neutral, anomalous and floor parts. The
    anomalous part is a prescribed closure: it removes electron momentum without
    transferring it to any modeled particle or wall, so it appears as a missing
    reaction in the device force budget. -(J x B) is the reaction on the
    magnetic circuit (winding, core and the modeled return path).
    """
    if not closure:return {}
    V=mesh.volumes_m3;n=closure['n'];B=closure['field'];T=closure['temperature']
    je=current.electron_current_rtheta_z_A_m2;ji=closure['ion_current'];E=current.electric_rtheta_z_V_m
    def cross_z(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
    pressure=QE*n*T
    dpdz=np.gradient(pressure,mesh.dz_m,axis=2)
    drag=ME/QE*je[...,2]
    nu=closure['nu'];nu_en=np.minimum(closure['nu_en'],nu);nu_an=np.minimum(closure['nu_anomalous'],nu-nu_en)
    out={'force_JxB_total_z_N':float(np.sum(V*cross_z(je+ji,B))),
         'force_JexB_z_N':float(np.sum(V*cross_z(je,B))),
         'force_electric_on_ions_z_N':float(np.sum(V*QE*closure['ion_density']*E[...,2])),
         'force_electric_on_electrons_z_N':float(np.sum(V*(-QE)*n*E[...,2])),
         'force_electron_pressure_z_N':float(np.sum(V*(-dpdz))),
         'force_drag_electron_neutral_z_N':float(np.sum(V*drag*nu_en)),
         'force_drag_anomalous_z_N':float(np.sum(V*drag*nu_an)),
         'force_drag_floor_z_N':float(np.sum(V*drag*(nu-nu_en-nu_an)))}
    out['electron_momentum_balance_residual_z_N']=(out['force_electric_on_electrons_z_N']+out['force_electron_pressure_z_N']
        +out['force_JexB_z_N']+out['force_drag_electron_neutral_z_N']+out['force_drag_anomalous_z_N']+out['force_drag_floor_z_N'])
    return out

G0_M_S2=9.80665


def thrust_diagnostics(history,cfg,dt):
    """Momentum-flux thrust estimate from the heavy-particle exit ledger.

    Axial momentum balance of the heavy gas in the channel control volume gives the
    force the device exerts on the gas (equal and opposite to the thrust on the device):

        F = dP_channel/dt + [p_z out through exit] + electron pressure on the exit plane

    The injected gas momentum is NOT subtracted: the gas distributor is part of the
    thruster, so its reaction is part of the force on the device (2026-12-13 review).
    The channel-only balance (dP/dt + out - in) is kept for the heavy-ledger check.

    Exhaust ions and neutrals carry the outflow; anode-absorbed particles are a
    device-surface momentum exchange and belong to F through the inventory change.
    The dP/dt term makes F meaningful during start-up; in steady operation it
    vanishes and F is the usual exit momentum flux. Diagnostic only: plume and
    cathode flow, ion pressure and a magnetic/wall reaction-force cross-check are
    not included, and short runs are transients, not steady operation.
    """
    net=(history['exhaust_ion_axial_momentum_Ns']+history['exhaust_neutral_axial_momentum_Ns']
         +history['channel_heavy_axial_momentum_Ns'])
    step=np.concatenate([[0.],np.diff(net)/dt])+history['exit_electron_pressure_force_N']
    steps=len(net)-1;t=np.arange(len(net))*dt
    running=np.concatenate([[step[0]],np.cumsum(step[1:])/np.arange(1,steps+1)]) if steps else step.copy()
    half=steps//2 if steps>1 else 0;window=slice(half+1,steps+1) if steps>1 else slice(1,2)
    # Field-derived forces recorded at the end of step k push particles during step k+1, so their window is
    # shifted one record earlier than the momentum-rate window (2026-12-13 review).
    force_window=slice(half,steps) if steps>1 else slice(0,1)
    span=max(dt*len(step[window]),dt)
    ion=(history['exhaust_ion_axial_momentum_Ns'][-1]-history['exhaust_ion_axial_momentum_Ns'][half])/span
    neutral=(history['exhaust_neutral_axial_momentum_Ns'][-1]-history['exhaust_neutral_axial_momentum_Ns'][half])/span
    injected=(history['injected_axial_momentum_Ns'][-1]-history['injected_axial_momentum_Ns'][half])/span
    pressure=float(np.mean(history['exit_electron_pressure_force_N'][window]))
    inventory=(history['channel_heavy_axial_momentum_Ns'][-1]-history['channel_heavy_axial_momentum_Ns'][half])/span
    total=ion+neutral+inventory+pressure
    channel_total=total-injected
    # Measured injected (anode) mass flow over the same window, including valve/plenum lag.
    mdot=XENON_MASS_KG*float(history['injected_atoms'][-1]-history['injected_atoms'][half])/span
    power=float(np.mean(history['terminal_power_W'][window]))
    forces=None
    if 'force_JxB_total_z_N' in history:
        keys=[k for k in history if k.startswith('force_') or k=='electron_momentum_balance_residual_z_N']
        forces={k:float(np.mean(history[k][force_window])) for k in keys}
        anode_rate=(history['anode_heavy_axial_momentum_Ns'][-1]-history['anode_heavy_axial_momentum_Ns'][half])/span
        wall_rate=(history['wall_heavy_axial_momentum_Ns'][-1]-history['wall_heavy_axial_momentum_Ns'][half])/span
        heavy=channel_total-pressure
        predicted=forces['force_electric_on_ions_z_N']-anode_rate-wall_rate
        forces.update({
            'heavy_momentum_thrust_N':float(heavy),
            'electric_force_on_ions_minus_surface_absorption_N':float(predicted),
            'heavy_ledger_residual_N':float(heavy-predicted),
            'anode_absorbed_axial_momentum_rate_N':float(anode_rate),
            'wall_absorbed_axial_momentum_rate_N':float(wall_rate),
            'magnetic_reaction_on_device_z_N':float(-forces['force_JxB_total_z_N']),
            'anode_electron_pressure_force_N':float(np.mean(history['anode_electron_pressure_force_N'][force_window])),
            'injector_reaction_N':float(injected),
            'device_force_from_reactions_N':float(forces['force_JxB_total_z_N']
                +np.mean(history['anode_electron_pressure_force_N'][force_window])-anode_rate-wall_rate+injected),
            'note':('Device force from reactions = JxB (on the magnetic circuit) + anode electron pressure - momentum '
                    'absorbed at anode/walls + injector reaction; compare with the momentum-balance thrust. '
                    'Heavy ledger: dP/dt + out - in = F_E(ions) - momentum absorbed at anode and walls '
                    '(CEX is internal; electron-neutral drag is not transferred to neutral particles). '
                    'Electron balance: F_E(e) + F_p + JexB + drags = residual; the anomalous drag is a closure '
                    'momentum sink with no modeled reaction. Magnetic reaction = -(J x B) acts on the winding, core '
                    'and modeled return path.')})
    # Running specific impulse: impulse delivered since the start over the injected propellant weight, both
    # cumulative, so it is defined at every record (0 before any gas is injected). It includes the start-up
    # transient; the second-half value below is the headline number.
    impulse=np.concatenate([[0.],np.cumsum(step[1:])*dt])
    injected_mass=XENON_MASS_KG*(np.asarray(history['injected_atoms'],float)-float(history['injected_atoms'][0]))
    isp_running=np.divide(impulse,injected_mass*G0_M_S2,out=np.zeros_like(impulse),where=injected_mass>0)
    return {'thrust_step_N':step,'thrust_running_mean_N':running,'specific_impulse_running_s':isp_running,'force_balance':forces,
        'averaging_window_s':[float(t[half]),float(t[-1])],
        'second_half_mean_thrust_N':float(total),
        'components_N':{'exhaust_ions':float(ion),'exhaust_neutrals':float(neutral),
                        'channel_momentum_change':float(inventory),
                        'exit_electron_pressure':pressure},
        'injected_gas_momentum_flux_N':float(injected),
        'channel_force_on_gas_N':float(channel_total),
        'anode_mass_flow_kg_s':float(mdot),
        'specific_impulse_s':float(total/(mdot*G0_M_S2)) if mdot>0 else None,
        'mean_terminal_power_W':power,
        'thrust_to_power_mN_per_kW':float(1e6*total/power) if power>0 else None,
        'definition':'Control-volume axial momentum balance around the thruster (gas distributor included): dP_channel/dt + exhaust momentum flux + exit-plane electron pressure; mean over the second half of the run (after the feed step). Positive = thrust.',
        'status':'diagnostic only; not steady operation, not hardware validated',
        'not_included':['plume and cathode flow beyond the domain','ion pressure (cold-ion approximation)',
                        'magnetic/wall reaction-force cross-check']}


def run_device(config,*,progress=None):
    cfg=config.validate();start=time.perf_counter();m=cfg.mesh;dt=cfg.dt_s
    rng=np.random.default_rng(cfg.seed);rates=XenonRates()
    particles=initial_xenon(cfg,rng);initial_atoms=particles.atoms
    initial_heavy_energy=particles.kinetic_energy_J
    initial_ionization_energy=particles.ionization_energy_J
    moment=particles.moments(m,cfg.particle_field_basis);ne=moment['n_ion_m3'];Te=np.full(m.shape,cfg.initial_electron_temperature_eV)
    U=1.5*QE*ne*Te*m.volumes_m3
    initial_electron_energy=float(U.sum())
    source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in Path(__file__).parent.glob('*.py')}
    current_solver=HybridElectronCurrent(m,reconstruction=cfg.electron_current_reconstruction);f=current_solver.faces
    current_controller=CurrentSolveController(current_solver,cfg.current_solve_options)
    energy_boundaries=cfg.electron_energy_boundaries
    magnetic=DeviceMagnetics(cfg)
    coil=CircuitState(cfg.coil_initial_current_A,293.15)
    coil_drive=PowerDrive(mode='current',current_setpoint_A=cfg.coil_initial_current_A,
        max_voltage_V=cfg.coil_max_voltage_V,max_current_A=cfg.coil_max_current_A,
        power_limit_W=cfg.coil_max_power_W,current_controller_gain_ohm=10.)
    B=magnetic.refresh(np.zeros(m.shape+(3,)),coil.current_A,293.15)
    last_closure={}
    plume_events=[];snapshots=[];step_sources={}
    def neutral_flux(parts):
        ind=cell_indices(m,parts.position_rtheta_z);neutral=parts.charge_state==0
        if cfg.particle_field_basis=='cylindrical':v=parts.velocity_rtheta_z_m_s   # same basis as the ion flux
        else:
            theta_center=m.centers_rtheta_z.reshape(-1,3)[ind,1]
            v=_rotate_basis(parts.velocity_rtheta_z_m_s,parts.position_rtheta_z[:,1],theta_center)
        n=int(np.prod(m.shape))
        return np.stack([np.bincount(ind,weights=parts.weights_atoms*neutral*v[:,d],minlength=n).reshape(m.shape)/m.volumes_m3
                         for d in range(3)],axis=-1)
    def snapshot(step):
        """Moment state after a step plus that step's exact ion face transfers and ionization (learning data)."""
        mo=particles.moments(m,cfg.particle_field_basis)
        row={'step':step,'time_s':step*dt,'n_ion_m3':mo['n_ion_m3'],'n_neutral_m3':mo['n_neutral_m3'],
             'ion_flux_m2_s':mo['ion_current_A_m2']/QE,'neutral_flux_m2_s':neutral_flux(particles),
             'ion_kinetic_energy_J_cells':mo['ion_kinetic_energy_J_cells'],
             'electron_temperature_eV':Te.copy(),'potential_V':cur.potential_V.copy(),
             'electric_rtheta_z_V_m':cur.electric_rtheta_z_V_m.copy(),'magnetic_rtheta_z_T':B.copy(),
             'discharge_voltage_V':supply_state.voltage_V,'anode_current_A':cur.anode_current_A,
             'coil_current_A':coil.current_A}
        zeros={'ion_face_r_atoms':np.zeros(f.shapes['r']),'ion_face_theta_atoms':np.zeros(f.shapes['theta']),
               'ion_face_z_atoms':np.zeros(f.shapes['z']),'ionized_atoms_cells':np.zeros(m.shape),
               'injected_atoms':0.}
        row.update({k:step_sources.get(k,v) for k,v in zeros.items()})
        snapshots.append(row)
    def closure(moment,temperature,field,voltage,ion_face=None):
        n=np.maximum(moment['n_ion_m3'],cfg.electron_density_conditioning_floor_m3)
        r=rates.evaluate(temperature)
        nu_en=moment['n_neutral_m3']*r['electron_neutral_m3_s']
        nu_anomalous=cfg.anomalous_collision_fraction*QE*np.linalg.norm(field,axis=-1)/ME
        nu=np.maximum(nu_en+nu_anomalous,cfg.minimum_collision_frequency_s_1)
        last_closure.update(n=n,field=field,temperature=temperature,nu=nu,nu_en=nu_en,
                            nu_anomalous=nu_anomalous,ion_current=moment['ion_current_A_m2'],
                            ion_density=moment['n_ion_m3'])
        system=current_solver.assemble(n,temperature,nu,field,moment['ion_current_A_m2'],voltage,
                                       ion_face_current_A=ion_face)
        return current_controller.solve(system)
    cur=closure(moment,Te,B,cfg.discharge_voltage_V)
    supply=DischargeSupply(cfg.discharge_voltage_V,cfg.discharge_voltage_V*1.2,
        cfg.discharge_current_limit_A,cfg.discharge_power_limit_W,cfg.output_capacitance_F,
        controller_time_constant_s=1e-4,controller_conductance_A_V=.2)
    supply_state=SupplyState(cfg.discharge_voltage_V,min(max(cur.anode_current_A,0),cfg.discharge_current_limit_A))
    feed=PlenumModel(1e-6,cfg.neutral_temperature_K,1e-6,valve_time_constant_s=.01)
    feed_state=PlenumState(cfg.mass_flow_kg_s/feed.outflow_rate_per_s,cfg.mass_flow_kg_s)
    cathode=CathodeModel(1e-5,2.,1.2e6,5.,.01,max_emission_current_A=50.)
    cathode_state=CathodeState(2000.)
    surface_models,thermal=_make_surfaces(cfg)
    surface_states=[SurfaceState.zeros(cfg.ntheta,cfg.nz) for _ in range(2)]
    pending_heat=[np.zeros((cfg.ntheta,cfg.nz)) for _ in range(2)]
    injected_atoms=lost_atoms=ionized_atoms=0.
    totals={name:0. for name in ('particle_field_work_J','ion_face_work_J','electron_electric_work_J',
        'terminal_work_J','electron_energy_residual_J','excitation_loss_J','ionization_storage_gain_J',
        'wall_heat_J','wall_erosion_energy_J','coil_source_J','coil_heat_J','feed_reservoir_heat_J',
        'exhaust_kinetic_J','exhaust_ionization_J','anode_heavy_kinetic_J','anode_ionization_J',
        'electron_anode_energy_out_J','electron_cathode_energy_out_J','electron_radial_energy_out_J',
        'cathode_thermal_emission_loss_J','cathode_attachment_energy_gap_J',
        'injected_kinetic_J','supply_source_J','supply_load_J',
        'supply_energy_residual_J','wall_thermal_residual_J','surface_energy_residual_J',
        'wall_exchange_residual_J','cathode_energy_residual_J')}
    # Axial heavy-particle momentum ledger (N s) for the thrust diagnostic.
    momentum={name:0. for name in ('exhaust_ion_axial_momentum_Ns','exhaust_neutral_axial_momentum_Ns',
        'injected_axial_momentum_Ns','anode_heavy_axial_momentum_Ns','wall_heavy_axial_momentum_Ns')}
    exit_area_m2=m.centers_rtheta_z[:,:,-1,0]*m.dr_m*m.dtheta_rad
    for terminal in ('anode','cathode'):
        for component in ('advective_outward','conductive_outward','advective_incoming','advective_outgoing'):
            totals[f'electron_{terminal}_{component}_J']=0.
    maxima={'ion_continuity_C':0.,'electron_current_relative':0.,'energy_rejected_ionization_events':0,
            'cex_range_extension_queries':0,'cex_neutral_limited_events':0,'cex_max_probability':0.,'density_floor_cells':0,'particle_cell_crossing':0.,
            'cathode_unmet_A':0.,'cathode_gross_emission_A':0.,'cathode_gross_collection_A':0.,
            'supply_coupling_iterations':0,'supply_coupling_voltage_error_V':0.,
            'partial_ionization_events':0,'ionization_event_probability':0.,
            'wall_energy_iterations':0,'wall_energy_temperature_error_eV':0.,
            'wall_sheath_log_ratio_min':float('inf'),'wall_sheath_log_ratio_max':-float('inf'),
            'wall_sheath_flux_factor_max':0.,'wall_sheath_macro_kick_max':0.,'wall_sheath_hits_per_tau_min':float('inf'),
            'max_temperature_eV':float(Te.max())}
    # Time-averaged wall ion flux in units of the local Bohm current, per wall cell.
    wall_flux_factor=[np.ones(m.nz) for _ in range(2)]      # theta-pooled ring averages
    wall_flux_weight=1-np.exp(-dt/cfg.wall_sheath_averaging_time_s)
    records=[];impact_records=[];refresh_times=[];last_thermal_step=0;last_cex_step=0
    def record(step):
        state={ 'step':step,'time_s':step*dt,'computational_particles':len(particles),
            'neutral_atoms':float(np.sum(moment['neutral_atoms_cells'])),'ion_atoms':float(np.sum(moment['ion_atoms_cells'])),
            'atom_balance_residual':particles.atoms+lost_atoms-initial_atoms-injected_atoms,
            'injected_atoms':injected_atoms,'lost_atoms':lost_atoms,'ionized_atoms':ionized_atoms,
            'discharge_voltage_V':supply_state.voltage_V,'anode_current_A':cur.anode_current_A,
            'cathode_current_A':cur.cathode_current_A,'terminal_power_W':cur.terminal_power_W,
            'coil_current_A':coil.current_A,'coil_temperature_K':coil.temperature_K,
            'electron_temperature_min_eV':float(Te.min()),'electron_temperature_max_eV':float(Te.max()),
            'electron_energy_J':float(U.sum()),'heavy_kinetic_energy_J':particles.kinetic_energy_J,
            'ionization_stored_energy_J':particles.ionization_energy_J,
            'magnetic_B_rms_T':m.volume_weighted_l2(B),
            'magnetic_angular_variation_rms_T':m.volume_weighted_l2(B-B.mean(axis=1,keepdims=True)),
            'wall_temperature_max_K':max(float(t.temperature_K.max()) for t in thermal),
            'wall_recession_max_m':max(float(s.recession_m.max()) for s in surface_states),
            **momentum,
            'channel_heavy_axial_momentum_Ns':XENON_MASS_KG*float(np.sum(particles.weights_atoms*particles.velocity_rtheta_z_m_s[:,2])),
            'exit_electron_pressure_force_N':float(np.sum(QE*ne[:,:,-1]*Te[:,:,-1]*exit_area_m2)),
            'anode_electron_pressure_force_N':float(np.sum(QE*ne[:,:,0]*Te[:,:,0]*exit_area_m2)),
            **axial_force_diagnostics(m,cur,last_closure),
            'plenum_pressure_Pa':feed.pressure(feed_state),'cathode_temperature_K':cathode_state.temperature_K,
            'current_relative_residual':cur.relative_current_residual,
            **totals}
        state['ion_particle_face_work_defect_J']=totals['particle_field_work_J']-totals['ion_face_work_J']
        records.append(state)
    record(0)
    if cfg.snapshot_every:snapshot(0)
    for step in range(1,cfg.steps+1):
        # Exact reservoir/valve inventory; total injected mass is preserved by
        # the physical-weight inlet sampler, including angular modulation.
        feed_step=feed.step(feed_state,dt,cfg.mass_flow_kg_s*(cfg.feed_final_multiplier if step>cfg.steps/2 else 1.))
        feed_state=feed_step.state;totals['feed_reservoir_heat_J']+=feed_step.isothermal_reservoir_heat_in_J
        if feed_step.mass_to_inject_kg>0:
            batch=sample_neutral_injection(cfg.injected_particles_per_step,feed_step.mass_to_inject_kg/dt,dt,
                cfg.neutral_temperature_K,ri=cfg.r_inner_m,ro=cfg.r_outer_m,
                amplitude=cfg.angular_modulation,seed=rng)
            new=XenonParticles.from_injection(batch)
            particles=XenonParticles.concatenate(particles,new)
            injected_atoms+=new.atoms;totals['injected_kinetic_J']+=new.kinetic_energy_J
            momentum['injected_axial_momentum_Ns']+=XENON_MASS_KG*float(np.sum(new.weights_atoms*new.velocity_rtheta_z_m_s[:,2]))
        particles,events,push=push_open(particles,m,cur.electric_rtheta_z_V_m,B,dt,field_basis=cfg.particle_field_basis)
        lost_atoms+=float(np.sum(events.weights_atoms))
        totals['particle_field_work_J']+=push['field_work_J']
        maxima['ion_continuity_C']=max(maxima['ion_continuity_C'],push['max_continuity_residual_C'])
        maxima['particle_cell_crossing']=max(maxima['particle_cell_crossing'],push['max_cell_crossing'])
        moment=particles.moments(m,cfg.particle_field_basis)
        ne=np.maximum(moment['n_ion_m3'],cfg.electron_density_conditioning_floor_m3)
        maxima['density_floor_cells']=max(maxima['density_floor_cells'],int(np.sum(moment['n_ion_m3']<cfg.electron_density_conditioning_floor_m3)))
        # CEX is subcycled over the steps since the previous CEX update; the
        # final step closes a trailing partial interval (v0.7 skipped it).
        if step%cfg.cex_every==0 or step==cfg.steps:
            particles,cex=charge_exchange(particles,m,(step-last_cex_step)*dt,rng,outside=cfg.cex_range_policy)
            last_cex_step=step
            maxima['cex_range_extension_queries']+=cex['range_extension_queries']
            maxima['cex_neutral_limited_events']+=cex['neutral_limited_events']
            maxima['cex_max_probability']=max(maxima['cex_max_probability'],cex['max_probability'])
        # Reaction threshold energy becomes explicit ion internal energy.
        target_weight=cfg.initial_ion_density_m3*m.volumes_m3/cfg.ion_particles_per_cell
        particles,reaction=ionize(particles,m,ne,Te,dt,rng,.7*U,rates=rates,
                                 target_ion_weight_atoms=target_weight)
        maxima['energy_rejected_ionization_events']+=reaction['energy_rejected_macro_events']
        maxima['partial_ionization_events']+=reaction['partial_weight_macro_events']
        maxima['ionization_event_probability']=max(maxima['ionization_event_probability'],reaction['max_event_probability'])
        ionized_atoms+=reaction['ionized_atoms'];moment=particles.moments(m,cfg.particle_field_basis)
        ne=np.maximum(moment['n_ion_m3'],cfg.electron_density_conditioning_floor_m3)
        rate_values=rates.evaluate(Te)
        excitation=ne*moment['n_neutral_m3']*rate_values['excitation_m3_s']*rate_values['excitation_energy_eV']*QE*m.volumes_m3*dt
        losses=reaction['electron_energy_loss_J_cells']+excitation
        ion_face={k:push[f'charge_transfer_{k}_C']/dt for k in ('r','theta','z')}
        if cfg.snapshot_every:
            # Accumulated since the previous snapshot (exact interval sources for snapshot_every > 1).
            for k in ('r','theta','z'):
                step_sources[f'ion_face_{k}_atoms']=step_sources.get(f'ion_face_{k}_atoms',0.)+push[f'charge_transfer_{k}_C']/QE
            step_sources['ionized_atoms_cells']=(step_sources.get('ionized_atoms_cells',0.)
                +reaction['electron_energy_loss_J_cells']/(QE*IONIZATION_ENERGY_EV))
        # The current solve and output capacitor share the same midpoint
        # terminal voltage. Particle force remains partitioned; its separate
        # particle/face work defect is retained below.
        cur,supply_step,iterations,voltage_error=coupled_supply_current(supply,supply_state,dt,
            lambda v:closure(moment,Te,B,v,ion_face))
        maxima['supply_coupling_iterations']=max(maxima['supply_coupling_iterations'],iterations)
        maxima['supply_coupling_voltage_error_V']=max(maxima['supply_coupling_voltage_error_V'],voltage_error)
        supply_state=supply_step.state
        totals['supply_source_J']+=supply_step.input_energy_J;totals['supply_load_J']+=supply_step.load_energy_J
        totals['supply_energy_residual_J']+=supply_step.energy_residual_J
        cathode_e_current=cur.electron_face_current_A['z'][...,-1]
        emission=float(np.maximum(cathode_e_current,0.).sum())
        collection=float(np.maximum(-cathode_e_current,0.).sum())
        old_cathode_temperature=cathode_state.temperature_K
        cathode_step=cathode.step(cathode_state,dt,emission,heater_power_W=60.,keeper_current_A=1.)
        cathode_state=cathode_step.state
        maxima['cathode_unmet_A']=max(maxima['cathode_unmet_A'],cathode_step.unmet_current_A)
        maxima['cathode_gross_emission_A']=max(maxima['cathode_gross_emission_A'],emission)
        maxima['cathode_gross_collection_A']=max(maxima['cathode_gross_collection_A'],collection)
        if cathode_step.unmet_current_A>1e-6:
            raise RuntimeError('Cathode capacity cannot close requested current; revise operating point or implement a coupled capacity-limited boundary')
        totals['cathode_energy_residual_J']+=cathode_step.energy_residual_J
        totals['cathode_thermal_emission_loss_J']+=cathode_step.emitted_energy_J
        # Floating unresolved sheath: net wall current is zero. Primary and
        # secondary electron fluxes carry an explicit energy loss. Dynamic
        # dielectric charging is a separately tested component, not imposed here.
        # Iterate the logarithmic sheath drop at accepted electron temperature.
        # The bulk conductivity/heat-conductivity state is still lagged in this
        # partitioned first-order driver; only the wall closure iterates here.
        # The exchanged energy pairs with this step's actual wall ions (charge/dt),
        # so sheath work reaches the material only where ions arrived. In the
        # default 'time_averaged' mode the logarithmic drop is set by the
        # exponentially averaged ion flux, normalized by the local Bohm current
        # so density/temperature changes act immediately and only macro-ion shot
        # noise is averaged (time constant wall_sheath_averaging_time_s). The
        # v0.7 'per_step' mode used the shot current for the drop as well, which
        # made it dt dependent and aborted under dt refinement.
        ir=ion_face['r']
        predicted=Te.copy()
        for wall_iteration in range(1,21):
            coefficient=np.zeros(f.nfaces);constant=np.zeros(f.nfaces);wall_closures=[];trial_factor=[];kick=0.;hits_per_tau=np.inf
            for wall in range(2):
                index=0 if wall==0 else -1
                ion_I=np.maximum(-ir[index] if wall==0 else ir[index],0.)
                drive=None
                if cfg.wall_sheath_current!='per_step':
                    bohm=bohm_ion_current(ne[index],predicted[index],surface_models[wall].area_m2,XENON_MASS_KG-ME)
                if cfg.wall_sheath_current=='bohm':
                    drive=bohm                         # classical: the ion flux equals the Bohm flux
                elif cfg.wall_sheath_current=='time_averaged':
                    drive,factor,stats=pooled_sheath_flux(wall_flux_factor[wall],ion_I,bohm,wall_flux_weight)
                    trial_factor.append(factor);kick=max(kick,stats['kick_max'])
                    if stats['hits_per_tau_min'] is not None:hits_per_tau=min(hits_per_tau,stats['hits_per_tau_min'])
                boundary=floating_wall_coefficients(ion_I,ne[index],predicted[index],
                    surface_models[wall].area_m2,secondary_yield=cfg.secondary_yield,
                    secondary_temperature_eV=cfg.secondary_temperature_eV,sheath_current_A=drive)
                wall_closures.append(boundary)
                radial_c=np.zeros(f.shapes['r']);radial_b=np.zeros_like(radial_c)
                radial_c[index]=boundary.coefficient_W_eV;radial_b[index]=boundary.constant_W
                coefficient[f.slices['r']]+=radial_c.ravel();constant[f.slices['r']]+=radial_b.ravel()
            energy=advance_electron_energy(f,U,ne,Te,cur,dt,reaction_loss_J_cells=losses,
                electron_boundaries=energy_boundaries,radial_energy_coefficient_W_eV=coefficient,
                radial_energy_constant_W=constant)
            wall_error=float(np.max(np.abs(energy.temperature_eV[[0,-1]]-predicted[[0,-1]])))
            if wall_error<=1e-9*max(float(energy.temperature_eV.max()),1.):break
            predicted=energy.temperature_eV
        else:raise RuntimeError('Floating-wall energy iteration did not converge; reduce timestep')
        maxima['wall_energy_iterations']=max(maxima['wall_energy_iterations'],wall_iteration)
        if trial_factor:
            wall_flux_factor=trial_factor
            maxima['wall_sheath_macro_kick_max']=max(maxima['wall_sheath_macro_kick_max'],kick)
            maxima['wall_sheath_hits_per_tau_min']=min(maxima['wall_sheath_hits_per_tau_min'],hits_per_tau)
        for wall in range(2):
            closure_active=wall_closures[wall].active
            if np.any(closure_active):
                logs=wall_closures[wall].log_current_ratio[closure_active]
                maxima['wall_sheath_log_ratio_min']=min(maxima['wall_sheath_log_ratio_min'],float(logs.min()))
                maxima['wall_sheath_log_ratio_max']=max(maxima['wall_sheath_log_ratio_max'],float(logs.max()))
            if trial_factor:
                maxima['wall_sheath_flux_factor_max']=max(maxima['wall_sheath_flux_factor_max'],float(wall_flux_factor[wall].max()))
        maxima['wall_energy_temperature_error_eV']=max(maxima['wall_energy_temperature_error_eV'],wall_error)
        U=energy.energy_J_cells;Te=energy.temperature_eV
        if Te.max()>100:raise RuntimeError('Electron temperature exceeds packaged reaction-data range; supply additional data or resolve the operating point')
        totals['electron_energy_residual_J']+=energy.residual_J
        totals['electron_electric_work_J']+=energy.source_energy_J
        totals['ion_face_work_J']+=float(cur.cell_ion_face_power_W.sum())*dt
        totals['terminal_work_J']+=cur.terminal_power_W*dt
        totals['excitation_loss_J']+=float(excitation.sum())
        totals['ionization_storage_gain_J']+=float(reaction['electron_energy_loss_J_cells'].sum())
        for name in ('anode','cathode','radial'):
            totals[f'electron_{name}_energy_out_J']+=energy.boundary_energy_J[name]
        for terminal,ledger in energy.metadata['terminal_energy_ledger_J'].items():
            for component in ('advective_outward','conductive_outward','advective_incoming','advective_outgoing'):
                totals[f'electron_{terminal}_{component}_J']+=ledger[f'{component}_J']
        emitted_thermal_energy=(emission*dt*BOLTZMANN_J_K/QE*
            (old_cathode_temperature+cathode_state.temperature_K))
        totals['cathode_attachment_energy_gap_J']+=-energy.boundary_energy_J['cathode']-emitted_thermal_energy
        maxima['electron_current_relative']=max(maxima['electron_current_relative'],cur.relative_current_residual)
        maxima['max_temperature_eV']=max(maxima['max_temperature_eV'],float(Te.max()))
        # Surface events drive the wall heat and wear models. Recombination
        # releases the absorbed Xe+ internal energy once at a material wall.
        for wall in range(2):
            selected=events.boundary_code==wall;ions=selected&(events.charge_state==1)
            pos=events.position_rtheta_z[ions];count=events.weights_atoms[ions]
            it=(np.floor(pos[:,1]/m.dtheta_rad).astype(int)%m.ntheta)
            iz=np.clip(np.floor(pos[:,2]/m.dz_m).astype(int),0,m.nz-1)
            kinetic=np.divide(events.kinetic_energy_J[ions],QE*count)
            angle=np.arccos(events.incidence_cosine[ions])
            index=0 if wall==0 else -1
            exchange=wall_closures[wall].evaluate(Te[index],dt)
            sheath=exchange.ion_sheath_work_J
            electron_heat=exchange.incident_electron_material_energy_J
            emitted=exchange.emitted_electron_energy_J
            totals['wall_exchange_residual_J']+=exchange.exchange_residual_J
            recombination=np.zeros((m.ntheta,m.nz))
            if np.any(ions):np.add.at(recombination,(it,iz),events.ionization_energy_J[ions])
            surf=surface_models[wall].apply_impacts(surface_states[wall],it,iz,count,kinetic,angle,
                wall_temperature_K=thermal[wall].surface_temperature_K,
                unresolved_sheath_work_J=sheath,electron_heat_in_J=electron_heat+recombination,
                emitted_electron_energy_J=emitted,radial_cell_width_m=m.dr_m)
            surface_states[wall]=surf.state
            heat=surf.deposited_heat_J.copy()
            neutral=selected&(events.charge_state==0)
            if np.any(neutral):
                p=events.position_rtheta_z[neutral];jt=(p[:,1]/m.dtheta_rad).astype(int)%m.ntheta
                jz=np.clip((p[:,2]/m.dz_m).astype(int),0,m.nz-1)
                np.add.at(heat,(jt,jz),events.kinetic_energy_J[neutral])
            pending_heat[wall]+=heat
            totals['wall_heat_J']+=float(heat.sum())
            totals['wall_erosion_energy_J']+=float((surf.surface_binding_energy_J+surf.sputtered_kinetic_energy_J).sum())
            totals['surface_energy_residual_J']+=surf.energy_residual_J
            for j in range(len(count)):
                impact_records.append((step*dt,wall,int(it[j]),int(iz[j]),count[j],float(kinetic[j]),float(angle[j]),
                    float(surf.material_impact_energy_eV[j]),float(surf.material_impact_angle_rad[j])))
        exhaust=events.boundary_code==3
        pz=XENON_MASS_KG*events.weights_atoms*events.velocity_rtheta_z_m_s[:,2]
        momentum['exhaust_ion_axial_momentum_Ns']+=float(np.sum(pz[exhaust&(events.charge_state==1)]))
        momentum['exhaust_neutral_axial_momentum_Ns']+=float(np.sum(pz[exhaust&(events.charge_state==0)]))
        momentum['anode_heavy_axial_momentum_Ns']+=float(np.sum(pz[events.boundary_code==2]))
        momentum['wall_heavy_axial_momentum_Ns']+=float(np.sum(pz[events.boundary_code<2]))
        if step>cfg.steps//2 or cfg.steps<2:
            take=exhaust&(events.charge_state==1)
            plume_events.append((events.weights_atoms[take],events.position_rtheta_z[take],events.velocity_rtheta_z_m_s[take]))
        totals['exhaust_kinetic_J']+=float(events.kinetic_energy_J[exhaust].sum())
        totals['exhaust_ionization_J']+=float(events.ionization_energy_J[exhaust].sum())
        anode=events.boundary_code==2
        totals['anode_heavy_kinetic_J']+=float(events.kinetic_energy_J[anode].sum())
        totals['anode_ionization_J']+=float(events.ionization_energy_J[anode].sum())
        if step%cfg.thermal_update_every==0 or step==cfg.steps:
            interval=(step-last_thermal_step)*dt
            for wall in range(2):
                heat_step=thermal[wall].step(interval,pending_heat[wall])
                totals['wall_thermal_residual_J']+=heat_step.energy_residual_J
                pending_heat[wall].fill(0)
            last_thermal_step=step
        # Coil power/temperature is an independent quasistatic drive here.
        # Reciprocal full-Maxwell back-EMF remains in the separate em-run branch.
        coil_step=midpoint_power_step(coil,coil_drive,dt,total_inductance_H=magnetic.inductance,
            resistance_ref_ohm=magnetic.R,temperature_coefficient_per_K=.00393,reference_temperature_K=293.15,
            heat_capacity_J_K=magnetic.C,ambient_temperature_K=293.15,thermal_conductance_W_K=.4)
        coil=coil_step.state
        totals['coil_source_J']+=coil_step.input_energy_J;totals['coil_heat_J']+=coil_step.joule_energy_J
        if step%cfg.magnetic_refresh_every==0:
            B=magnetic.refresh(_current_cells(f,cur.total_face_current_A),coil.current_A,coil.temperature_K,
                               total_face_current_A=cur.total_face_current_A)
            refresh_times.append(step*dt)
        record(step)
        if cfg.snapshot_every:
            step_sources['injected_atoms']=step_sources.get('injected_atoms',0.)+(float(new.atoms) if feed_step.mass_to_inject_kg>0 else 0.)
            if step%cfg.snapshot_every==0:
                snapshot(step);step_sources.clear()
        if progress is not None and (step%max(1,cfg.steps//10)==0 or step==cfg.steps):
            progress({'step':step,'steps':cfg.steps,'Te_max_eV':float(Te.max()),'particles':len(particles)})
    history={key:np.asarray([row[key] for row in records]) for key in records[0]}
    thrust=thrust_diagnostics(history,cfg,dt)
    for key in ('thrust_step_N','thrust_running_mean_N','specific_impulse_running_s'):history[key]=thrust.pop(key)
    window=thrust['averaging_window_s']
    plume=plume_diagnostics(*(np.concatenate([e[i] for e in plume_events]) if plume_events else np.zeros((0,) if i==0 else (0,3))
                              for i in range(3)),window[1]-window[0],
                            anode_mass_flow_kg_s=thrust['anode_mass_flow_kg_s'],
                            exit_potential_V=float(np.mean(cur.potential_V[:,:,-1])))
    material_balance=(float(U.sum())-initial_electron_energy+
        particles.kinetic_energy_J-initial_heavy_energy+
        particles.ionization_energy_J-initial_ionization_energy+
        totals['electron_anode_energy_out_J']+totals['electron_cathode_energy_out_J']+
        totals['anode_heavy_kinetic_J']+totals['anode_ionization_J']+
        totals['exhaust_kinetic_J']+totals['exhaust_ionization_J']+
        totals['wall_heat_J']+totals['wall_erosion_energy_J']+totals['excitation_loss_J']-
        totals['injected_kinetic_J']-totals['terminal_work_J'])
    ion_work_defect=totals['particle_field_work_J']-totals['ion_face_work_J']
    for key in ('wall_sheath_log_ratio_min','wall_sheath_log_ratio_max','wall_sheath_hits_per_tau_min'):
        if not np.isfinite(maxima[key]):maxima[key]=None           # no wall hits
    if cfg.wall_sheath_current=='time_averaged':
        # The average starts at the Bohm value (F=1); it reflects the wall flux only after a few tau and with
        # several hits per tau per ring. Shorter or sparser runs mostly report the Bohm prior.
        sampled=cfg.steps*dt>=3*cfg.wall_sheath_averaging_time_s and (maxima['wall_sheath_hits_per_tau_min'] or 0)>=5
        maxima['wall_sheath_average_resolved']=bool(sampled)
    metadata={'version':'0.8.0','config':asdict(cfg),'coordinate_system':'native cylindrical r theta z',
        'axisymmetric':False,'full_Maxwell':False,'hybrid_quasineutral_electron_fluid':True,
        'moving_xenon_neutrals_and_ions':True,'reaction_source':rates.metadata.get('provenance',rates.metadata.get('source','see packaged table')),
        'boundaries':{'theta':'periodic full circumference','axial_particles':'open absorbing anode and exhaust',
                      'radial_particles':'absorbing material walls','electron_radial':{'bohm':'classical floating sheath (ion flux = Bohm flux) with constant SEE yield','time_averaged':'floating sheath driven by the theta-pooled time-averaged Bohm-normalized wall ion flux, constant SEE yield','per_step':'floating sheath driven by the per-step wall ion current (v0.7), constant SEE yield'}[cfg.wall_sheath_current],
                      'electron_axial_potential':'fixed anode/cathode scalar potential',
                      'electron_current_reconstruction':cfg.electron_current_reconstruction,
                      'electron_axial_energy':energy_boundaries.as_dict()},
        'initial_atoms':initial_atoms,'final_atoms':particles.atoms,'injected_atoms':injected_atoms,'lost_atoms':lost_atoms,
        'relative_atom_balance_residual':float(np.max(np.abs(history['atom_balance_residual'])))/initial_atoms,
        'maxima':maxima,'totals':totals,'magnetic':magnetic.last_metadata,'magnetic_refresh_times_s':refresh_times,
        'ion_particle_face_work_defect_J':totals['particle_field_work_J']-totals['ion_face_work_J'],
        'thrust':thrust,'plume':plume,
        'initial_electron_energy_J':initial_electron_energy,
        'initial_heavy_kinetic_energy_J':initial_heavy_energy,
        'initial_ionization_energy_J':initial_ionization_energy,
        'plasma_material_energy_residual_J':material_balance,
        'plasma_material_residual_minus_ion_work_defect_J':material_balance-ion_work_defect,
        'supply_partition_work_defect_J':totals['supply_load_J']-totals['terminal_work_J'],
        'current_solver':current_controller.summary(),
        'final_current_diagnostics':cur.metadata,
        'predictive_validation':False,'steady_state_demonstrated':False,'lifetime_prediction':False,
        'remaining_approximations':[
            'Quasineutral inertialess Maxwellian electron fluid with empirical anomalous collision fraction; no electron distribution function.',
            'NGP heavy-particle moments/fields and first-order partitioned fluid coupling; actual ion work versus face-work defect is reported, not corrected away.',
            'Diagonal heat conduction and implicit upwind enthalpy; full Hall tensor is retained only in electrical transport.',
            'Material fields are refreshed magnetostatically; hybrid induction and reciprocal coil back-EMF are not connected. The separate full-Maxwell em-run reference retains both.',
            'Closed-graph plasma current uses exact conserved face currents and illustrative terminal collectors/return routing. Filament smoothing, source quadrature, actual lead paths and core feedthrough geometry require refinement/calibration; optional volume_only omits returns.',
            'Generic winding/core/thermal/feed/supply/cathode properties are uncalibrated. Nonlinear core law is explicitly synthetic.',
            'Instantaneous floating sheath/constant SEE closure; dynamic dielectric charging helper is separately verified but not coupled to this field solve.',
            'All heavy particles are absorbed at the four physical surfaces. Neutral reflection, desorption and recycling of absorbed ions into neutral xenon are not connected.',
            'Cathode capacity uses gross incoming electron current. Independently specified terminal electron inflow and conductive reservoirs remain an unresolved attachment/sheath approximation; fixed 2eV is the historical default. Signed advective/conductive energy exchanges and the gap from cathode thermal emission are reported.',
            'Published h-BN sputter fit is not a calibrated lifetime law for the user device. Recession maps evolve but plasma/solid remeshing and sputter-product transport are not connected.',
            'No resolved plume expansion across the axis; open axial exhaust ends the annular domain. The plume metadata is a ballistic far-field projection of exhausted ions (no plume field, CEX or cathode plume).',
            'Optional CNN predicts only a starting potential correction. Its training envelope is synthetic and every selected proposal is corrected by the unchanged physical current solver; no learned transport, denoising or kinetic trajectory model is active.',
            'Finite mesh, particle statistics, coupling intervals and CEX range policy require further convergence; this short startup is not an operating discharge validation.'],
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform()},
        'source_sha256_at_start':source_hashes,
        'wall_clock_seconds':time.perf_counter()-start,'completed':True}
    return {'metadata':metadata,'history':history,'particles':particles,'potential_V':cur.potential_V,
        'current_solver_trace':current_controller.records,
        'snapshots':{k:np.asarray([row[k] for row in snapshots]) for k in snapshots[0]} if snapshots else None,
        'electron_temperature_eV':Te,'electron_energy_J_cells':U,'magnetic_rtheta_z_T':B,
        'neutral_density_m3':moment['n_neutral_m3'],'ion_density_m3':moment['n_ion_m3'],
        'surface_states':surface_states,'wall_temperature_K':[t.temperature_K for t in thermal],
        'impacts':np.asarray(impact_records,dtype=float).reshape(-1,9)}


def write_device_results(result,output):
    p=Path(output);p.mkdir(parents=True,exist_ok=True)
    with (p/'history.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(result['history']);writer.writerows(zip(*result['history'].values()))
    (p/'metadata.json').write_text(json.dumps(result['metadata'],indent=2,allow_nan=False)+'\n')
    (p/'current_solver_trace.json').write_text(json.dumps(result['current_solver_trace'],indent=2,allow_nan=False)+'\n')
    particles=result['particles']
    arrays={k:result[k] for k in ('potential_V','electron_temperature_eV','electron_energy_J_cells','magnetic_rtheta_z_T','neutral_density_m3','ion_density_m3','impacts')}
    arrays.update(position_rtheta_z=particles.position_rtheta_z,velocity_rtheta_z_m_s=particles.velocity_rtheta_z_m_s,
                  weights_atoms=particles.weights_atoms,charge_state=particles.charge_state)
    for i,state in enumerate(result['surface_states']):
        arrays[f'wall_{i}_recession_m']=state.recession_m;arrays[f'wall_{i}_temperature_K']=result['wall_temperature_K'][i]
    np.savez_compressed(p/'result.npz',**arrays)
    if result.get('snapshots'):
        np.savez_compressed(p/'snapshots.npz',**result['snapshots'])
    return p
