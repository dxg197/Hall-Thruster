"""Conservative checkpoint remap for UNIFORM cylindrical wall recession.

The plasma state may vary with r, theta and z. Each wall's requested recession
must, however, be exactly uniform in theta and z; this module rejects general
wall maps. It expands the annular plasma domain, retains physical particles,
remaps electron internal energy by cylindrical overlap and removes the worn
solid's sensible enthalpy explicitly. No deposition, coating, moving-grid
mechanics, sputtered-particle transport or complete-device restart is implied.
"""
from dataclasses import dataclass, replace, asdict
from pathlib import Path
import hashlib,json,platform
import numpy as np
from .constants import QE
from .mesh import CylindricalMesh
from .thermal_mesh import CylindricalWallMesh,ThermalMaterial,WallThermalModel
from .surfaces import SurfaceModel,SurfaceState
from .xenon import XenonParticles
from .open_transport import HybridElectronCurrent


def radial_overlap_fraction(old_edges_m,new_edges_m):
    """Fraction of each old annular cell inside each new annular cell.

    Matrix shape is (new radial cell, old radial cell). Angular and axial
    partitions must be unchanged. Fractions use the exact integral of r dr.
    """
    old=np.asarray(old_edges_m,float);new=np.asarray(new_edges_m,float)
    for edges in (old,new):
        if edges.ndim!=1 or len(edges)<2 or np.any(~np.isfinite(edges)) or np.any(edges<=0) or np.any(np.diff(edges)<=0):
            raise ValueError('Finite positive strictly increasing radial edges required')
    lo=np.maximum(new[:-1,None],old[None,:-1])
    hi=np.minimum(new[1:,None],old[None,1:])
    overlap=np.maximum(hi-lo,0)*(hi+lo)
    denominator=np.diff(old)*(old[1:]+old[:-1])
    fraction=overlap/denominator[None,:]
    # If the old domain is fully contained, every column is an exact partition
    # of one old inventory. Correct only floating-point summation error.
    if new[0]<=old[0] and new[-1]>=old[-1]:
        for i in range(len(old)-1):
            fraction[np.argmax(fraction[:,i]),i]+=1-fraction[:,i].sum()
    return fraction


def _radial_remap(matrix,integrated_quantity):
    return np.einsum('ji,itz->jtz',matrix,np.asarray(integrated_quantity,float))


def _temperature_from_enthalpy(material,enthalpy_J_kg):
    h=np.asarray(enthalpy_J_kg,float)
    if material.temperature_K is None:
        return material._temperature(h/material.heat_capacity_J_kg_K)
    t=np.asarray(material.temperature_K,float);cp=np.asarray(material.heat_capacity_table_J_kg_K,float)
    knots=np.r_[0.,np.cumsum(.5*(cp[1:]+cp[:-1])*np.diff(t))]
    tol=32*np.finfo(float).eps*max(knots[-1],1.)
    if np.any(h < -tol) or np.any(h>knots[-1]+tol):
        raise ValueError('Remapped enthalpy leaves thermal-property table')
    h=np.clip(h,knots[0],knots[-1])  # endpoint roundoff only, bounded above
    index=np.clip(np.searchsorted(knots,h,side='right')-1,0,len(t)-2)
    delta_h=h-knots[index];slope=np.diff(cp)[index]/np.diff(t)[index]
    # Rationalized positive root of cp*dT + .5*slope*dT^2 = delta_h.
    delta_t=2*delta_h/(cp[index]+np.sqrt(cp[index]**2+2*slope*delta_h))
    return material._temperature(t[index]+delta_t)


def _remap_wall(old_model,new_plasma_radius_m):
    old=old_model.mesh;edges=np.asarray(old.radial_edges_m,float)
    new_edges=(np.linspace(new_plasma_radius_m,edges[-1],len(edges)) if old.plasma_side=='inner'
               else np.linspace(edges[0],new_plasma_radius_m,len(edges)))
    mesh=replace(old,radial_edges_m=tuple(new_edges))
    overlap=radial_overlap_fraction(edges,new_edges)
    enthalpy=old_model.mass_kg*old_model.material.enthalpy_J_kg(old_model.temperature_K)
    mapped_h=_radial_remap(overlap,enthalpy)
    mapped_pending=_radial_remap(overlap,old_model.pending_energy_J)
    mass=old_model.material.density_kg_m3*mesh.volumes_m3
    temperature=_temperature_from_enthalpy(old_model.material,mapped_h/mass)
    new_model=WallThermalModel(mesh,old_model.material,temperature,old_model.ambient_K,
        old_model.contact_h_W_m2_K,old_model.emissivity)
    # Preserve both sub-ULP heat and the inversion's roundoff remainder.
    represented=mass*old_model.material.enthalpy_J_kg(temperature)
    new_model.pending_energy_J=mapped_pending+(mapped_h-represented)
    removed_fraction=1-overlap.sum(axis=0)
    if np.min(removed_fraction)<-64*np.finfo(float).eps:
        raise RuntimeError('Thermal remap created solid volume')
    removed_fraction=np.maximum(removed_fraction,0.)
    removed_mass=np.sum(old_model.mass_kg*removed_fraction[:,None,None],axis=0)
    removed_h=np.sum((enthalpy+old_model.pending_energy_J)*removed_fraction[:,None,None],axis=0)
    before=float(np.sum(enthalpy)+np.sum(old_model.pending_energy_J))
    after=float(np.sum(represented)+np.sum(new_model.pending_energy_J))
    return new_model,removed_mass,removed_h,after+float(removed_h.sum())-before


@dataclass
class UniformAnnulusRestart:
    mesh: CylindricalMesh
    particles: XenonParticles
    electron_energy_J_cells: np.ndarray
    surface_models: tuple
    surface_states: tuple
    wall_thermal_models: tuple
    newly_exposed_volume_m3_cells: np.ndarray
    removed_solid_mass_kg_cells: tuple
    removed_solid_enthalpy_J_cells: tuple
    metadata: dict


def uniform_annulus_restart(mesh,particles,electron_energy_J_cells,surface_models,
                            surface_states,wall_thermal_models,*,max_geometry_change_fraction=.2):
    """Apply exactly uniform recession accumulated since the prior remesh.

    Models/states must be ordered (inner wall, outer wall). Solid backing
    surfaces remain fixed. Integrated electron energy is remapped over the old
    plasma volume; the newly exposed material volume contains no added plasma
    particles or energy. Physical particle positions, velocities, charge states
    and weights are copied unchanged. New cells average old plasma and any
    newly exposed empty subvolume, as in a first-order finite-volume remap.

    Recession is reset to zero relative to each new surface-model radius.
    Cumulative sputtered mass, redeposited mass, fluence and charge are retained.
    Keep metadata.applied_recession_m if a cumulative radial displacement is
    needed. Nonzero dielectric charge requires the reported capacitor-geometry
    work to be supplied by a caller's mechanical/electromagnetic energy ledger.

    All field operators and field values must subsequently be rebuilt. Use
    rebuild_hybrid_after_uniform_restart, or instantiate the device's field
    solvers using result.mesh. Old field arrays must not be reused by index.
    This state transfer does not restore PSU/feed/RNG/external circuit state.
    Settle in-flight particle/field events and apply any externally accumulated
    surface heat to the old solid before calling this checkpoint operation.
    """
    U=np.asarray(electron_energy_J_cells,float)
    if not isinstance(mesh,CylindricalMesh) or U.shape!=mesh.shape or np.any(~np.isfinite(U)) or np.any(U<0):
        raise ValueError('Require cylindrical mesh and finite nonnegative electron cell energy')
    if len(surface_models)!=2 or len(surface_states)!=2 or len(wall_thermal_models)!=2:
        raise ValueError('Provide inner and outer surface, state and thermal models')
    if not np.isfinite(max_geometry_change_fraction) or not 0<max_geometry_change_fraction<=1:
        raise ValueError('Geometry fraction must lie in (0,1]')
    particles.moments(mesh)  # validate every physical particle lies in old domain
    rec=[];new_radii=[]
    for i,(kind,radius) in enumerate((('inner',mesh.r_inner_m),('outer',mesh.r_outer_m))):
        model,state,wall=surface_models[i],surface_states[i],wall_thermal_models[i]
        if (model.wall_kind!=kind or model.ntheta!=mesh.ntheta or model.nz!=mesh.nz or model.length_m!=mesh.length_m
                or model.radius_m!=radius or wall.mesh.plasma_radius_m!=radius or wall.mesh.surface_shape!=(mesh.ntheta,mesh.nz)
                or wall.mesh.length_m!=mesh.length_m or wall.mesh.plasma_side!=('outer' if kind=='inner' else 'inner')
                or not np.isclose(abs(wall.mesh.back_radius_m-radius),model.thickness_m,rtol=1e-13,atol=0)):
            raise ValueError('Surface/solid geometry must coincide with the cylindrical plasma boundary')
        for name in ('charge_C','recession_m','removed_mass_kg','redeposited_mass_kg','fluence_ions_m2'):
            values=np.asarray(getattr(state,name),float)
            if values.shape!=(mesh.ntheta,mesh.nz) or np.any(~np.isfinite(values)) or (name!='charge_C' and np.any(values<0)):
                raise ValueError('Invalid surface inventory or charge map')
        r=np.asarray(state.recession_m,float)
        if r.shape!=(mesh.ntheta,mesh.nz) or np.any(~np.isfinite(r)) or np.any(r<0):
            raise ValueError('Invalid recession map')
        if np.any(r!=r.flat[0]):
            raise ValueError('Nonuniform theta/z recession needs a body-fitted or cut-cell mesh; uniform restart will not average it away')
        value=float(r.flat[0])
        if value>=model.thickness_m or value>max_geometry_change_fraction*mesh.dr_m:
            raise ValueError('Uniform recession consumes wall or exceeds geometry-step fraction')
        if not np.isclose(wall.material.density_kg_m3,model.density_kg_m3,rtol=1e-13,atol=0):
            raise ValueError('Surface and thermal solid densities must agree for conservative wear')
        newradius=radius+value if kind=='outer' else radius-value
        if value>0 and newradius==radius:
            raise ValueError('Accumulated recession is below representable geometry motion; accumulate more before remeshing')
        rec.append(value);new_radii.append(newradius)
    new_mesh=replace(mesh,r_inner_m=new_radii[0],r_outer_m=new_radii[1])
    overlap=radial_overlap_fraction(mesh.r_edges_m,new_mesh.r_edges_m)
    new_U=_radial_remap(overlap,U)
    occupied_volume=_radial_remap(overlap,mesh.volumes_m3)
    vacuum=new_mesh.volumes_m3-occupied_volume
    tol=64*np.finfo(float).eps*float(new_mesh.volumes_m3.max())
    if np.min(vacuum)<-tol:raise RuntimeError('Expanded plasma remap lost physical volume')
    vacuum=np.maximum(vacuum,0.)
    new_surfaces=[];new_states=[];new_thermal=[];removed_mass=[];removed_h=[]
    thermal_residual=[];capacitor_work=[]
    for i in range(2):
        old,state=surface_models[i],surface_states[i]
        effective_recession=abs(new_radii[i]-old.radius_m)
        model=replace(old,radius_m=new_radii[i],thickness_m=old.thickness_m-effective_recession)
        nextstate=SurfaceState(state.charge_C.copy(),np.zeros_like(state.recession_m),
            state.removed_mass_kg.copy(),state.redeposited_mass_kg.copy(),state.fluence_ions_m2.copy())
        thermal,mass,h,residual=_remap_wall(wall_thermal_models[i],new_radii[i])
        capacitor_work.append(float(np.sum(.5*state.charge_C**2*(1/model.capacitance_F-1/old.capacitance_F))))
        new_surfaces.append(model);new_states.append(nextstate);new_thermal.append(thermal)
        removed_mass.append(mass);removed_h.append(h);thermal_residual.append(residual)
    copied=particles.copy();copied.moments(new_mesh)
    expected_added=np.pi*mesh.length_m*((mesh.r_inner_m-new_radii[0])*(mesh.r_inner_m+new_radii[0])
        +(new_radii[1]-mesh.r_outer_m)*(new_radii[1]+mesh.r_outer_m))
    metadata={'operation':'uniform annular recession checkpoint remap','coordinate_system':'native r theta z',
        'old_mesh':asdict(mesh),'new_mesh':asdict(new_mesh),'applied_recession_m':rec,
        'effective_geometry_recession_m':[abs(new_radii[0]-mesh.r_inner_m),abs(new_radii[1]-mesh.r_outer_m)],
        'plasma_states_may_be_nonaxisymmetric':True,'theta_z_variable_geometry_supported':False,
        'particles_moved':False,'particle_atom_residual':copied.atoms-particles.atoms,
        'particle_kinetic_energy_residual_J':copied.kinetic_energy_J-particles.kinetic_energy_J,
        'electron_energy_before_J':float(U.sum()),'electron_energy_after_J':float(new_U.sum()),
        'electron_remap_residual_J':float(new_U.sum()-U.sum()),
        'newly_exposed_initially_unpopulated_volume_m3':float(vacuum.sum()),
        'new_domain_volume_residual_m3':float(vacuum.sum()-expected_added),
        'solid_to_new_plasma_volume_residual_m3':float(sum(removed_mass[i].sum()/surface_models[i].density_kg_m3 for i in range(2))-vacuum.sum()),
        'removed_solid_mass_kg':[float(x.sum()) for x in removed_mass],
        'removed_solid_sensible_enthalpy_J':[float(x.sum()) for x in removed_h],
        'thermal_remap_residual_J':thermal_residual,'dielectric_geometry_work_required_J':capacitor_work,
        'enthalpy_reference':'same ThermalMaterial primitive before and after; table reference is first temperature knot',
        'field_state':'invalidated; rebuild all field operators and values before advancing',
        'complete_device_restart':False,'predictive_lifetime':False,
        'approximation':'piecewise-constant cylindrical overlap remap; no moving-boundary dynamics or sputter transport'}
    return UniformAnnulusRestart(new_mesh,copied,new_U,tuple(new_surfaces),tuple(new_states),tuple(new_thermal),
        vacuum,tuple(removed_mass),tuple(removed_h),metadata)


@dataclass
class RebuiltHybridFields:
    current_solver: HybridElectronCurrent
    current_result: object
    magnetic_rtheta_z_T: np.ndarray
    electron_density_m3: np.ndarray
    electron_temperature_eV: np.ndarray
    metadata: dict


def rebuild_hybrid_after_uniform_restart(restart,magnetic_field_builder,collision_frequency_s_1,
                                         anode_V,*,cathode_V=0.,electron_density_floor_m3=0.,
                                         magnetic_model_description='caller supplied current/material field builder'):
    """Recompute B, native current operators, phi and E on the changed mesh.

    magnetic_field_builder(mesh, heavy_moments) must evaluate fields using the
    new geometry; it may rebuild a separate exterior material-magnetic solve.
    collision_frequency_s_1 is either a positive scalar/array or callable
    (mesh, heavy_moments, Te). No field-energy or induction conservation is
    claimed by a quasistatic geometry restart. A nonzero density conditioning
    floor is explicit and does not add electron energy or heavy particles.
    """
    mesh=restart.mesh;moment=restart.particles.moments(mesh)
    if not np.isfinite(electron_density_floor_m3) or electron_density_floor_m3<0:
        raise ValueError('Density conditioning floor must be finite and nonnegative')
    n=np.maximum(moment['n_ion_m3'],electron_density_floor_m3)
    if np.any(n<=0):raise ValueError('Empty ion cells need an explicit quasineutral conditioning policy or different plasma closure')
    te=restart.electron_energy_J_cells/(1.5*QE*n*mesh.volumes_m3)
    B=np.asarray(magnetic_field_builder(mesh,moment),float)
    if B.shape!=mesh.shape+(3,) or np.any(~np.isfinite(B)):raise ValueError('Magnetic builder must return finite B on the new cylindrical mesh')
    nu=collision_frequency_s_1(mesh,moment,te) if callable(collision_frequency_s_1) else collision_frequency_s_1
    nu=np.broadcast_to(np.asarray(nu,float),mesh.shape)
    solver=HybridElectronCurrent(mesh)
    current=solver.solve(n,te,nu,B,moment['ion_current_A_m2'],anode_V,cathode_V)
    metadata={'fields_rebuilt':True,'coordinate_system':'native r theta z',
        'new_mesh':asdict(mesh),'magnetic_model':magnetic_model_description,
        'density_floor_cells':int(np.sum(moment['n_ion_m3']<electron_density_floor_m3)),
        'density_floor_adds_energy_or_particles':False,'current_relative_residual':current.relative_current_residual,
        'electromagnetic_energy_conserving_remap':False,'induction_during_geometry_change_included':False}
    restart.metadata['field_state']='rebuilt from new metrics and sources by rebuild_hybrid_after_uniform_restart'
    return RebuiltHybridFields(solver,current,B,n,te,metadata)


def run_uniform_restart_demo(output='outputs/uniform_wear_restart_v5'):
    """Execute an imposed, uniformly worn annulus remap and field rebuild.

    The imposed 0.2/0.4 mm recession is a remapping verification input, not
    accelerated simulated wear or a lifetime prediction. Plasma and wall
    temperatures remain nonaxisymmetric in this geometry test.
    """
    from .windings import CircularWinding,fields_from_currents
    m=CylindricalMesh(4,6,4,.03,.05,.03)
    p=m.centers.copy().reshape(-1,3);r,th,z=np.moveaxis(m.centers,-1,0)
    number=1e17*(1+.1*np.cos(th))*m.volumes_m3
    particles=XenonParticles(p,np.zeros_like(p),number.ravel(),np.ones(len(p),int))
    te=5+np.cos(th)+10*z
    U=1.5*QE*number*te
    surfaces=[];states=[];walls=[]
    for kind,radius,recession in [('inner',.03,.0002),('outer',.05,.0004)]:
        model=SurfaceModel(radius,m.length_m,m.ntheta,m.nz,kind,2100.,12.41*1.66053906660e-27,.003)
        state=SurfaceState.zeros(m.ntheta,m.nz);state.recession_m.fill(recession)
        sign=1 if kind=='outer' else -1
        newradius=radius+sign*recession
        state.removed_mass_kg[:]=2100*.5*abs(newradius**2-radius**2)*model.angular_axial_measure_m
        edges=np.linspace(radius-.003,radius,4) if kind=='inner' else np.linspace(radius,radius+.003,4)
        solid=CylindricalWallMesh(tuple(edges),m.ntheta,m.nz,m.length_m,'outer' if kind=='inner' else 'inner')
        temperature=np.broadcast_to((330+20*np.arange(3))[:,None,None]+10*np.cos(m.theta_centers_rad)[None,:,None],solid.shape)
        thermal=WallThermalModel(solid,ThermalMaterial(2100,800,15),temperature,
            ambient_K=300,contact_h_W_m2_K=100,emissivity=.8)
        surfaces.append(model);states.append(state);walls.append(thermal)
    restart=uniform_annulus_restart(m,particles,U,surfaces,states,walls)
    coils=(CircularWinding(.0625,-.02,100,wire_radius_m=.0004),
           CircularWinding(.0625,.05,-100,wire_radius_m=.0004))
    def magnetic(mesh,moments):return fields_from_currents(coils,[2.,2.],mesh.centers)[0]
    fields=rebuild_hybrid_after_uniform_restart(restart,magnetic,1e7,20.,
        magnetic_model_description='direct current-driven circular windings in vacuum; no core/self-field in this remap example')
    old_B=magnetic(m,None)
    old_current=HybridElectronCurrent(m).solve(number/m.volumes_m3,te,np.full(m.shape,1e7),old_B,
        np.zeros(m.shape+(3,)),20.)
    path=Path(output);path.mkdir(parents=True,exist_ok=True)
    arrays={'old_electron_energy_J_cells':U,'new_electron_energy_J_cells':restart.electron_energy_J_cells,
        'newly_exposed_volume_m3_cells':restart.newly_exposed_volume_m3_cells,
        'old_potential_V':old_current.potential_V,'new_potential_V':fields.current_result.potential_V,
        'old_magnetic_rtheta_z_T':old_B,'new_magnetic_rtheta_z_T':fields.magnetic_rtheta_z_T,
        'position_rtheta_z':restart.particles.position_rtheta_z,
        'velocity_rtheta_z_m_s':restart.particles.velocity_rtheta_z_m_s,
        'weights_atoms':restart.particles.weights_atoms,'charge_state':restart.particles.charge_state,
        'new_electron_temperature_eV':fields.electron_temperature_eV}
    for i in range(2):
        arrays[f'old_wall_{i}_temperature_K']=walls[i].temperature_K
        arrays[f'new_wall_{i}_temperature_K']=restart.wall_thermal_models[i].temperature_K
        arrays[f'new_wall_{i}_pending_energy_J']=restart.wall_thermal_models[i].pending_energy_J
        arrays[f'removed_wall_{i}_enthalpy_J_cells']=restart.removed_solid_enthalpy_J_cells[i]
    np.savez_compressed(path/'remap_fields.npz',**arrays)
    metadata={**restart.metadata,'field_rebuild':fields.metadata,
        'example':'imposed uniform wear geometry transfer; not time-evolved wear or operating thruster',
        'input_parameters':{'coils':[asdict(x) for x in coils],'coil_current_A':[2.,2.],
            'collision_frequency_s_1':1e7,'terminal_voltage_V':20.,'thermal_material':asdict(walls[0].material)},
        'old_anode_current_A':old_current.anode_current_A,'new_anode_current_A':fields.current_result.anode_current_A,
        'max_potential_change_V':float(np.max(np.abs(fields.current_result.potential_V-old_current.potential_V))),
        'old_B_rms_T':m.volume_weighted_l2(old_B),'new_B_rms_T':restart.mesh.volume_weighted_l2(fields.magnetic_rtheta_z_T),
        'software':{'python':platform.python_version(),'numpy':np.__version__},
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (path/'metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
    return metadata
