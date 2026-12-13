"""Independent coupled boundary-energy and uniform-geometry conservation gates."""
import unittest
from dataclasses import replace
import numpy as np
from hallcyl.constants import QE,ME
from hallcyl.mesh import CylindricalMesh
from hallcyl.xenon import XenonParticles
from hallcyl.open_transport import HybridElectronCurrent,advance_electron_energy
from hallcyl.surfaces import SurfaceModel,SurfaceState
from hallcyl.thermal_mesh import CylindricalWallMesh,ThermalMaterial,WallThermalModel
from hallcyl.boundary_energy import floating_wall_coefficients
from hallcyl.geometry_restart import (uniform_annulus_restart,radial_overlap_fraction,
    rebuild_hybrid_after_uniform_restart)


class FloatingWallEnergyTests(unittest.TestCase):
    def test_electron_sheath_material_exchange_identity(self):
        ii=np.array([0.,.001,.003]);ne=1e17;oldT=8.;area=1e-4;gamma=.4;tsec=1.2;dt=3e-8
        closure=floating_wall_coefficients(ii,ne,oldT,area,secondary_yield=gamma,secondary_temperature_eV=tsec)
        acceptedT=np.array([8.,6.,10.]);x=closure.evaluate(acceptedT,dt)
        np.testing.assert_array_equal(closure.active,[False,True,True])
        np.testing.assert_allclose(x.incident_electron_count-x.emitted_electron_count,x.ion_count,rtol=2e-16)
        sat=QE*ne*area*np.sqrt(QE*oldT/(2*np.pi*ME))
        expected=np.log((1-gamma)*sat/ii[1:])*acceptedT[1:]
        np.testing.assert_allclose(x.sheath_drop_V[1:],expected,rtol=1e-15)
        np.testing.assert_allclose(x.electron_energy_out_J,x.ion_sheath_work_J+
            x.incident_electron_material_energy_J-x.emitted_electron_energy_J,rtol=1e-15,atol=1e-25)
        self.assertLess(abs(x.exchange_residual_J),1e-24)
        self.assertEqual(x.electron_energy_out_J[0],0.)

    def test_unphysical_yield_and_event_saturation_rejected(self):
        with self.assertRaisesRegex(ValueError,'SCL'):
            floating_wall_coefficients(.001,1e17,8.,1e-4,secondary_yield=1.)
        with self.assertRaisesRegex(ValueError,'sampling'):
            floating_wall_coefficients(1e5,1e17,8.,1e-4)

    def test_actual_electron_operator_and_surface_share_exchange(self):
        m=CylindricalMesh(2,4,3,.03,.05,.03);solver=HybridElectronCurrent(m);f=solver.faces
        n=np.full(m.shape,1e17);T=np.full(m.shape,8.);nu=np.full(m.shape,1e7)
        ion=f.split(np.zeros(f.nfaces));ii=np.full((m.ntheta,m.nz),1e-4);ion['r'][0]=-ii
        cur=solver.solve(n,T,nu,np.zeros(m.shape+(3,)),np.zeros(m.shape+(3,)),0.,ion_face_current_A=ion)
        wall=SurfaceModel(.03,.03,m.ntheta,m.nz,'inner',2100.,12.41*1.66053906660e-27,.003)
        closure=floating_wall_coefficients(ii,n[0],T[0],wall.area_m2,secondary_yield=.3,secondary_temperature_eV=2.)
        coeff=f.split(np.zeros(f.nfaces));const=f.split(np.zeros(f.nfaces))
        coeff['r'][0]=closure.coefficient_W_eV;const['r'][0]=closure.constant_W
        dt=1e-8;U=1.5*QE*n*T*m.volumes_m3
        energy=advance_electron_energy(f,U,n,T,cur,dt,boundary_temperature_eV=8.,
            radial_energy_coefficient_W_eV=coeff,radial_energy_constant_W=const)
        exchange=closure.evaluate(energy.temperature_eV[0],dt)
        self.assertAlmostEqual(energy.boundary_energy_J['radial'],exchange.electron_energy_out_J.sum(),delta=1e-23)
        it,iz=np.indices(ii.shape);count=exchange.ion_count.ravel();kinetic=np.full_like(count,20.)
        recombination=exchange.ion_count*QE*12.1298
        impact=wall.apply_impacts(SurfaceState.zeros(m.ntheta,m.nz),it.ravel(),iz.ravel(),count,
            kinetic,np.full_like(count,.4),unresolved_sheath_work_J=exchange.ion_sheath_work_J,
            electron_heat_in_J=exchange.incident_electron_material_energy_J+recombination,
            emitted_electron_energy_J=exchange.emitted_electron_energy_J)
        expected=float(np.sum(count*kinetic*QE)+recombination.sum()+energy.boundary_energy_J['radial'])
        self.assertAlmostEqual(impact.deposited_heat_J.sum(),expected,delta=1e-23)
        self.assertLess(abs(energy.residual_J),128*np.finfo(float).eps*U.sum())


def fixture(material=None,temperature=None):
    m=CylindricalMesh(4,6,4,.03,.05,.03)
    p=m.centers.reshape(-1,3).copy();theta=m.centers[...,1]
    count=1e17*(1+.2*np.cos(theta))*m.volumes_m3
    velocity=np.zeros_like(p);velocity[:,2]=1000.
    particles=XenonParticles(p,velocity,count.ravel(),np.ones(len(p),int))
    U=1.5*QE*count*(5+.5*np.cos(theta))
    surfaces=[];states=[];walls=[]
    for kind,radius,wear in [('inner',.03,.0002),('outer',.05,.0004)]:
        surface=SurfaceModel(radius,.03,m.ntheta,m.nz,kind,2100.,12.41*1.66053906660e-27,.003)
        state=SurfaceState.zeros(m.ntheta,m.nz);state.recession_m.fill(wear)
        state.fluence_ions_m2.fill(1e18);state.removed_mass_kg.fill(1e-7)
        edges=np.linspace(radius-.003,radius,4) if kind=='inner' else np.linspace(radius,radius+.003,4)
        mesh=CylindricalWallMesh(tuple(edges),m.ntheta,m.nz,m.length_m,'outer' if kind=='inner' else 'inner')
        thermal=WallThermalModel(mesh,material or ThermalMaterial(2100,800,15),350. if temperature is None else temperature)
        surfaces.append(surface);states.append(state);walls.append(thermal)
    return m,particles,U,surfaces,states,walls


class UniformGeometryTests(unittest.TestCase):
    def test_overlap_uses_annular_volume(self):
        fraction=radial_overlap_fraction([1.,2.,3.],[.5,1.5,2.5,3.5])
        np.testing.assert_allclose(fraction,np.array([[1.25/3,0],[1.75/3,2.25/5],[0,2.75/5]]),rtol=1e-15)
        np.testing.assert_allclose(fraction.sum(axis=0),1.,rtol=0,atol=2e-16)

    def test_particles_electron_energy_solid_mass_and_enthalpy(self):
        args=fixture();m,p,U,models,states,walls=args
        r=uniform_annulus_restart(*args)
        self.assertEqual(r.mesh.r_inner_m,.0298);self.assertEqual(r.mesh.r_outer_m,.0504)
        for name in ('position_rtheta_z','velocity_rtheta_z_m_s','weights_atoms','charge_state'):
            np.testing.assert_array_equal(getattr(r.particles,name),getattr(p,name))
            self.assertIsNot(getattr(r.particles,name),getattr(p,name))
        self.assertAlmostEqual(r.electron_energy_J_cells.sum(),U.sum(),delta=1e-18)
        added=np.pi*.03*((.03**2-.0298**2)+(.0504**2-.05**2))
        self.assertAlmostEqual(r.newly_exposed_volume_m3_cells.sum(),added,delta=2e-20)
        for i,(radius,newradius) in enumerate(((.03,.0298),(.05,.0504))):
            mass=2100*np.pi*.03*abs(radius**2-newradius**2)
            self.assertAlmostEqual(r.removed_solid_mass_kg_cells[i].sum(),mass,
                delta=64*np.finfo(float).eps*walls[i].mass_kg.sum())
            self.assertAlmostEqual(r.removed_solid_enthalpy_J_cells[i].sum(),mass*800*350,delta=1e-11)
            np.testing.assert_allclose(r.wall_thermal_models[i].temperature_K,350.,rtol=64*np.finfo(float).eps)
            np.testing.assert_array_equal(r.surface_states[i].recession_m,0.)
            np.testing.assert_array_equal(r.surface_states[i].removed_mass_kg,states[i].removed_mass_kg)
            np.testing.assert_array_equal(r.surface_states[i].fluence_ions_m2,states[i].fluence_ions_m2)
        self.assertLess(max(abs(x) for x in r.metadata['thermal_remap_residual_J']),2e-11)
        self.assertLess(abs(r.metadata['solid_to_new_plasma_volume_residual_m3']),1e-19)

    def test_tabulated_enthalpy_nonuniform_thermal_state(self):
        material=ThermalMaterial(2100,800,15,temperature_K=(300.,400.,600.),
            heat_capacity_table_J_kg_K=(700.,900.,1100.),conductivity_table_W_m_K=(12.,14.,17.))
        temperature=np.broadcast_to(np.array([330.,430.,520.])[:,None,None],(3,6,4)).copy()
        temperature+=7*np.cos(np.arange(6)*2*np.pi/6)[None,:,None]
        args=fixture(material,temperature);args[-1][0].pending_energy_J.fill(1e-15)
        before=[float(np.sum(w.mass_kg*material.enthalpy_J_kg(w.temperature_K)+w.pending_energy_J)) for w in args[-1]]
        r=uniform_annulus_restart(*args)
        for i,w in enumerate(r.wall_thermal_models):
            after=float(np.sum(w.mass_kg*material.enthalpy_J_kg(w.temperature_K)+w.pending_energy_J))
            self.assertAlmostEqual(after+r.removed_solid_enthalpy_J_cells[i].sum(),before[i],delta=2e-11)
            self.assertGreater(np.ptp(w.temperature_K),10.)
            self.assertTrue(np.all(w.temperature_K>=temperature.min()-1e-10))
            self.assertTrue(np.all(w.temperature_K<=temperature.max()+1e-10))

    def test_nonuniform_and_consumed_geometry_rejected(self):
        args=fixture();args[4][0].recession_m[1,2]+=1e-15
        with self.assertRaisesRegex(ValueError,'Nonuniform'):
            uniform_annulus_restart(*args)
        args=fixture();args[4][1].recession_m.fill(.003)
        with self.assertRaisesRegex(ValueError,'consumes'):
            uniform_annulus_restart(*args)
        args=fixture();args[4][1].recession_m.fill(.002)
        with self.assertRaisesRegex(ValueError,'fraction'):
            uniform_annulus_restart(*args)

    def test_capacitor_geometry_work_is_explicit(self):
        args=fixture();args[4][0].charge_C.fill(1e-9)
        r=uniform_annulus_restart(*args)
        expected=float(np.sum(.5*args[4][0].charge_C**2*(1/r.surface_models[0].capacitance_F-1/args[3][0].capacitance_F)))
        self.assertLess(expected,0.)
        self.assertAlmostEqual(r.metadata['dielectric_geometry_work_required_J'][0],expected,delta=1e-22)
        np.testing.assert_array_equal(r.surface_states[0].charge_C,args[4][0].charge_C)

    def test_fields_are_rebuilt_on_new_geometry(self):
        r=uniform_annulus_restart(*fixture());seen=[]
        def builder(mesh,moments):
            seen.append((mesh.r_inner_m,mesh.r_outer_m));B=np.zeros(mesh.shape+(3,));B[...,0]=.01;return B
        fields=rebuild_hybrid_after_uniform_restart(r,builder,1e7,20.)
        self.assertEqual(seen,[(.0298,.0504)])
        self.assertIs(fields.current_solver.mesh,r.mesh)
        self.assertLess(fields.current_result.relative_current_residual,1e-10)
        self.assertTrue(np.all(np.isfinite(fields.current_result.potential_V)))
        self.assertIn('rebuilt',r.metadata['field_state'])

    def test_inconsistent_solid_geometry_rejected(self):
        args=fixture();args[3][0]=replace(args[3][0],thickness_m=.002)
        with self.assertRaisesRegex(ValueError,'coincide'):
            uniform_annulus_restart(*args)


if __name__=='__main__':unittest.main()
