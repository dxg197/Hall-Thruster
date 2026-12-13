import unittest
import numpy as np
from hallcyl.thermal_mesh import CylindricalWallMesh,ThermalMaterial,WallThermalModel
from hallcyl.hardware import (PlenumModel,PlenumState,angular_mass_distribution,
    DischargeSupply,SupplyState,SupplyLimitError,CathodeModel,CathodeState,XENON_MASS_KG)
from hallcyl.surfaces import (dielectric_sheath_step,floating_sheath_drop_V,
    YieldTable,SurfaceAgingLaw,SurfaceState,SurfaceModel,impact_histogram,
    Smith2015HBNYield,linear_secondary_yield)
from hallcyl.constants import QE,ME


class SpatialThermalTests(unittest.TestCase):
    def mesh(self,nr=2):return CylindricalWallMesh(tuple(np.linspace(.05,.052,nr+1)),8,4,.03)
    def material(self):return ThermalMaterial(2000.,800.,3.)

    def test_uniform_insulated_heat_and_metric_conservation(self):
        mesh=self.mesh(1);model=WallThermalModel(mesh,self.material(),300.)
        energy=np.full(mesh.surface_shape,.01)
        out=model.step(.1,energy)
        expected=300+energy[None,:,:]/(model.mass_kg*800)
        np.testing.assert_allclose(out.temperature_K,expected,rtol=0,atol=1e-11)
        self.assertAlmostEqual(out.stored_energy_change_J,.32,places=12)
        self.assertLess(abs(out.energy_residual_J),1e-12)
        lap=mesh.laplacian_W_K(3.)
        np.testing.assert_allclose(lap.toarray(),lap.toarray().T,atol=1e-15)
        np.testing.assert_allclose(lap@np.ones(np.prod(mesh.shape)),0,atol=1e-13)

    def test_hotspot_conducts_without_losing_heat(self):
        mesh=self.mesh();initial=np.full(mesh.shape,300.);initial[0,0,0]=500.
        model=WallThermalModel(mesh,self.material(),initial)
        out=model.step(.05,np.zeros(mesh.surface_shape))
        self.assertLess(out.temperature_K[0,0,0],500.)
        self.assertGreater(out.temperature_K[0,1,0],300.)
        self.assertLess(abs(out.stored_energy_change_J),1e-10)
        self.assertLess(abs(out.energy_residual_J),1e-10)

    def test_nonlinear_radiation_contact_balance(self):
        mesh=self.mesh();model=WallThermalModel(mesh,self.material(),700.,ambient_K=300.,contact_h_W_m2_K=50.,emissivity=.8)
        out=model.step(.1,np.full(mesh.surface_shape,.02))
        self.assertGreater(out.radiation_energy_out_J,0)
        self.assertGreater(out.contact_energy_out_J,0)
        self.assertLess(abs(out.energy_residual_J),1e-9)
        self.assertLess(np.max(out.temperature_K),700.1)

    def test_temperature_property_table_enthalpy(self):
        m=ThermalMaterial(1000,100,1,temperature_K=(200,400,800),heat_capacity_table_J_kg_K=(100,300,500),conductivity_table_W_m_K=(1,2,4))
        self.assertAlmostEqual(float(m.enthalpy_change_J_kg(200,400)),40000.)
        self.assertAlmostEqual(float(m.enthalpy_change_J_kg(400,800)),160000.)
        with self.assertRaisesRegex(ValueError,'range'):m.cp(100.)
        mesh=self.mesh(1);model=WallThermalModel(mesh,m,300.)
        deposited=np.full(mesh.surface_shape,10.)
        out=model.step(.1,deposited)
        self.assertLess(abs(out.energy_residual_J),1e-9)
        self.assertGreater(np.min(out.temperature_K),300.)

    def test_sub_ulp_heat_is_retained(self):
        mesh=self.mesh(1);model=WallThermalModel(mesh,self.material(),300.)
        total=0.
        for _ in range(10):
            out=model.step(1e-12,np.full(mesh.surface_shape,1e-20));total+=out.stored_energy_change_J
        self.assertAlmostEqual(total/(10*32e-20),1.,places=12)
        self.assertGreater(np.sum(model.pending_energy_J),0.)

    def test_cooling_time_refinement(self):
        mesh=self.mesh(1);material=self.material();h=1000.;duration=.2
        mass=material.density_kg_m3*np.sum(mesh.volumes_m3)
        g=h*np.sum(mesh.back_area_m2)
        exact=300+100*np.exp(-g*duration/(mass*material.heat_capacity_J_kg_K))
        errors=[]
        for steps in (4,8,16):
            model=WallThermalModel(mesh,material,400.,ambient_K=300,contact_h_W_m2_K=h)
            for _ in range(steps):model.step(duration/steps,np.zeros(mesh.surface_shape))
            errors.append(abs(np.mean(model.temperature_K)-exact))
        self.assertGreater(errors[0]/errors[1],1.8)
        self.assertGreater(errors[1]/errors[2],1.9)


class HardwareTests(unittest.TestCase):
    def test_exact_isothermal_feed_inventory(self):
        model=PlenumModel(1e-5,300,1e-5,valve_time_constant_s=.01)
        state=PlenumState(1e-7,5e-6);dt=.05;a=model.outflow_rate_per_s
        result=model.step(state,dt,5e-6)
        exact=state.mass_kg*np.exp(-a*dt)+5e-6/a*(1-np.exp(-a*dt))
        self.assertAlmostEqual(result.state.mass_kg/exact,1.,places=13)
        self.assertLess(abs(result.mass_residual_kg),1e-22)
        self.assertGreater(result.mass_to_inject_kg,0)

    def test_valve_response_and_angular_mass(self):
        model=PlenumModel(1e-5,300,1e-7,valve_time_constant_s=.01)
        result=model.step(PlenumState(1e-7,0),.01,1e-5)
        self.assertAlmostEqual(result.state.valve_flow_kg_s/1e-5,1-np.exp(-1),places=14)
        masses=angular_mass_distribution(result.mass_to_inject_kg,12,.4,2)
        self.assertEqual(float(np.sum(masses)),result.mass_to_inject_kg)
        self.assertGreater(np.max(masses),np.min(masses))

    def test_empty_plenum_startup_retains_small_mass(self):
        model=PlenumModel(1e-5,300,1e-7,valve_time_constant_s=.01)
        dt=1e-10;command=1e-5
        value=model.step(PlenumState(0.,0.),dt,command)
        leading=.5*command/model.valve_time_constant_s*dt**2
        self.assertGreater(value.state.mass_kg,0.)
        self.assertLess(abs(value.state.mass_kg/leading-1),1e-8)
        self.assertLess(abs(value.input_mass_kg/leading-1),1e-8)
        self.assertGreaterEqual(value.mass_to_inject_kg,0.)

    def test_choked_flow_regime_is_explicit(self):
        model=PlenumModel(1e-5,300,1e-7,outlet_model='choked',downstream_pressure_Pa=1e6)
        with self.assertRaisesRegex(ValueError,'choked'):model.step(PlenumState(1e-7),.01,0)

    def test_capacitor_load_energy_exact(self):
        model=DischargeSupply(voltage_setpoint_V=0.,output_capacitance_F=.001)
        out=model.step(SupplyState(100.,0),1e-4,1.)
        self.assertAlmostEqual(out.state.voltage_V,99.9,places=11)
        self.assertAlmostEqual(out.source_current_A,0.)
        self.assertLess(abs(out.energy_residual_J),1e-12)

    def test_power_limit_and_returned_energy_dump(self):
        model=DischargeSupply(voltage_setpoint_V=300,max_voltage_V=310,max_input_power_W=30,
                              max_current_A=10,controller_conductance_A_V=1,output_capacitance_F=1e-6)
        out=model.step(SupplyState(100,10),1e-6,.1)
        self.assertLessEqual(out.input_energy_J/1e-6,30*(1+1e-12))
        self.assertTrue(out.power_limited)
        returned=model.step(SupplyState(310,0),1e-4,-1.)
        self.assertTrue(returned.voltage_clamped)
        self.assertGreater(returned.dump_energy_J,0)
        self.assertLess(abs(returned.energy_residual_J),1e-12)

    def test_unavailable_load_energy_rejected(self):
        model=DischargeSupply(voltage_setpoint_V=0,output_capacitance_F=1e-9)
        with self.assertRaises(SupplyLimitError):model.step(SupplyState(1,0),.1,1.)

    def test_controller_has_finite_bandwidth(self):
        slow=DischargeSupply(controller_time_constant_s=1.)
        fast=DischargeSupply(controller_time_constant_s=1e-6)
        a=slow.step(SupplyState(100),1e-6,0)
        b=fast.step(SupplyState(100),1e-6,0)
        self.assertGreater(b.source_current_A,a.source_current_A*1000)

    def test_cathode_emission_capacity_and_energy(self):
        model=CathodeModel(1e-5,2.,1.2e6,1.,.01,max_heater_power_W=20)
        out=model.step(CathodeState(1600),.01,100.,heater_power_W=50.,keeper_current_A=1.)
        self.assertLess(out.emitted_current_A,100)
        self.assertGreater(out.unmet_current_A,0)
        self.assertAlmostEqual(out.heater_energy_J,.2)
        self.assertLess(abs(out.energy_residual_J),1e-9)


class SurfaceTests(unittest.TestCase):
    def table(self):return YieldTable((0.,100.,200.),(0.,90.),((0.,0.),(.1,.2),(.2,.4)),
        'synthetic linear verification fixture','synthetic://unit-test',False)
    def model(self,kind='outer'):
        return SurfaceModel(.05,.03,8,4,kind,2000.,2e-26,.002,
                            binding_energy_eV=2.,sputtered_energy_eV=3.,sputter_yield=self.table())

    def test_floating_sheath_is_charge_equilibrium(self):
        te=10.;ne=1e17;area=1e-5;phi=100.;gamma=.2;c=1e-11
        drop=float(floating_sheath_drop_V(te,XENON_MASS_KG,gamma))
        ion=QE*ne*area*np.sqrt(QE*te/XENON_MASS_KG)
        charge=c*(phi-drop)
        out=dielectric_sheath_step(np.array([charge]),c,area,ne,te,phi,ion,1e-6,secondary_yield=gamma)
        self.assertLess(abs(out.net_wall_current_A[0]),1e-14)
        self.assertLess(abs(out.charge_C[0]-charge),1e-22)
        self.assertLess(out.max_charge_residual_C,1e-22)

    def test_charge_midpoint_and_backward_euler_energy(self):
        for method in ('midpoint','backward_euler'):
            out=dielectric_sheath_step(np.zeros((2,)),1e-9,1e-5,0.,10.,0.,.01,1e-6,time_centering=method)
            np.testing.assert_allclose(out.charge_C,1e-8,rtol=1e-13)
            np.testing.assert_allclose(out.wall_charge_work_J-out.backing_electrode_work_J,
                out.capacitor_energy_change_J+out.numerical_dissipation_J,rtol=1e-13)
            self.assertTrue(np.all(out.numerical_dissipation_J>=0))
        with self.assertRaisesRegex(ValueError,'SCL'):
            dielectric_sheath_step(0,1e-9,1e-5,1e17,10.,0.,.01,1e-6,secondary_yield=1.)

    def test_yield_interpolation_range_and_calibration(self):
        t=self.table();self.assertAlmostEqual(float(t.evaluate(50.,np.pi/4)),.075)
        with self.assertRaisesRegex(ValueError,'calibrated'):t.evaluate(50,0,require_calibrated=True)
        with self.assertRaisesRegex(ValueError,'extrapolation'):t.evaluate(250,0)

    def test_cylindrical_recession_mass_energy_and_redeposit(self):
        for kind in ('inner','outer'):
            model=self.model(kind);state=SurfaceState.zeros(8,4)
            count=1e16;energy=100.;yield_= .1
            out=model.apply_impacts(state,[0],[0],[count],[energy],[0.],radial_cell_width_m=.001)
            dm=count*yield_*model.target_atom_mass_kg
            self.assertAlmostEqual(out.sputtered_mass_kg[0,0]/dm,1.,places=14)
            sign=1 if kind=='outer' else -1
            expected=np.sqrt(.05**2+sign*2*dm/(2000*model.angular_axial_measure_m))
            self.assertAlmostEqual(out.new_radius_m[0,0],expected,places=14)
            self.assertLess(abs(out.energy_residual_J),1e-13)
            redep=np.zeros((8,4));redep[0,0]=dm/2
            restored=model.apply_impacts(out.state,[],[],[],[],[],redeposited_mass_kg=redep,radial_cell_width_m=.001)
            rec=restored.state.recession_m[0,0]
            volume=rec*(.05+sign*.5*rec)*model.angular_axial_measure_m
            self.assertAlmostEqual(volume*2000/(dm/2),1.,places=12)

    def test_geometry_and_energy_gates(self):
        m=self.model();state=SurfaceState.zeros(8,4)
        with self.assertRaisesRegex(ValueError,'fraction|thickness'):
            m.apply_impacts(state,[0],[0],[1e22],[100],[0],radial_cell_width_m=1e-6)
        with self.assertRaisesRegex(ValueError,'calibrated'):
            m.apply_impacts(state,[0],[0],[1e16],[100],[0],require_calibrated=True)
        with self.assertRaisesRegex(ValueError,'exceeds'):
            m.apply_impacts(state,[],[],[],[],[],emitted_electron_energy_J=np.ones((8,4)))

    def test_unresolved_sheath_changes_impact_and_is_counted_once(self):
        model=self.model();state=SurfaceState.zeros(8,4);count=1e16
        sheath=np.zeros((8,4));sheath[0,0]=count*50*QE
        out=model.apply_impacts(state,[0],[0],[count],[50.],[0.],unresolved_sheath_work_J=sheath)
        self.assertAlmostEqual(float(out.material_impact_energy_eV[0]),100.)
        self.assertAlmostEqual(float(out.sputtered_atoms[0,0]/count),.1)
        self.assertAlmostEqual(out.deposited_heat_J[0,0]/(count*QE),99.5)
        self.assertLess(abs(out.energy_residual_J),1e-14)

    def test_histogram_and_fluence_aging(self):
        histogram,_,_=impact_histogram([2,3],[50,150],[.1,.4],[0,100,200],[0,.2,.6])
        self.assertEqual(np.sum(histogram),5.)
        aging=SurfaceAgingLaw((0.,1e20),(1.,2.),(1.,.5),'synthetic verification')
        sputter,see=aging.factors(5e19)
        self.assertAlmostEqual(float(sputter),1.5)
        self.assertAlmostEqual(float(see),.75)

    def test_published_reference_yield_is_not_synthetic_or_calibrated(self):
        fit=Smith2015HBNYield('a')
        self.assertEqual(float(fit.evaluate(30.,0)),0.)
        expected=.4*(1-(36/100)**(2/3))*(1-36/100)**2
        self.assertAlmostEqual(float(fit.evaluate(100.,0)),expected,places=15)
        self.assertGreater(float(fit.evaluate(100.,np.pi/3)),expected)
        self.assertLess(float(fit.evaluate(100.,np.pi/2)),1e-100)
        with self.assertRaisesRegex(ValueError,'calibrated'):fit.evaluate(100,0,require_calibrated=True)
        self.assertAlmostEqual(float(linear_secondary_yield(25.55)),.5)


if __name__=='__main__':unittest.main()
