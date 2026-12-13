"""Integrated budgets and a closed-form plasma/capacitor coupling check."""
import unittest
from types import SimpleNamespace
import numpy as np
from hallcyl.device import DeviceConfig,run_device,coupled_supply_current
from hallcyl.hardware import DischargeSupply,SupplyState


class SupplyCouplingTests(unittest.TestCase):
    def test_resistive_capacitor_decay_and_work_share_midpoint(self):
        C=1e-5;G=.25;dt=1e-6;old=100.
        supply=DischargeSupply(old,120.,30.,0.,C)
        cur,step,n,error=coupled_supply_current(supply,SupplyState(old,0.),dt,
            lambda v:SimpleNamespace(anode_current_A=G*v,terminal_power_W=G*v*v))
        x=G*dt/C
        expected=old*(1-x/2)/(1+x/2)
        self.assertAlmostEqual(step.state.voltage_V,expected,places=9)
        self.assertLess(abs(step.load_energy_J-cur.terminal_power_W*dt),1e-13)
        self.assertLess(abs(step.capacitor_energy_change_J+step.load_energy_J),1e-13)
        self.assertLess(error,2e-9)
        self.assertGreater(n,1)

    def test_uncalibrated_prediction_request_rejected(self):
        with self.assertRaisesRegex(ValueError,'uncalibrated'):
            DeviceConfig(require_calibrated=True).validate()


class IntegratedDeviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result=run_device(DeviceConfig(nr=2,ntheta=4,nz=4,steps=8,
            dt_s=1e-9,coil_geometry='mean_path',coil_axial_position_m=.012,
            neutral_particles_per_cell=64,ion_particles_per_cell=64,
            magnetic_refresh_every=4,thermal_update_every=4,cex_every=4))

    def test_open_species_and_electrical_budgets(self):
        md=self.result['metadata'];h=self.result['history'];x=md['maxima']
        self.assertLess(md['relative_atom_balance_residual'],2e-13)
        self.assertLess(x['ion_continuity_C'],1e-18)
        self.assertLess(x['electron_current_relative'],1e-8)
        self.assertGreater(md['injected_atoms'],0.)
        self.assertLess(abs(md['supply_partition_work_defect_J']),1e-12)
        self.assertEqual(x['cathode_unmet_A'],0.)
        self.assertEqual(x['density_floor_cells'],0)
        self.assertTrue(np.all(h['electron_temperature_min_eV']>0))

    def test_full_energy_defect_is_accounted_for_not_hidden(self):
        md=self.result['metadata']
        scale=max(md['initial_electron_energy_J'],abs(md['totals']['terminal_work_J']))
        self.assertLess(abs(md['plasma_material_residual_minus_ion_work_defect_J'])/scale,1e-10)
        self.assertLess(abs(md['totals']['wall_exchange_residual_J'])/scale,1e-12)
        self.assertFalse(md['predictive_validation'])
        self.assertFalse(md['full_Maxwell'])

    def test_native_three_dimensional_feedback_is_present(self):
        md=self.result['metadata'];h=self.result['history']
        self.assertFalse(md['axisymmetric'])
        self.assertGreater(h['magnetic_angular_variation_rms_T'][-1],0.)
        self.assertGreater(md['magnetic']['plasma_source_B_rms_T'],0.)
        self.assertGreater(np.max(np.std(self.result['neutral_density_m3'],axis=1)),0.)
        self.assertEqual(self.result['magnetic_rtheta_z_T'].shape,(2,4,4,3))


if __name__=='__main__':unittest.main()
