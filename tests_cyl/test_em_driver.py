"""Coupled field/particle/circuit acceptance tests, not a device validation."""
import tempfile
from pathlib import Path
import json
import unittest
import numpy as np
from hallcyl.em_simulation import (CylEMConfig, run_em_reference, write_em_results,
                                  closed_winding_port)
from hallcyl.electromagnetics import CylindricalDEC


class CoupledEMDriverTests(unittest.TestCase):
    def test_moving_charges_induction_reciprocal_port_and_full_energy(self):
        result = run_em_reference(CylEMConfig(steps=4))
        m, h = result.metadata, result.history
        self.assertTrue(m['plasma_magnetic_feedback'])
        self.assertTrue(m['inductive_electric_field'])
        self.assertTrue(m['reciprocal_coil_back_emf'])
        self.assertGreater(np.max(h['plasma_B_rms_T']), 0)
        self.assertGreater(np.max(h['nonaxisymmetric_plasma_B_rms_T']), 0)
        self.assertGreater(np.max(np.abs(h['plasma_loop_emf_V'])), 0)
        self.assertGreater(np.max(h['coil_B_rms_T']), 0)
        self.assertLess(m['max_abs_relative_global_energy_residual'], 1e-8)
        self.assertLess(m['max_relative_gauss_residual'], 2e-12)
        self.assertLess(m['max_relative_magnetic_flux_divergence'], 2e-12)
        self.assertLess(m['max_source_decomposition_relative_error'], 2e-12)
        self.assertLessEqual(m['max_nonlinear_relative_residual'], m['config']['nonlinear_rtol'])
        self.assertLessEqual(np.max(np.abs(h['coil_voltage_V'])), 24*(1+1e-12))
        self.assertLessEqual(np.max(np.abs(h['coil_current_A'])), 2*(1+1e-12))
        self.assertLessEqual(np.max(h['coil_input_power_W']), 20*(1+1e-12))
        with tempfile.TemporaryDirectory() as folder:
            write_em_results(result, folder)
            saved = json.loads((Path(folder)/'metadata.json').read_text())
            self.assertEqual(saved['coordinate_system'], 'cylindrical_r_theta_z')
            with np.load(Path(folder)/'result.npz') as arrays:
                self.assertEqual(arrays['cell_magnetic_rtheta_z_T'].shape, (4,12,4,3))
                self.assertIn('history__source_work_J', arrays)

    def test_zero_current_and_zero_voltage_create_no_magnetic_field(self):
        cfg = CylEMConfig(steps=2, electron_azimuthal_speed_m_s=0.0, supply_voltage_V=0.0)
        result = run_em_reference(cfg)
        np.testing.assert_array_equal(result.magnetic_face_Wb, 0)
        np.testing.assert_array_equal(result.electric_edge_V, 0)
        np.testing.assert_array_equal(result.history['coil_current_A'], 0)
        np.testing.assert_array_equal(result.history['coil_thermal_energy_change_J'], 0)

    def test_failed_orbit_solve_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'iteration failed'):
            run_em_reference(CylEMConfig(steps=1, nonlinear_max_iterations=1))

    def test_closed_port_and_accuracy_guards(self):
        cfg = CylEMConfig()
        dec = CylindricalDEC(cfg.mesh)
        source = closed_winding_port(dec, 1, 2, 40)
        np.testing.assert_array_equal(dec.G.T@source, 0)
        with self.assertRaises(ValueError):
            closed_winding_port(dec, 0, 2, 40)
        with self.assertRaisesRegex(ValueError, 'wave accuracy'):
            run_em_reference(CylEMConfig(steps=1, dt_s=1e-9))
        with self.assertRaisesRegex(ValueError, 'winding-lead'):
            run_em_reference(CylEMConfig(steps=1, dt_s=5e-12))


if __name__ == '__main__':
    unittest.main()
