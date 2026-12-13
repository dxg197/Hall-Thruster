import unittest
from types import SimpleNamespace
import numpy as np
from hallcyl.device import thrust_diagnostics
from hallcyl.particles import XENON_MASS_KG


class ThrustDiagnosticTests(unittest.TestCase):
    def history(self, steps=10, dt=1e-9, out=2e-3, inject=5e-4, store=1e-3, pressure=3e-4):
        t = np.arange(steps+1)*dt
        return {'exhaust_ion_axial_momentum_Ns': out*t, 'exhaust_neutral_axial_momentum_Ns': 0*t,
                'injected_axial_momentum_Ns': inject*t, 'channel_heavy_axial_momentum_Ns': store*t,
                'anode_heavy_axial_momentum_Ns': 0*t, 'exit_electron_pressure_force_N': np.full(steps+1, pressure),
                'injected_atoms': 5e-6*t/XENON_MASS_KG, 'terminal_power_W': np.full(steps+1, 400.)}, dt

    def test_control_volume_balance_recovers_constant_force(self):
        h, dt = self.history()
        d = thrust_diagnostics(h, SimpleNamespace(), dt)
        expected = 2e-3+1e-3+3e-4          # injector reaction is part of the device (not subtracted)
        self.assertAlmostEqual(d['second_half_mean_thrust_N'], expected, places=12)
        np.testing.assert_allclose(d['thrust_step_N'][1:], expected, rtol=1e-12)
        self.assertAlmostEqual(sum(d['components_N'].values()), expected, places=12)
        self.assertAlmostEqual(d['channel_force_on_gas_N'], expected-5e-4, places=12)
        self.assertAlmostEqual(d['injected_gas_momentum_flux_N'], 5e-4, places=12)
        self.assertAlmostEqual(d['anode_mass_flow_kg_s'], 5e-6, places=15)
        self.assertAlmostEqual(d['specific_impulse_s'], expected/(5e-6*9.80665), places=9)
        self.assertAlmostEqual(d['thrust_to_power_mN_per_kW'], 1e6*expected/400., places=9)
        # Running Isp (cumulative impulse / cumulative injected weight) equals the steady value at every step.
        self.assertEqual(d['specific_impulse_running_s'][0], 0.)
        np.testing.assert_allclose(d['specific_impulse_running_s'][1:], expected/(5e-6*9.80665), rtol=1e-9)

    def test_steady_state_has_no_inventory_term(self):
        h, dt = self.history(store=0.)
        d = thrust_diagnostics(h, SimpleNamespace(), dt)
        self.assertEqual(d['components_N']['channel_momentum_change'], 0.)
        self.assertAlmostEqual(d['second_half_mean_thrust_N'], 2e-3+3e-4, places=12)


if __name__ == '__main__':
    unittest.main()
