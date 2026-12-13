import unittest
import numpy as np

from hallcyl.power import (CircuitState, PowerDrive, PowerLimitError,
                           midpoint_power_step, select_drive_voltage)


def parameters(**changes):
    values = dict(total_inductance_H=.04, resistance_ref_ohm=2.,
                  temperature_coefficient_per_K=0., reference_temperature_K=300.,
                  heat_capacity_J_K=10., ambient_temperature_K=300.)
    values.update(changes)
    return values


class SupplySelectionTests(unittest.TestCase):
    def test_power_limited_zero_current_startup_has_finite_voltage(self):
        drive = PowerDrive('power', voltage_V=100., max_voltage_V=20., max_current_A=100., power_limit_W=1.)
        voltage, info = select_drive_voltage(drive, current_response_A_per_V=.01, current_offset_A=0., previous_current_A=0.)
        self.assertAlmostEqual(voltage, 10, places=13)
        self.assertAlmostEqual(info['input_power_W'], 1, places=13)
        self.assertAlmostEqual(info['current_end_A'], .2, places=13)
        self.assertIn('positive_input_power', info['active_limits'])

    def test_endpoint_current_limit_prevents_midpoint_only_overshoot(self):
        drive = PowerDrive(voltage_V=100., max_voltage_V=100., max_current_A=1.)
        voltage, info = select_drive_voltage(drive, current_response_A_per_V=.1, current_offset_A=0., previous_current_A=0.)
        self.assertAlmostEqual(voltage, 5, places=13)
        self.assertAlmostEqual(info['current_mid_A'], .5, places=13)
        self.assertAlmostEqual(info['current_end_A'], 1, places=13)
        self.assertIn('current', info['active_limits'])

    def test_preenergized_regeneration_is_not_counted_as_positive_draw(self):
        drive = PowerDrive('power', voltage_V=-10., max_voltage_V=20., max_current_A=3., power_limit_W=0.)
        voltage, info = select_drive_voltage(drive, current_response_A_per_V=.05, current_offset_A=1.8, previous_current_A=2.)
        self.assertEqual(voltage, -10)
        self.assertAlmostEqual(info['current_mid_A'], 1.3)
        self.assertAlmostEqual(info['current_end_A'], .6)
        self.assertAlmostEqual(info['input_power_W'], -13)
        self.assertAlmostEqual(info['regenerated_power_W'], 13)

    def test_infeasible_limits_raise_instead_of_clipping_stored_current(self):
        drive = PowerDrive(voltage_V=1., max_voltage_V=1., max_current_A=2.)
        with self.assertRaisesRegex(PowerLimitError, 'No voltage'):
            select_drive_voltage(drive, current_response_A_per_V=.001, current_offset_A=10., previous_current_A=1.)
        with self.assertRaisesRegex(PowerLimitError, 'Initial current'):
            select_drive_voltage(drive, current_response_A_per_V=.01, current_offset_A=0., previous_current_A=3.)

    def test_current_controller_feedforward_and_voltage_cap(self):
        drive = PowerDrive('current', current_setpoint_A=2., max_voltage_V=20., max_current_A=5., current_controller_gain_ohm=3.)
        voltage, info = select_drive_voltage(drive, current_response_A_per_V=1/6, current_offset_A=4/3,
                                             previous_current_A=2., resistance_mid_ohm=2.)
        self.assertAlmostEqual(voltage, 4, places=13)
        self.assertAlmostEqual(info['current_end_A'], 2, places=13)
        saturated = PowerDrive('current', current_setpoint_A=5., max_voltage_V=5., max_current_A=10., current_controller_gain_ohm=4.)
        voltage, info = select_drive_voltage(saturated, current_response_A_per_V=.25, current_offset_A=0.,
                                             previous_current_A=0., resistance_mid_ohm=2.)
        self.assertEqual(voltage, 5)
        self.assertIn('voltage', info['active_limits'])
        self.assertLess(info['current_end_A'], 5)


class MidpointPowerTests(unittest.TestCase):
    def test_constant_resistance_rl_matches_analytic_midpoint_and_flux_work(self):
        state, dt, voltage, linkage = CircuitState(.3, 300.), .01, 7., .001
        drive = PowerDrive(voltage_V=voltage, max_voltage_V=20., max_current_A=10.)
        result = midpoint_power_step(state, drive, dt, delta_external_flux_Wb_turn=linkage, **parameters())
        expected = ((.04-2*dt/2)*state.current_A+voltage*dt-linkage)/(.04+2*dt/2)
        self.assertAlmostEqual(result.current_A, expected, places=13)
        self.assertAlmostEqual(result.work_to_external_flux_J, (expected+.3)*linkage/2, places=14)
        self.assertAlmostEqual(result.magnetic_energy_change_J, .5*.04*(expected**2-.3**2), places=14)
        self.assertAlmostEqual(result.thermal_energy_change_J, result.joule_energy_J, places=14)
        self.assertLess(abs(result.energy_residual_J), 2e-16)

    def test_temperature_dependent_resistance_radiation_and_conduction_balance(self):
        state = CircuitState(1., 450.)
        result = midpoint_power_step(state, PowerDrive(voltage_V=8., max_voltage_V=20., max_current_A=10.), .02,
            **parameters(total_inductance_H=.05, resistance_ref_ohm=3., temperature_coefficient_per_K=.004,
                         heat_capacity_J_K=20., thermal_conductance_W_K=.6, emissivity=.8, radiating_area_m2=.02))
        midpoint_t = (state.temperature_K+result.temperature_K)/2
        self.assertAlmostEqual(result.resistance_mid_ohm, 3*(1+.004*(midpoint_t-300)), places=12)
        self.assertLess(result.temperature_K, state.temperature_K)
        self.assertGreater(result.environment_loss_J, result.joule_energy_J)
        self.assertLess(abs(result.thermal_solve_residual_J), 2e-12)
        self.assertLess(abs(result.energy_residual_J), 2e-12)

    def test_lossless_startup_and_subset_inductance_are_counted_once(self):
        result = midpoint_power_step(CircuitState(0., 300.), PowerDrive(voltage_V=5., max_voltage_V=10., max_current_A=10.), .01,
            modeled_field_inductance_H=.012, **parameters(total_inductance_H=.02, resistance_ref_ohm=0.))
        self.assertAlmostEqual(result.current_A, 2.5, places=13)
        self.assertAlmostEqual(result.input_energy_J, .5*.02*2.5**2, places=14)
        self.assertAlmostEqual(result.modeled_field_energy_change_J/result.magnetic_energy_change_J, .6, places=14)
        self.assertAlmostEqual(result.unresolved_lumped_energy_change_J/result.magnetic_energy_change_J, .4, places=14)
        self.assertAlmostEqual(result.energy_residual_J, 0., places=14)
        with self.assertRaisesRegex(ValueError, 'must not also'):
            midpoint_power_step(CircuitState(0., 300.), PowerDrive(voltage_V=5.), .01,
                                modeled_field_inductance_H=.012, inductance_convention='unresolved_port',
                                **parameters(total_inductance_H=.02))

    def test_external_linkage_can_deliver_energy_without_a_voltage_source(self):
        result = midpoint_power_step(CircuitState(1., 300.), PowerDrive(voltage_V=0.), .01,
                                    delta_external_flux_Wb_turn=-.01,
                                    inductance_convention='unresolved_port',
                                    **parameters(total_inductance_H=.02, resistance_ref_ohm=0.))
        self.assertAlmostEqual(result.current_A, 1.5, places=13)
        self.assertEqual(result.input_energy_J, 0)
        self.assertAlmostEqual(result.work_to_external_flux_J, -.0125, places=14)
        self.assertAlmostEqual(result.magnetic_energy_change_J, .0125, places=14)
        self.assertLess(abs(result.energy_residual_J), 1e-15)

    def test_regenerative_source_and_joule_heating_have_signed_energy_ledger(self):
        result = midpoint_power_step(CircuitState(2., 300.), PowerDrive('power', voltage_V=-2., power_limit_W=0.,
                                      max_voltage_V=10., max_current_A=3.), .005,
                                     **parameters(total_inductance_H=.05, resistance_ref_ohm=1.))
        self.assertLess(result.input_energy_J, 0)
        self.assertGreater(result.regenerated_power_W, 0)
        self.assertGreater(result.joule_energy_J, 0)
        self.assertLess(result.magnetic_energy_change_J, 0)
        self.assertLess(abs(result.energy_residual_J), 2e-16)

    def test_current_and_power_caps_apply_to_actual_midpoint_response(self):
        current_limited = midpoint_power_step(CircuitState(0., 300.), PowerDrive(voltage_V=100., max_voltage_V=50., max_current_A=1.), .01,
                                               **parameters(total_inductance_H=.01, resistance_ref_ohm=0.))
        self.assertAlmostEqual(current_limited.current_A, 1., places=13)
        self.assertAlmostEqual(current_limited.voltage_V, 1., places=13)
        power_limited = midpoint_power_step(CircuitState(0., 300.), PowerDrive('power', voltage_V=1000., max_voltage_V=100.,
                                            max_current_A=20., power_limit_W=100.), .001,
                                           **parameters(total_inductance_H=.01, resistance_ref_ohm=.1))
        self.assertAlmostEqual(power_limited.input_power_W, 100., places=11)
        self.assertLessEqual(abs(power_limited.voltage_V), 100.)
        self.assertLessEqual(abs(power_limited.current_A), 20.)
        self.assertLess(abs(power_limited.energy_residual_J), 5e-15)

    def test_tiny_step_heat_is_retained_in_compensated_thermal_state(self):
        state = CircuitState(2., 300.)
        summed_heat = 0.
        for _ in range(20):
            step = midpoint_power_step(state, PowerDrive(voltage_V=2.), 1e-12,
                                       **parameters(total_inductance_H=.04, resistance_ref_ohm=1., heat_capacity_J_K=1e8))
            summed_heat += step.joule_energy_J
            state = step.state
            self.assertLess(abs(step.thermal_residual_J), 1e-25)
        self.assertEqual(state.temperature_K, 300.)
        self.assertGreater(state.thermal_roundoff_J, 0.)
        self.assertAlmostEqual(state.thermal_roundoff_J/summed_heat, 1, places=13)


if __name__ == "__main__":
    unittest.main()
