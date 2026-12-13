"""Verification of implemented mathematics, not validation of a real thruster."""
from __future__ import annotations
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from hallthruster import Config, run_simulation
from hallthruster.config import config_from_dict
from hallthruster.constants import XENON_ATOM_MASS_KG as MI, ELEMENTARY_CHARGE_C as QE, ELECTRON_MASS_KG as ME
from hallthruster.fields import prescribed_profiles, magnetic_peak, crossfield_mobility
from hallthruster.flow import inlet_fluxes
from hallthruster.interfaces import ElectronTransportSolver, AxisymmetricHybridPIC
from hallthruster.numerics import conservative_ionization, advect_positive, kinetic_energy, electric_kick
from hallthruster.rates import TabulatedRate
from hallthruster.thermal import run_thermal_transient


class ConservationTests(unittest.TestCase):
    def test_constant_field_acceleration_and_work_analytic(self):
        density, u0, field, dt, volume = np.array([1e17]), 350., 10000., 1e-7, 1e-6
        momentum = density*u0
        result = electric_kick(density, momentum, field, dt)
        acceleration = QE*field/MI
        self.assertAlmostEqual(float(result[0]/density[0]), u0+acceleration*dt, places=11)
        displacement = u0*dt+0.5*acceleration*dt**2
        exact_work = density[0]*volume*QE*field*displacement
        actual_work = kinetic_energy(density, result, volume)-kinetic_energy(density, momentum, volume)
        self.assertAlmostEqual(actual_work, exact_work, places=18)

    def test_closed_reaction_nuclei_and_positivity(self):
        nn = np.array([1e19, 1e18, 0.0, 1e19])
        ni = np.array([1e16, 1e19, 1e16, 0.0])
        pi = ni*1000
        nn1, ni1, _, created, _ = conservative_ionization(nn, ni, pi, 1e-13, 1e-2, 300)
        np.testing.assert_allclose(nn1+ni1, nn+ni, rtol=2e-16)
        self.assertTrue(np.all(nn1 >= 0) and np.all(ni1 >= 0))
        self.assertEqual(created[-1], 0)

    def test_ionization_momentum_and_mixing_budget(self):
        nn, ni, pi = np.array([1e19]), np.array([2e17]), np.array([2e21])
        before = kinetic_energy(ni, pi, 1.0)
        nn1, ni1, pi1, born, loss = conservative_ionization(nn, ni, pi, 1e-13, 1e-6, 350)
        np.testing.assert_allclose(pi1, pi+born*350, rtol=1e-15)
        self.assertGreater(loss[0], 0)
        expected = before + float(0.5*MI*born[0]*350**2-loss[0])
        self.assertAlmostEqual(kinetic_energy(ni1, pi1, 1.0), expected, places=9)

    def test_finite_volume_boundary_balance(self):
        nn, ni = np.array([4., 5., 6., 7.]), np.array([1., 2., 3., 4.])
        pi = ni*2
        inlet = {"neutral_number_flux_m2_s": 3., "ion_number_flux_m2_s": .5, "ion_speed_m_s": 1.}
        nn1, ni1, pi1, fn, fi, fp = advect_positive(nn, ni, pi, 1., inlet, .1, 1.)
        expected = np.sum(nn+ni)+.1*(fn[0]+fi[0]-fn[-1]-fi[-1])
        self.assertAlmostEqual(np.sum(nn1+ni1), expected, places=13)
        self.assertAlmostEqual(np.sum(pi1), np.sum(pi)+.1*(fp[0]-fp[-1]), places=13)

    def test_reject_bad_CFL(self):
        a = np.ones(4)
        inlet = {"neutral_number_flux_m2_s": 1., "ion_number_flux_m2_s": 1., "ion_speed_m_s": 1.}
        with self.assertRaises(ValueError):
            advect_positive(a, a, a, 1., inlet, 2., 1.)

    def test_run_conservation_and_positivity(self):
        c = config_from_dict({"geometry": {"cells": 24}, "run": {"duration_s": 5e-6, "output_interval_s": 1e-6}})
        result = run_simulation(c)
        self.assertLess(result.metadata["max_abs_mass_residual_relative"], 1e-12)
        self.assertLess(result.metadata["max_abs_ion_energy_residual_J"], 1e-12)
        self.assertLess(result.metadata["max_abs_ion_momentum_residual_N_s"], 1e-15)
        self.assertTrue(np.all(result.profiles["ion_density_m3"] >= 0))
        self.assertTrue(np.all(result.profiles["neutral_density_m3"] >= 0))
        self.assertFalse(result.metadata["validated_physical_prediction"])
        self.assertAlmostEqual(result.history["time_s"][-1], c.run.duration_s)

    def test_modulated_inflow_conservation(self):
        c = config_from_dict({"geometry": {"cells": 12}, "flow": {"modulation_fraction": .3, "step_time_s": 1.1e-6, "step_fraction": .5}, "run": {"duration_s": 3e-6, "output_interval_s": 1e-6}})
        result = run_simulation(c)
        self.assertLess(result.metadata["max_abs_mass_residual_relative"], 1e-12)
        self.assertGreater(result.history["mass_flow_in_kg_s"][-1], result.history["mass_flow_in_kg_s"][0])


class CouplingTests(unittest.TestCase):
    def test_fixed_mass_flow_hot_and_cold_neutrals(self):
        c = Config()
        cold, hot = inlet_fluxes(c, 0, 300), inlet_fluxes(c, 0, 1000)
        for inlet in (cold, hot):
            flux = inlet["neutral_inlet_density_m3"]*inlet["neutral_speed_m_s"]+inlet["ion_number_flux_m2_s"]
            self.assertAlmostEqual(flux*MI*c.geometry.area_m2, c.flow.mass_flow_kg_s, places=18)
        self.assertGreater(hot["neutral_speed_m_s"], cold["neutral_speed_m_s"])
        self.assertLess(hot["neutral_inlet_density_m3"], cold["neutral_inlet_density_m3"])

    def test_voltage_integral_on_several_meshes(self):
        for cells in (8, 31, 64):
            c = Config()
            c.geometry.cells = cells
            x, E, Te, shape, phi = prescribed_profiles(c)
            self.assertAlmostEqual(float(np.sum(E))*c.geometry.length_m/cells, c.plasma.discharge_voltage_V, places=10)
            self.assertAlmostEqual(phi[-1], 0, places=10)
        c = Config()
        c.plasma.field_width_fraction = 1e-10
        with self.assertRaises(ValueError):
            prescribed_profiles(c)

    def test_adiabatic_thermal_analytic_solution(self):
        c = config_from_dict({"circuit": {"mode": "current", "current_A": 2., "initial_current_A": 2., "alpha_per_K": 0.},
                              "thermal": {"wall_conductance_W_K": 0., "coil_conductance_W_K": 0., "wall_coil_conductance_W_K": 0., "wall_emissivity": 0., "coil_emissivity": 0.}})
        h = run_thermal_transient(c, 2.0, 9)
        expectedw = c.thermal.initial_wall_temperature_K+c.thermal.wall_heat_W/c.thermal.wall_capacity_J_K*2
        expectedc = c.thermal.initial_coil_temperature_K+4*c.circuit.resistance_ref_ohm/c.thermal.coil_capacity_J_K*2
        self.assertAlmostEqual(h["wall_temperature_K"][-1], expectedw, places=7)
        self.assertAlmostEqual(h["coil_temperature_K"][-1], expectedc, places=7)
        self.assertLess(max(abs(h["solid_and_circuit_energy_residual_J"])), 1e-7)

    def test_RL_analytic_current(self):
        c = Config()
        c.circuit.alpha_per_K = 0.
        c.circuit.initial_current_A = 0.
        h = run_thermal_transient(c, .02, 21)
        expected = c.circuit.voltage_V/c.circuit.resistance_ref_ohm*(1-np.exp(-h["time_s"]*c.circuit.resistance_ref_ohm/c.circuit.inductance_H))
        np.testing.assert_allclose(h["coil_current_A"], expected, rtol=2e-8, atol=1e-10)
        self.assertLess(max(abs(h["solid_and_circuit_energy_residual_J"])), 1e-5)

    def test_current_drive_voltage_adjusts_to_heating(self):
        c = config_from_dict({"circuit": {"mode": "current", "current_A": 4., "initial_current_A": 4.}, "thermal": {"coil_conductance_W_K": 0., "wall_coil_conductance_W_K": 0., "coil_emissivity": 0.}})
        h = run_thermal_transient(c, 1., 11)
        np.testing.assert_allclose(h["coil_current_A"], 4., atol=1e-12)
        self.assertGreater(h["coil_supply_voltage_V"][-1], h["coil_supply_voltage_V"][0])

    def test_saturation_proxy_and_thermal_sensitivity(self):
        c = Config()
        b2 = magnetic_peak(c, 2., 293.15)
        b200 = magnetic_peak(c, 200., 293.15)
        self.assertAlmostEqual(b2, c.magnetic.B_reference_T, places=14)
        self.assertLess(b200, 100*b2)
        self.assertLess(magnetic_peak(c, 2., 600.), b2)

    def test_mobility_unmagnetized_limit(self):
        c = Config()
        mu, nu, omega = crossfield_mobility(c, np.array([0.]), np.array([1e19]), np.array([10.]))
        self.assertAlmostEqual(mu[0], QE/(ME*nu[0]), places=12)
        with self.assertRaises(ValueError):
            crossfield_mobility(c, np.array([0.]), np.array([0.]), np.array([10.]))


class InterfaceTests(unittest.TestCase):
    def test_invalid_config(self):
        for invalid in ({"plasma": {"Typo_eV": 3}}, {"flow": {"mass_flow_kg_s": -1}},
                        {"run": {"cfl": 1.5}}, {"thermal": {"wall_emissivity": 1.1}},
                        {"circuit": {"mode": "current", "current_A": 3., "initial_current_A": 2.}}):
            with self.assertRaises((ValueError, TypeError)):
                config_from_dict(invalid)

    def test_table_rejects_wrong_energy_axis_and_extrapolation(self):
        example = Path(__file__).resolve().parents[1]/"configs"/"synthetic_rate_table_example.json"
        table = TabulatedRate(example)
        self.assertGreater(table(np.array([10.]))[0], 0)
        with self.assertRaises(ValueError):
            table(np.array([101.]))
        data = json.loads(example.read_text())
        data["metadata"]["axis"] = "mean_electron_energy_eV"
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp)/"bad.json"
            target.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                TabulatedRate(target)

    def test_unimplemented_solvers_fail_explicitly(self):
        with self.assertRaises(NotImplementedError):
            ElectronTransportSolver().solve()
        with self.assertRaises(NotImplementedError):
            AxisymmetricHybridPIC().step()


if __name__ == "__main__":
    unittest.main()
