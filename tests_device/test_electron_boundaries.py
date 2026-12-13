"""Closed-form checks for independent electron thermal terminal closures."""
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy import sparse
from scipy.sparse.linalg import spsolve

from hallcyl.constants import QE
from hallcyl.electron_boundaries import (
    ElectronTerminalBoundary, ElectronEnergyBoundaries,
    bind_electron_energy_boundaries, terminal_energy_ledger,
)
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import OpenCylindricalFaces, advance_electron_energy


class ElectronBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.mesh = CylindricalMesh(2, 4, 5, .03, .05, .03)
        self.faces = OpenCylindricalFaces(self.mesh)

    def policy(self, anode=3., cathode=7., mode='fixed_temperature'):
        return ElectronEnergyBoundaries(
            ElectronTerminalBoundary(anode, conduction=mode),
            ElectronTerminalBoundary(cathode, conduction=mode),
        )

    def fake_current(self, axial_current_density_A_m2=0., conductivity_S_m=0.):
        f = self.faces
        current = np.where(f.axis == 2, axial_current_density_A_m2 * f.area, 0.)
        sigma = np.broadcast_to(np.eye(3) * conductivity_S_m, (f.nfaces, 3, 3)).copy()
        return SimpleNamespace(electron_face_current_A=f.split(current),
                               face_conductivity_S_m=sigma,
                               cell_electron_power_W=np.zeros(self.mesh.shape))

    def advance(self, policy, *, current_density=0., conductivity=0., temperature=8.,
                dt=1e-7, conduction_scale=1.):
        temperature = np.broadcast_to(temperature, self.mesh.shape).copy()
        n = np.full(self.mesh.shape, 1e17)
        U = 1.5 * QE * n * self.mesh.volumes_m3 * temperature
        current = self.fake_current(current_density, conductivity)
        result = advance_electron_energy(self.faces, U, n, temperature, current, dt,
            electron_boundaries=policy, conduction_scale=conduction_scale)
        return result, U

    def test_temperature_units_are_explicit_positive_finite_scalars(self):
        for value in (0., -1., np.nan, np.inf, -np.inf, True, '2 eV', [2.]):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ElectronTerminalBoundary(value)
                with self.assertRaises(ValueError):
                    ElectronTerminalBoundary(2., conduction_temperature_eV=value)
        self.assertEqual(ElectronTerminalBoundary(np.float64(2.)).inflow_temperature_eV, 2.)

    def test_unknown_and_contradictory_policies_are_rejected(self):
        with self.assertRaises(ValueError):
            ElectronTerminalBoundary(2., conduction='outflow')
        with self.assertRaises(ValueError):
            ElectronTerminalBoundary(2., conduction='zero_flux', conduction_temperature_eV=2.)
        with self.assertRaises(TypeError):
            ElectronEnergyBoundaries(2., ElectronTerminalBoundary(2.))
        with self.assertRaises(TypeError):
            bind_electron_energy_boundaries(self.faces, {'anode': 2., 'cathode': 2.})

    def test_legacy_policy_reproduces_original_two_eV_face_data(self):
        f = self.faces
        bound = bind_electron_energy_boundaries(f, ElectronEnergyBoundaries.legacy_fixed_temperature())
        assert_allclose(bound.temperature_gradient_offset_eV_m, f.boundary_gradient(2., 2.))
        assert_allclose(bound.conduction_multiplier, 1.)
        assert_allclose(bound.inflow_temperature_eV[f.anode | f.cathode], 2.)
        self.assertTrue(np.all(np.isnan(bound.inflow_temperature_eV[~(f.anode | f.cathode)])))
        self.assertFalse(bound.metadata['resolved_sheath'])

    def test_distinct_conductive_and_incoming_reservoirs_remain_distinct(self):
        f = self.faces
        policy = ElectronEnergyBoundaries(
            ElectronTerminalBoundary(3., conduction_temperature_eV=4.),
            ElectronTerminalBoundary(7., conduction_temperature_eV=9.),
        )
        bound = bind_electron_energy_boundaries(f, policy)
        assert_allclose(bound.inflow_temperature_eV[f.anode], 3.)
        assert_allclose(bound.inflow_temperature_eV[f.cathode], 7.)
        assert_allclose(bound.temperature_gradient_offset_eV_m, f.boundary_gradient(4., 9.))
        self.assertEqual(bound.metadata['anode']['conduction_temperature_eV'], 4.)

    def test_zero_flux_eliminates_entire_conductive_row_only(self):
        f = self.faces
        policy = ElectronEnergyBoundaries(ElectronTerminalBoundary(3., 'zero_flux'),
                                          ElectronTerminalBoundary(7.))
        bound = bind_electron_energy_boundaries(f, policy)
        assert_allclose(bound.conduction_multiplier[f.anode], 0.)
        assert_allclose(bound.conduction_multiplier[~f.anode], 1.)
        assert_allclose(bound.temperature_gradient_offset_eV_m[f.anode], 0.)
        assert_allclose(bound.inflow_temperature_eV[f.anode], 3.)
        T = np.linspace(1., 17., f.ncells)
        flux = -bound.conduction_multiplier * f.area * (
            f.D @ T + bound.temperature_gradient_offset_eV_m)
        assert_allclose(flux[f.anode], 0., atol=0.)
        with self.assertRaises(ValueError):
            bound.conduction_multiplier[f.anode] = 1.

    def test_closed_form_linear_conductive_profile_in_annulus(self):
        f = self.faces
        bound = bind_electron_energy_boundaries(f, self.policy(3., 9.))
        weight = .025 * bound.conduction_multiplier * f.area
        flux_op = -sparse.diags(weight) @ f.D
        offset = -weight * bound.temperature_gradient_offset_eV_m
        solved = spsolve((f.incidence @ flux_op).tocsc(), -f.incidence @ offset)
        exact = 3. + 6. * self.mesh.centers_rtheta_z[..., 2] / self.mesh.length_m
        assert_allclose(solved.reshape(self.mesh.shape), exact, rtol=5e-13, atol=5e-13)
        powers = flux_op @ solved + offset
        ledger = terminal_energy_ledger(f, np.zeros(f.nfaces), powers, 1.)
        exact_power = .025 * np.pi * (.05**2 - .03**2) * 6. / .03
        self.assertAlmostEqual(ledger['anode']['conductive_outward_J'], exact_power, places=13)
        self.assertAlmostEqual(ledger['cathode']['conductive_outward_J'], -exact_power, places=13)
        self.assertAlmostEqual(sum(x['total_outward_J'] for x in ledger.values()), 0., places=13)

    def test_insulated_anode_fixed_cathode_has_uniform_steady_solution(self):
        f = self.faces
        policy = ElectronEnergyBoundaries(ElectronTerminalBoundary(3., 'zero_flux'),
                                          ElectronTerminalBoundary(9.))
        bound = bind_electron_energy_boundaries(f, policy)
        weight = bound.conduction_multiplier * f.area
        flux_op = -sparse.diags(weight) @ f.D
        offset = -weight * bound.temperature_gradient_offset_eV_m
        solved = spsolve((f.incidence @ flux_op).tocsc(), -f.incidence @ offset)
        assert_allclose(solved, 9., rtol=5e-13, atol=5e-13)

    def test_signed_component_ledger_distinguishes_imports_and_exports(self):
        f = self.faces
        adv = np.zeros(f.nfaces)
        cond = np.zeros(f.nfaces)
        adv[f.anode] = -4.  # outgoing at anode
        cond[f.anode] = 1.  # incoming at anode
        adv[f.cathode] = -3.  # incoming at cathode
        cond[f.cathode] = 2.  # outgoing at cathode
        adv[f.radial_boundary] = 1e12  # radial powers are not terminal ledger entries
        ledger = terminal_energy_ledger(f, f.split(adv), f.split(cond), .25)
        na, nc = np.count_nonzero(f.anode), np.count_nonzero(f.cathode)
        self.assertEqual(ledger['anode']['advective_outward_J'], na)
        self.assertEqual(ledger['anode']['conductive_outward_J'], -.25 * na)
        self.assertEqual(ledger['anode']['advective_incoming_J'], 0.)
        self.assertEqual(ledger['cathode']['advective_incoming_J'], .75 * nc)
        self.assertEqual(ledger['cathode']['advective_outgoing_J'], 0.)
        self.assertEqual(ledger['cathode']['total_outward_J'], -.25 * nc)

    def test_ledger_rejects_invalid_time_or_nonfinite_face_power(self):
        f = self.faces
        for dt in (0., -1., np.nan, np.inf, True):
            with self.subTest(dt=dt), self.assertRaises(ValueError):
                terminal_energy_ledger(f, np.zeros(f.nfaces), np.zeros(f.nfaces), dt)
        power = np.zeros(f.nfaces)
        power[0] = np.nan
        with self.assertRaises(ValueError):
            terminal_energy_ledger(f, power, np.zeros(f.nfaces), 1.)

    def test_integrated_zero_conduction_retains_both_directions_of_inflow_enthalpy(self):
        # For each independent axial column, backward-Euler upwinding has a
        # closed recurrence. Cylindrical face area cancels against cell volume.
        dt, density, j = 1e-7, 1e17, 15.
        lam = 2.5 * j * dt / (1.5 * QE * density * self.mesh.dz_m)
        for direction in (1., -1.):
            with self.subTest(electrical_current_direction=direction):
                policy = self.policy(3., 7., 'zero_flux')
                result, U0 = self.advance(policy, current_density=direction*j, dt=dt)
                exact = np.empty(self.mesh.nz)
                if direction > 0:
                    upstream = 7.  # electron flow enters through cathode
                    cells = range(self.mesh.nz - 1, -1, -1)
                else:
                    upstream = 3.  # reversed electron flow enters through anode
                    cells = range(self.mesh.nz)
                for k in cells:
                    exact[k] = (8. + lam * upstream) / (1. + lam)
                    upstream = exact[k]
                assert_allclose(result.temperature_eV,
                                np.broadcast_to(exact, self.mesh.shape), rtol=3e-13, atol=3e-13)
                balance = np.sum(result.energy_J_cells - U0) + sum(result.boundary_energy_J.values())
                self.assertLess(abs(balance), 2e-19)
                components = result.metadata['terminal_energy_ledger_J']
                for name in ('anode', 'cathode'):
                    self.assertEqual(components[name]['conductive_outward_J'], 0.)
                    self.assertAlmostEqual(components[name]['total_outward_J'],
                                           result.boundary_energy_J[name], places=18)
                incoming_name = 'cathode' if direction > 0 else 'anode'
                self.assertGreater(components[incoming_name]['advective_incoming_J'], 0.)

    def test_outflow_does_not_impose_its_reservoir_temperature(self):
        cold, _ = self.advance(self.policy(2., 7., 'zero_flux'), current_density=15.)
        hot, _ = self.advance(self.policy(90., 7., 'zero_flux'), current_density=15.)
        assert_allclose(cold.temperature_eV, hot.temperature_eV, rtol=0., atol=0.)
        cold_reverse, _ = self.advance(self.policy(3., 2., 'zero_flux'), current_density=-15.)
        hot_reverse, _ = self.advance(self.policy(3., 90., 'zero_flux'), current_density=-15.)
        assert_allclose(cold_reverse.temperature_eV, hot_reverse.temperature_eV, rtol=0., atol=0.)

    def test_closed_insulated_energy_remains_in_plasma(self):
        result, U0 = self.advance(self.policy(3., 7., 'zero_flux'), conductivity=.025)
        assert_allclose(result.temperature_eV, 8., rtol=5e-13, atol=5e-13)
        assert_allclose(result.energy_J_cells, U0, rtol=5e-13, atol=5e-20)
        self.assertEqual(result.boundary_energy_J['anode'], 0.)
        self.assertEqual(result.boundary_energy_J['cathode'], 0.)

    def test_distinct_reservoir_conduction_changes_energy_with_closed_ledger(self):
        result, U0 = self.advance(self.policy(3., 9.), conductivity=.025, temperature=6.)
        self.assertLess(float(np.mean(result.temperature_eV[..., 0])), 6.)
        self.assertGreater(float(np.mean(result.temperature_eV[..., -1])), 6.)
        self.assertGreater(result.boundary_energy_J['anode'], 0.)
        self.assertLess(result.boundary_energy_J['cathode'], 0.)
        balance = np.sum(result.energy_J_cells - U0) + sum(result.boundary_energy_J.values())
        self.assertLess(abs(balance), 3e-18)
        components = result.metadata['terminal_energy_ledger_J']
        for name in ('anode', 'cathode'):
            self.assertEqual(components[name]['advective_outward_J'], 0.)
            self.assertAlmostEqual(components[name]['conductive_outward_J'],
                                   result.boundary_energy_J[name], places=18)

    def test_explicit_legacy_policy_matches_compatibility_keyword(self):
        f, m = self.faces, self.mesh
        T = np.full(m.shape, 8.)
        n = np.full(m.shape, 1e17)
        U = 1.5 * QE * n * m.volumes_m3 * T
        current = self.fake_current(15., .025)
        old = advance_electron_energy(f, U, n, T, current, 1e-7, boundary_temperature_eV=2.)
        new = advance_electron_energy(f, U, n, T, current, 1e-7,
            electron_boundaries=ElectronEnergyBoundaries.legacy_fixed_temperature())
        assert_allclose(new.temperature_eV, old.temperature_eV, rtol=0., atol=0.)
        assert_allclose(new.energy_J_cells, old.energy_J_cells, rtol=0., atol=0.)
        self.assertEqual(new.boundary_energy_J, old.boundary_energy_J)
        with self.assertRaises(ValueError):
            advance_electron_energy(f, U, n, T, current, 1e-7,
                boundary_temperature_eV=2.,
                electron_boundaries=ElectronEnergyBoundaries.legacy_fixed_temperature())


if __name__ == '__main__':
    unittest.main()
