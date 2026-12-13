"""Compatible topology, charge/current, electromagnetic work, and port checks."""
import unittest
import numpy as np
from hallcyl.mesh import CylindricalMesh
from hallcyl.electromagnetics import (CylindricalDEC, MaxwellMidpoint,
    deposit_nodal_charge, build_trajectory_coupling, gather_magnetic_field,
    EPS0, MU0, C_LIGHT)


class ElectromagneticTests(unittest.TestCase):
    def setUp(self):
        self.mesh = CylindricalMesh(4, 12, 4, 0.02, 0.08, 0.06)
        self.dec = CylindricalDEC(self.mesh)
        self.rng = np.random.default_rng(199)

    def positions(self, count=30):
        return np.column_stack([self.rng.uniform(0.032, 0.068, count),
                                 self.rng.uniform(0, 2*np.pi, count),
                                 self.rng.uniform(0, self.mesh.length_m, count)])

    def test_exact_incidence_identities_and_positive_metric_hodges(self):
        dec = self.dec
        self.assertEqual((dec.C@dec.G).nnz, 0)
        self.assertEqual((dec.D@dec.C).nnz, 0)
        self.assertTrue(np.all(dec.electric_hodge_F > 0))
        self.assertTrue(np.all(dec.magnetic_hodge_inv_H > 0))
        # The diagonal axial magnetic Hodge is explicitly a lumped midpoint
        # metric, not an exact continuum mass integral of the point gather.
        np.testing.assert_allclose(dec.magnetic_hodge_inv_H[dec.face_index['z']],
                                   np.broadcast_to(self.mesh.dz_m/(MU0*self.mesh.axial_face_areas_m2[:, None, None]), self.mesh.shape))
        self.assertAlmostEqual(dec.node_volumes_m3.sum()/self.mesh.volume_m3, 1, places=14)
        self.assertAlmostEqual(1/np.sqrt(EPS0*MU0)/C_LIGHT, 1, places=14)

    def test_electrostatic_initialization_keeps_volume_and_conductor_charge(self):
        dec = self.dec
        positions = self.positions()
        charges = -self.rng.uniform(0.5, 2, len(positions))*1e-13
        nodal = deposit_nodal_charge(dec, positions, charges)
        self.assertAlmostEqual(nodal.sum()/charges.sum(), 1, places=14)
        electric, conductor = dec.electrostatic_initialize(nodal)
        gauss = dec.charge_from_electric(electric)
        np.testing.assert_allclose(gauss, nodal+conductor, rtol=1e-14, atol=1e-28)
        self.assertLess(np.max(abs(conductor[dec.interior_node_indices]))/np.max(abs(nodal)), 2e-14)
        np.testing.assert_array_equal(conductor[dec.interior_node_indices], 0)
        self.assertAlmostEqual(conductor.sum()/(-nodal.sum()), 1, places=13)
        np.testing.assert_array_equal(electric[dec.constrained_edge_indices], 0)

    def test_whitney_trajectory_continuity_time_reversal_and_work(self):
        dec = self.dec
        start = self.positions()
        end = start + np.column_stack([self.rng.uniform(-0.008, 0.008, len(start)),
                                        self.rng.uniform(-1.1, 1.1, len(start)),
                                        self.rng.uniform(-0.025, 0.025, len(start))])
        charge = -self.rng.uniform(0.5, 2, len(start))*1e-13
        forward = build_trajectory_coupling(dec, start, end, charge, periodic_path="unwrapped")
        backward = build_trajectory_coupling(dec, end, start, charge, periodic_path="unwrapped")
        scale = np.sum(abs(charge))
        self.assertLess(np.max(abs(forward.continuity_residual_C))/scale, 2e-15)
        np.testing.assert_allclose(forward.transferred_charge_C, -backward.transferred_charge_C,
                                   atol=2e-15*scale)
        electric = self.rng.normal(size=dec.n_edges)
        np.testing.assert_allclose(forward.gather_electric(electric), backward.gather_electric(electric), rtol=3e-14, atol=1e-12)
        self.assertAlmostEqual(forward.particle_work_J(electric)/(electric@forward.transferred_charge_C), 1, places=13)

    def test_periodic_winding_current_is_not_lost_when_endpoint_charge_matches(self):
        dec = self.dec
        start = np.array([[0.05, 0.17, 0.022]])
        end = start.copy(); end[0, 1] += 2*np.pi
        q = -2e-13
        orbit = build_trajectory_coupling(dec, start, end, q, periodic_path="unwrapped")
        np.testing.assert_allclose(orbit.node_charge_start_C, orbit.node_charge_end_C, atol=1e-27)
        self.assertLess(np.max(abs(orbit.continuity_residual_C)), 1e-27)
        theta_flow = orbit.transferred_charge_C[dec.edge_index['theta']].sum()
        self.assertAlmostEqual(theta_flow/(q*self.mesh.ntheta), 1, places=14)
        self.assertGreater(np.linalg.norm(orbit.transferred_charge_C), 0)

    def test_uniform_axial_magnetic_field_native_units_and_stationary_vacuum(self):
        dec = self.dec
        field_T = 3e-4
        magnetic = np.zeros(dec.n_faces)
        iz = dec.face_index['z']
        magnetic[iz] = field_T*self.mesh.axial_face_areas_m2[:, None, None]
        at_centers = gather_magnetic_field(dec, magnetic, self.mesh.centers.reshape(-1, 3))
        np.testing.assert_allclose(at_centers[:, 2], field_T, rtol=3e-15)
        np.testing.assert_array_equal(at_centers[:, :2], 0)
        electric = np.zeros(dec.n_edges)
        stepper = MaxwellMidpoint(dec, 5e-12)
        result = stepper.step(electric, magnetic, np.zeros(dec.n_edges))
        np.testing.assert_allclose(result.magnetic_face_Wb, magnetic, atol=1e-25)
        self.assertLess(np.max(abs(result.electric_edge_V)), 1e-12)

    def test_vacuum_midpoint_preserves_energy_and_divergence(self):
        dec = self.dec
        electric = self.rng.normal(size=dec.n_edges)
        electric[dec.constrained_edge_indices] = 0
        magnetic = dec.magnetic_from_vector_potential(self.rng.normal(size=dec.n_edges)*1e-10)
        stepper = MaxwellMidpoint(dec, 5e-12)
        initial = dec.field_energy_J(electric, magnetic)
        for _ in range(12):
            result = stepper.step(electric, magnetic, np.zeros(dec.n_edges))
            electric, magnetic = result.electric_edge_V, result.magnetic_face_Wb
        self.assertLess(abs(dec.field_energy_J(electric, magnetic)-initial)/initial, 2e-13)
        self.assertLess(np.max(abs(dec.D@magnetic))/np.max(abs(magnetic)), 2e-14)
        self.assertLess(result.dt_over_vacuum_cfl, 1)

    def test_moving_charge_generates_magnetic_feedback_and_preserves_gauss(self):
        dec = self.dec
        start = self.positions(16)
        end = start + np.array([1e-6, 2e-5, -1e-6])
        charges = -np.ones(len(start))*1e-13
        orbit = build_trajectory_coupling(dec, start, end, charges, periodic_path="unwrapped")
        electric, conductor = dec.electrostatic_initialize(orbit.node_charge_start_C)
        magnetic = np.zeros(dec.n_faces)
        result = MaxwellMidpoint(dec, 5e-12).step(electric, magnetic, orbit.transferred_charge_C)
        total_charge = orbit.node_charge_end_C+conductor+result.conductor_charge_change_C
        residual = dec.charge_from_electric(result.electric_edge_V)-total_charge
        self.assertLess(np.max(abs(residual))/np.sum(abs(charges)), 2e-14)
        self.assertGreater(np.linalg.norm(result.magnetic_face_Wb), 0)
        feedback = gather_magnetic_field(dec, result.magnetic_face_Wb, end)
        self.assertGreater(np.linalg.norm(feedback), 0)
        self.assertLess(abs(result.energy_balance_residual_J)/result.initial_field_energy_J, 3e-14)
        np.testing.assert_array_equal(result.conductor_transferred_charge_C[dec.active_edge_indices], 0)
        self.assertLess(np.max(abs(result.active_ampere_residual_C))/np.sum(abs(charges)), 3e-14)
        self.assertAlmostEqual(result.current_work_J/orbit.particle_work_J(result.electric_midpoint_V), 1, places=13)

    def test_reciprocal_closed_coil_port_total_power_balance(self):
        dec = self.dec
        dt, resistance, external_inductance, voltage = 5e-12, 2.0, 1e-8, 100.0
        stepper = MaxwellMidpoint(dec, dt)
        port = np.zeros(dec.n_edges)
        port[dec.edge_index['theta'][1, :, 2]] = 3.0
        np.testing.assert_array_equal(dec.G.T@port, 0)
        old_current = 0.0
        old_e, old_b = np.zeros(dec.n_edges), np.zeros(dec.n_faces)
        active = stepper.active_edge_indices
        free_e = stepper.solve_active(stepper.unforced_rhs(old_e, old_b))
        response = stepper.solve_active(port[active])
        denominator = 2*external_inductance/dt+resistance+dt/2*(port[active]@response)
        midpoint_current = (voltage+2*external_inductance/dt*old_current+port[active]@free_e)/denominator
        midpoint_e = np.zeros(dec.n_edges)
        midpoint_e[active] = free_e-dt/2*response*midpoint_current
        result = stepper.finish(old_e, old_b, midpoint_e, dt*port*midpoint_current)
        new_current = 2*midpoint_current-old_current
        external_energy_change = 0.5*external_inductance*(new_current**2-old_current**2)
        source_work = dt*voltage*midpoint_current
        ohmic_loss = dt*resistance*midpoint_current**2
        balance = result.final_field_energy_J-result.initial_field_energy_J+external_energy_change-source_work+ohmic_loss
        self.assertLess(abs(balance)/source_work, 3e-14)
        self.assertLess(port@midpoint_e, 0)  # Reciprocal induced EMF opposes the current increase.

    def test_current_coupling_rejects_wall_crossing_and_unknown_periodic_path(self):
        start = self.positions(2)
        end = start.copy(); end[0, 0] = self.mesh.r_outer_m+1e-4
        with self.assertRaisesRegex(ValueError, "wall crossings"):
            build_trajectory_coupling(self.dec, start, end, -1e-13)
        with self.assertRaises(ValueError):
            build_trajectory_coupling(self.dec, start, start, -1e-13, periodic_path="guess")

    def test_field_step_rejects_invalid_dt_and_pec_violation(self):
        with self.assertRaises(ValueError):
            MaxwellMidpoint(self.dec, 0)
        stepper = MaxwellMidpoint(self.dec, 5e-12)
        electric = np.zeros(self.dec.n_edges)
        electric[self.dec.constrained_edge_indices[0]] = 1
        with self.assertRaisesRegex(ValueError, "PEC"):
            stepper.step(electric, np.zeros(self.dec.n_faces), np.zeros(self.dec.n_edges))


if __name__ == '__main__':
    unittest.main()
