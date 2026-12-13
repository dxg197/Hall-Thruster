"""Independent tests of native cylindrical particle components.

Cartesian conversion is confined to these analytic-oracle tests; production
particle state and motion in hallcyl.particles are cylindrical throughout.
"""
import unittest
import numpy as np

from hallcyl.particles import (
    BOLTZMANN_J_K, XENON_MASS_KG, ParticleBoundaryError,
    free_drift_cylindrical, drift_reflecting, local_boris_velocity,
    sample_neutral_injection,
)


def cartesian_oracle_state(position, velocity):
    r, theta, z = np.moveaxis(np.asarray(position), -1, 0)
    vr, vt, vz = np.moveaxis(np.asarray(velocity), -1, 0)
    cosine, sine = np.cos(theta), np.sin(theta)
    return (np.stack((r*cosine, r*sine, z), axis=-1),
            np.stack((vr*cosine-vt*sine, vr*sine+vt*cosine, vz), axis=-1))


def native_oracle_state(position, velocity):
    theta = np.mod(np.arctan2(position[..., 1], position[..., 0]), 2*np.pi)
    cosine, sine = np.cos(theta), np.sin(theta)
    native_position = np.stack((np.hypot(position[..., 0], position[..., 1]), theta, position[..., 2]), axis=-1)
    native_velocity = np.stack((velocity[..., 0]*cosine+velocity[..., 1]*sine,
                                -velocity[..., 0]*sine+velocity[..., 1]*cosine,
                                velocity[..., 2]), axis=-1)
    return native_position, native_velocity


class NativeDriftTests(unittest.TestCase):
    def test_free_drift_matches_independent_cartesian_analytic(self):
        random = np.random.default_rng(206)
        position = np.column_stack((random.uniform(.04, .05, 1200),
                                    random.uniform(0, 2*np.pi, 1200),
                                    random.uniform(0, .03, 1200)))
        velocity = random.normal(0, 120, (1200, 3))
        dt = 3e-5
        cart_position, cart_velocity = cartesian_oracle_state(position, velocity)
        expected_position, expected_velocity = native_oracle_state(cart_position+dt*cart_velocity, cart_velocity)
        new_position, new_velocity = free_drift_cylindrical(position, velocity, dt)
        np.testing.assert_allclose(new_position, expected_position, atol=2e-15, rtol=2e-14)
        np.testing.assert_allclose(new_velocity, expected_velocity, atol=4e-12, rtol=2e-13)

    def test_free_drift_speed_and_angular_momentum(self):
        position = np.array([[.045, .8, .012], [.042, 5.8, .023]])
        velocity = np.array([[-140., 60., -32.], [50., -80., 29.]])
        new_position, new_velocity = free_drift_cylindrical(position, velocity, 2e-5)
        np.testing.assert_allclose(np.sum(new_velocity**2, axis=1), np.sum(velocity**2, axis=1), rtol=5e-15)
        np.testing.assert_allclose(new_position[:, 0]*new_velocity[:, 1], position[:, 0]*velocity[:, 1], rtol=5e-15)
        # Pure azimuthal initial motion develops outward vr under free drift.
        p, v = free_drift_cylindrical([.045, 0., 0.], [0., 100., 0.], 1e-5)
        self.assertGreater(p[0], .045)
        self.assertGreater(v[0], 0)
        self.assertLess(v[1], 100)

    def test_free_drift_reversal(self):
        position, velocity = np.array([.045, 1.2, .02]), np.array([-80., 40., 12.])
        advanced_position, advanced_velocity = free_drift_cylindrical(position, velocity, 2e-5)
        restored_position, restored_velocity = free_drift_cylindrical(advanced_position, advanced_velocity, -2e-5)
        np.testing.assert_allclose(restored_position, position, atol=2e-16, rtol=2e-14)
        np.testing.assert_allclose(restored_velocity, velocity, atol=2e-13, rtol=2e-14)

    def test_theta_and_axial_periodicity(self):
        position, velocity, stats = drift_reflecting([.045, 2*np.pi-.01, .0299], [0., 10., 20.], 1e-4, .04, .05, .03)
        self.assertTrue(0 <= position[1] < .1)
        self.assertAlmostEqual(position[2], .0019, places=14)
        self.assertEqual(stats["particles_with_hits"], 0)

    def test_inner_hole_chord_detected_despite_allowed_endpoint(self):
        # Unconstrained free motion would emerge on the opposite side at the
        # same valid radius, so endpoint-only domain tests would miss the hole.
        original_position, original_velocity = np.array([.045, 0., .015]), np.array([-1., 0., 0.])
        unbounded, _ = free_drift_cylindrical(original_position, original_velocity, .09)
        self.assertTrue(.04 < unbounded[0] < .05)
        self.assertAlmostEqual(unbounded[1], np.pi)
        position, velocity, stats = drift_reflecting(original_position, original_velocity, .09, .04, .05, .03)
        np.testing.assert_allclose(position, [.045, 0., .015], atol=2e-15)
        np.testing.assert_allclose(velocity, [1., 0., 0.], atol=2e-14)
        self.assertEqual(stats["inner_wall_hits"], 5)
        self.assertEqual(stats["outer_wall_hits"], 4)
        self.assertEqual(stats["max_bounces"], 9)

    def test_first_inner_event_and_remaining_time(self):
        position, velocity, stats = drift_reflecting([.045, .7, .01], [-1., 0., 0.], .006, .04, .05, .03)
        np.testing.assert_allclose(position, [.041, .7, .01], atol=1e-15)
        np.testing.assert_allclose(velocity, [1., 0., 0.], atol=1e-14)
        self.assertEqual(stats["inner_wall_hits"], 1)
        self.assertEqual(stats["outer_wall_hits"], 0)

    def test_oblique_outer_hit_against_cartesian_event_oracle(self):
        position = np.array([.045, .9, .01])
        velocity = np.array([2., 11., -1.])
        cp, cv = cartesian_oracle_state(position, velocity)
        # Independent global straight-line/circle event and Cartesian reflection.
        roots = np.roots([np.dot(cv[:2], cv[:2]), 2*np.dot(cp[:2], cv[:2]), np.dot(cp[:2], cp[:2])-.05**2])
        hit_time = min(float(root) for root in roots if root > 0)
        hit_position = cp+hit_time*cv
        outward_normal = np.array([hit_position[0]/.05, hit_position[1]/.05, 0.])
        reflected_velocity = cv-2*np.dot(cv, outward_normal)*outward_normal
        tail = 1e-4
        expected_position, expected_velocity = native_oracle_state(hit_position+tail*reflected_velocity, reflected_velocity)
        actual_position, actual_velocity, stats = drift_reflecting(position, velocity, hit_time+tail, .04, .05, .03)
        np.testing.assert_allclose(actual_position, expected_position, atol=2e-15)
        np.testing.assert_allclose(actual_velocity, expected_velocity, atol=3e-13)
        self.assertEqual(stats["outer_wall_hits"], 1)
        self.assertEqual(stats["inner_wall_hits"], 0)

    def test_multiple_reflections_conserve_speed_and_axial_angular_momentum(self):
        random = np.random.default_rng(77)
        position = np.column_stack((random.uniform(.04001, .04999, 700),
                                    random.uniform(0, 2*np.pi, 700),
                                    random.uniform(0, .03, 700)))
        velocity = random.normal(0, 160, (700, 3))
        new_position, new_velocity, stats = drift_reflecting(position, velocity, 8e-5, .04, .05, .03)
        self.assertGreater(stats["inner_wall_hits"]+stats["outer_wall_hits"], 0)
        self.assertTrue(np.all((new_position[:, 0] >= .04) & (new_position[:, 0] <= .05)))
        np.testing.assert_allclose(np.sum(new_velocity**2, axis=1), np.sum(velocity**2, axis=1), rtol=2e-13, atol=2e-9)
        np.testing.assert_allclose(new_position[:, 0]*new_velocity[:, 1], position[:, 0]*velocity[:, 1], rtol=2e-13, atol=2e-13)

    def test_boundary_start_orientation_and_endpoint_reflection(self):
        for radius, vr, hits, expected_vr in ((.04, -2., 1, 2.), (.04, 2., 0, 2.),
                                               (.05, 2., 1, -2.), (.05, -2., 0, -2.)):
            _, velocity, stats = drift_reflecting([radius, .2, .01], [vr, 0., 0.], .001, .04, .05, .03)
            self.assertEqual(stats["inner_wall_hits"]+stats["outer_wall_hits"], hits)
            self.assertAlmostEqual(velocity[0], expected_vr)
        position, velocity, stats = drift_reflecting([.045, .2, .01], [-1., 0., 0.], .025, .04, .05, .03)
        self.assertAlmostEqual(position[0], .04)
        self.assertGreater(velocity[0], 0)
        self.assertEqual(stats["inner_wall_hits"]+stats["outer_wall_hits"], 3)

    def test_grazing_and_event_limit_policies(self):
        with self.assertRaisesRegex(ParticleBoundaryError, "tangent"):
            drift_reflecting([.05, 0., 0.], [0., 1., 0.], .001, .04, .05, .03)
        _, _, stats = drift_reflecting([.04, 0., 0.], [0., 1., 0.], .001, .04, .05, .03)
        self.assertEqual(stats["particles_with_hits"], 0)
        with self.assertRaisesRegex(ParticleBoundaryError, "max_bounces"):
            drift_reflecting([.045, 0., 0.], [-1., 0., 0.], .1, .04, .05, .03, max_bounces=2)

    def test_invalid_domain_zero_step_and_empty_batch(self):
        with self.assertRaises(ValueError):
            drift_reflecting([.039, 0., 0.], [1., 0., 0.], .001, .04, .05, .03)
        with self.assertRaises(ValueError):
            drift_reflecting([.045, 0., 0.], [1., 0., 0.], -.001, .04, .05, .03)
        p, v, stats = drift_reflecting(np.zeros((0, 3)), np.zeros((0, 3)), 0, .04, .05, .03)
        self.assertEqual(p.shape, (0, 3))
        self.assertEqual(v.shape, (0, 3))
        self.assertEqual(stats["max_bounces"], 0)


class LocalBorisTests(unittest.TestCase):
    def test_electric_acceleration(self):
        velocity = np.array([[1., 2., 3.], [-2., 1., 0.]])
        electric = np.array([.5, -.4, 2.])
        qm = np.array([2., -3.])
        actual = local_boris_velocity(velocity, electric, [0., 0., 0.], qm, .12)
        np.testing.assert_allclose(actual, velocity+qm[:, None]*electric*.12, atol=2e-15)

    def test_magnetic_rotation_sign_and_energy(self):
        velocity, qm, magnetic, dt = np.array([3., 1., 4.]), 2., .7, .08
        angle = -2*np.arctan(qm*magnetic*dt/2)
        expected = np.array([np.cos(angle)*3-np.sin(angle), np.sin(angle)*3+np.cos(angle), 4.])
        actual = local_boris_velocity(velocity, [0., 0., 0.], [0., 0., magnetic], qm, dt)
        np.testing.assert_allclose(actual, expected, atol=2e-15)
        self.assertAlmostEqual(np.dot(actual, actual), np.dot(velocity, velocity), places=13)

    def test_general_field_kick_reversibility(self):
        velocity = np.array([[3., -2., 1.], [-4., 1., .5]])
        electric, magnetic = np.array([.8, .3, -.2]), np.array([.7, -.5, .4])
        advanced = local_boris_velocity(velocity, electric, magnetic, [2., -1.], .11)
        restored = local_boris_velocity(advanced, electric, magnetic, [2., -1.], -.11)
        np.testing.assert_allclose(restored, velocity, atol=3e-15)


class NativeInjectionTests(unittest.TestCase):
    def test_native_mass_and_thermal_flux_moments(self):
        batch = sample_neutral_injection(100000, 5e-6, 1e-6, 500, seed=91)
        self.assertAlmostEqual(batch.injected_mass_kg/5e-12, 1, places=14)
        self.assertEqual(batch.position_rtheta_z.shape, (100000, 3))
        self.assertTrue(np.all(batch.position_rtheta_z[:, 2] == 0))
        sigma = np.sqrt(BOLTZMANN_J_K*500/XENON_MASS_KG)
        velocity = batch.velocity_rtheta_z_m_s/sigma
        self.assertTrue(np.all(velocity[:, 2] >= 0))
        self.assertLess(abs(np.mean(velocity[:, 2])-np.sqrt(np.pi/2)), .009)
        self.assertLess(abs(np.mean(velocity[:, 2]**2)-2), .022)
        for axis in (0, 1):
            self.assertLess(abs(np.mean(velocity[:, axis])), .012)
            self.assertLess(abs(np.mean(velocity[:, axis]**2)-1), .025)
        self.assertFalse(batch.metadata["self_consistent_plasma_solved"])

    def test_inlet_area_harmonic_and_temperature_independent_mass(self):
        batch = sample_neutral_injection(80000, 4e-6, 2e-6, 300, amplitude=.6, mode=3, phase_rad=.4, seed=83)
        radius, theta = batch.position_rtheta_z[:, 0], batch.position_rtheta_z[:, 1]
        scaled_area = (radius**2-.04**2)/(.05**2-.04**2)
        self.assertLess(abs(np.mean(scaled_area)-.5), .006)
        self.assertLess(abs(np.mean(np.cos(3*theta+.4))-.3), .009)
        self.assertLess(abs(np.mean(np.sin(3*theta+.4))), .009)
        hot = sample_neutral_injection(200, 4e-6, 2e-6, 900, seed=6)
        self.assertAlmostEqual(hot.injected_mass_kg/batch.injected_mass_kg, 1, places=14)
        self.assertTrue(np.all(hot.weights_atoms > 0))
        with self.assertRaises(ValueError):
            sample_neutral_injection(20, 4e-6, 2e-6, 300, amplitude=1)


if __name__ == "__main__":
    unittest.main()
