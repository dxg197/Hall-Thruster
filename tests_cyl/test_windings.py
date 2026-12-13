import unittest
from dataclasses import replace
import numpy as np

from hallcyl.windings import (MU0, CircularWinding, fields_from_currents,
                              inductive_electric_field, series_inductance_approx)


class WindingTests(unittest.TestCase):
    def setUp(self):
        self.coil = CircularWinding(.03, .012, 40, wire_radius_m=.0006)

    def test_axis_field_matches_independent_closed_form(self):
        z = np.linspace(-.08, .09, 19)
        positions = np.column_stack((np.zeros(len(z)), np.linspace(0, 6, len(z)), z))
        magnetic, potential = self.coil.field_per_amp(positions)
        expected = MU0*self.coil.turns*self.coil.radius_m**2/(2*(self.coil.radius_m**2+(z-self.coil.axial_position_m)**2)**1.5)
        np.testing.assert_allclose(magnetic[:, 2], expected, rtol=3e-15)
        np.testing.assert_array_equal(magnetic[:, :2], 0)
        np.testing.assert_array_equal(potential, 0)

    def test_actual_current_turns_and_polarity_scaling(self):
        points = np.array([[.015, .2, -.005], [.045, 4.1, .025], [.06, 1.5, .08]])
        b_unit, a_unit = self.coil.field_per_amp(points)
        actual_b, actual_a = fields_from_currents([self.coil], [-3.4], points)
        np.testing.assert_allclose(actual_b, -3.4*b_unit, rtol=3e-15)
        np.testing.assert_allclose(actual_a, -3.4*a_unit, rtol=3e-15)
        reversed_coil = replace(self.coil, turns=-self.coil.turns)
        b_reverse, a_reverse = reversed_coil.field_per_amp(points)
        np.testing.assert_allclose(b_reverse, -b_unit, rtol=3e-15)
        np.testing.assert_allclose(a_reverse, -a_unit, rtol=3e-15)
        self.assertEqual(reversed_coil.resistance_ref_ohm, self.coil.resistance_ref_ohm)
        self.assertEqual(reversed_coil.conductor_mass_kg, self.coil.conductor_mass_kg)

    def test_axisymmetric_source_retains_native_components(self):
        angles = np.linspace(-3, 9, 31)
        points = np.column_stack((np.full(31, .044), angles, np.full(31, .031)))
        magnetic, potential = self.coil.field_per_amp(points)
        np.testing.assert_allclose(magnetic, np.broadcast_to(magnetic[0], magnetic.shape), rtol=0, atol=0)
        np.testing.assert_allclose(potential, np.broadcast_to(potential[0], potential.shape), rtol=0, atol=0)
        np.testing.assert_array_equal(magnetic[:, 1], 0)
        np.testing.assert_array_equal(potential[:, [0, 2]], 0)

    def test_curl_vector_potential_and_faraday_sign(self):
        point, h = np.array([.043, .7, .027]), 2e-7
        b_unit, a_unit = self.coil.field_per_amp(point)
        radial_plus, radial_minus = point.copy(), point.copy()
        axial_plus, axial_minus = point.copy(), point.copy()
        radial_plus[0] += h; radial_minus[0] -= h
        axial_plus[2] += h; axial_minus[2] -= h
        _, arp = self.coil.field_per_amp(radial_plus)
        _, arm = self.coil.field_per_amp(radial_minus)
        _, azp = self.coil.field_per_amp(axial_plus)
        _, azm = self.coil.field_per_amp(axial_minus)
        curl_a = np.array([-(azp[1]-azm[1])/(2*h), 0.,
                           (radial_plus[0]*arp[1]-radial_minus[0]*arm[1])/(2*h*point[0])])
        np.testing.assert_allclose(curl_a, b_unit, rtol=3e-8, atol=1e-12)
        old_current, new_current, dt = 1.5, 1.8, .002
        rate = (new_current-old_current)/dt
        electric = inductive_electric_field(a_unit, old_current, new_current, dt)
        np.testing.assert_allclose(electric, -rate*a_unit, rtol=2e-15)
        ep = inductive_electric_field(azp, old_current, new_current, dt)
        em = inductive_electric_field(azm, old_current, new_current, dt)
        erp = inductive_electric_field(arp, old_current, new_current, dt)
        erm = inductive_electric_field(arm, old_current, new_current, dt)
        curl_e = np.array([-(ep[1]-em[1])/(2*h), 0.,
                           (radial_plus[0]*erp[1]-radial_minus[0]*erm[1])/(2*h*point[0])])
        np.testing.assert_allclose(curl_e, -rate*b_unit, rtol=3e-8, atol=2e-10)

    def test_wire_geometry_sets_resistance_and_thermal_mass(self):
        length = 2*np.pi*.03*40
        area = np.pi*.0006**2
        self.assertAlmostEqual(self.coil.conductor_length_m/length, 1, places=14)
        self.assertAlmostEqual(self.coil.resistance_ref_ohm/(1.68e-8*length/area), 1, places=14)
        self.assertAlmostEqual(self.coil.thermal_capacity_J_K/(8960*length*area*385), 1, places=14)
        self.assertAlmostEqual(self.coil.resistance(393.15)/self.coil.resistance_ref_ohm, 1+.00393*100, places=13)
        from_area = replace(self.coil, wire_radius_m=None, wire_cross_section_m2=area)
        self.assertAlmostEqual(from_area.resistance_ref_ohm/self.coil.resistance_ref_ohm, 1, places=14)

    def test_wire_exclusion_and_unconverged_quadrature_are_explicit(self):
        with self.assertRaisesRegex(ValueError, "exclusion"):
            self.coil.field_per_amp([.0301, 0, .012])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            replace(self.coil, wire_cross_section_m2=1e-6)
        # A point the capped quadrature cannot resolve uses the closed form (elliptic integrals), which
        # must agree with the uncapped quadrature (it used to raise "did not converge").
        capped = self.coil.field_per_amp([.0307, 0, .012], n_phi=32, max_n_phi=64, rtol=1e-12)
        full = self.coil.field_per_amp([.0307, 0, .012], rtol=1e-12, max_n_phi=1 << 20)
        for a, b in zip(capped, full):
            np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-11*np.abs(b).max())

    def test_regular_axis_limit_of_potential(self):
        radius, z = 1e-12, .02
        magnetic, potential = self.coil.field_per_amp([radius, 1.2, z])
        bz_axis = MU0*self.coil.turns*.03**2/(2*(.03**2+(z-.012)**2)**1.5)
        self.assertAlmostEqual(potential[1]/radius/(bz_axis/2), 1, places=13)
        self.assertTrue(np.all(np.isfinite(magnetic)))

    def test_inductance_external_and_internal_turn_scalings(self):
        one = replace(self.coil, turns=1)
        external_one = one.thin_wire_self_inductance_H()
        external_many = self.coil.thin_wire_self_inductance_H()
        self.assertAlmostEqual(external_many/external_one, self.coil.turns**2, places=10)
        internal_many = self.coil.thin_wire_self_inductance_H(include_internal=True)-external_many
        expected = MU0*abs(self.coil.turns)*self.coil.radius_m/4
        self.assertAlmostEqual(internal_many/expected, 1, places=11)

    def test_series_inductance_includes_reciprocal_mutual_linkage(self):
        first = self.coil
        second = CircularWinding(.045, .052, 55, wire_radius_m=.0006)
        _, a12 = first.field_per_amp([second.radius_m, 0., second.axial_position_m])
        _, a21 = second.field_per_amp([first.radius_m, 0., first.axial_position_m])
        mutual12 = 2*np.pi*second.radius_m*second.turns*a12[1]
        mutual21 = 2*np.pi*first.radius_m*first.turns*a21[1]
        self.assertAlmostEqual(mutual12/mutual21, 1, places=12)
        isolated = first.thin_wire_self_inductance_H()+second.thin_wire_self_inductance_H()
        same = series_inductance_approx([first, second])
        opposite = series_inductance_approx([first, replace(second, turns=-second.turns)])
        self.assertAlmostEqual((same-isolated)/(2*mutual12), 1, places=12)
        self.assertAlmostEqual((isolated-opposite)/(2*mutual12), 1, places=12)
        self.assertGreater(opposite, 0)


if __name__ == "__main__":
    unittest.main()
