"""Verification of the standalone coil-map reference, using unittest."""
import unittest
import numpy as np
from vacuum_coils import CircularCoil, vacuum_field, on_axis_field


class VacuumCoilTests(unittest.TestCase):
    def test_on_axis_matches_closed_form(self):
        coil = CircularCoil(0.05, 0.01, 200.0)
        z = np.linspace(-0.1, 0.1, 31)
        br, bz = vacuum_field(np.zeros_like(z), z, [coil])
        np.testing.assert_allclose(bz, on_axis_field(z, coil), rtol=3e-14)
        np.testing.assert_array_equal(br, 0.0)

    def test_symmetry_and_current_superposition(self):
        coil = CircularCoil(0.05, 0.0, 200.0)
        r = np.array([0.015, 0.03, 0.06])
        z = np.array([0.01, 0.02, 0.04])
        br, bz = vacuum_field(r, z, [coil])
        brm, bzm = vacuum_field(r, -z, [coil])
        np.testing.assert_allclose(brm, -br, rtol=1e-13)
        np.testing.assert_allclose(bzm, bz, rtol=1e-13)
        doubled = CircularCoil(0.05, 0.0, 400.0)
        br2, bz2 = vacuum_field(r, z, [doubled])
        np.testing.assert_allclose(br2, 2 * br, rtol=1e-13)
        np.testing.assert_allclose(bz2, 2 * bz, rtol=1e-13)
        opposite = CircularCoil(0.05, 0.0, -200.0)
        bx, bz_cancel = vacuum_field(r, z, [coil, opposite])
        np.testing.assert_allclose(bx, 0, atol=1e-18)
        np.testing.assert_allclose(bz_cancel, 0, atol=1e-18)

    def test_divergence_decreases_under_refinement(self):
        coil = CircularCoil(0.05, 0.0, 200.0)
        errors = []
        for count in [31, 61]:
            r = np.linspace(0.01, 0.035, count)
            z = np.linspace(0.015, 0.05, count)
            zz, rr = np.meshgrid(z, r)
            br, bz = vacuum_field(rr, zz, [coil])
            divergence = np.gradient(rr * br, r, axis=0) / rr + np.gradient(bz, z, axis=1)
            errors.append(np.sqrt(np.mean(divergence[2:-2, 2:-2] ** 2)))
        self.assertLess(errors[1], 0.35 * errors[0])

    def test_singular_and_invalid_coordinates_rejected(self):
        coil = CircularCoil(0.05, 0.0, 200.0)
        with self.assertRaises(ValueError):
            vacuum_field(0.05, 0.0, [coil])
        with self.assertRaises(ValueError):
            vacuum_field(-0.1, 0.0, [coil])
        with self.assertRaises(ValueError):
            CircularCoil(0.0, 0.0, 10.0)


if __name__ == "__main__":
    unittest.main()
