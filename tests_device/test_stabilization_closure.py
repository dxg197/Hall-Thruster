"""Admissibility and identity guarantees of the opt-in compatible stabilization closure."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent
from hallcyl.stabilization_closure import FEATURE_NAMES, S_MAX, StabilizationClosure


def state(mesh):
    r, th, z = np.moveaxis(mesh.centers, -1, 0)
    n = 1e17*(1+.2*np.cos(th)*np.sin(np.pi*z/mesh.length_m)); T = 5.+np.cos(th)
    nu = np.full(mesh.shape, 3e7); B = np.zeros(mesh.shape+(3,)); B[..., 0] = .01; B[..., 1] = .002; B[..., 2] = .004
    Ji = np.zeros(mesh.shape+(3,)); Ji[..., 2] = 50.
    return n, T, nu, B, Ji


def solve(options, mesh=None):
    mesh = mesh or CylindricalMesh(3, 8, 8, .03, .05, .03)
    sol = HybridElectronCurrent(mesh, reconstruction='compatible_corner', compatible_options=options)
    system = sol.assemble(*state(mesh), 40.)
    return system, sol.solve_assembled(system, linear_solver='direct', rtol=1e-10, atol=1e-14)


class StabilizationClosureTests(unittest.TestCase):
    def test_zero_closure_is_bit_identical_to_default(self):
        a, ca = solve({}); b, cb = solve({'stabilization_closure': StabilizationClosure()})
        self.assertEqual((a.matrix != b.matrix).nnz, 0)
        np.testing.assert_array_equal(a.rhs, b.rhs)
        np.testing.assert_array_equal(ca.potential_V, cb.potential_V)

    def test_constant_scale_equals_stabilization_coefficient(self):
        theta = np.zeros(len(FEATURE_NAMES)); theta[0] = S_MAX*np.arctanh(np.log(3.)/S_MAX)
        _, c = solve({'stabilization_closure': StabilizationClosure(theta)}); _, s = solve({'stabilization': 3.})
        np.testing.assert_allclose(c.potential_V, s.potential_V, rtol=0, atol=1e-11)

    def test_random_closures_are_admissible(self):
        rng = np.random.default_rng(4)
        for _ in range(3):
            closure = StabilizationClosure(rng.normal(0, 2, len(FEATURE_NAMES)), rng.normal(0, 4, 3))
            _, cur = solve({'stabilization_closure': closure})
            a = cur.metadata['compatible_work_audit']; total = abs(a['compatible_constitutive_work_W'])
            self.assertLess(abs(a['compatible_identity_residual_W'])/total, 1e-10)
            self.assertLess(abs(a['closure_hall_force_W'])/total, 1e-12)
            self.assertGreaterEqual(a['closure_dissipation_force_W'], 0.)
            # The electrical split adds up to the audited stabilization work.
            np.testing.assert_allclose(a['closure_dissipation_electrical_W']+a['closure_hall_electrical_W'],
                                       a['stabilization_work_W'], rtol=1e-10, atol=1e-12*total)
            self.assertGreaterEqual(a['closure_log_scale_min'], -S_MAX); self.assertLessEqual(a['closure_log_scale_max'], S_MAX)

    def test_closure_term_vanishes_for_axial_fields(self):
        mesh = CylindricalMesh(3, 8, 8, .03, .05, .03)
        system, _ = solve({'stabilization_closure': StabilizationClosure()}, mesh)
        f = system.faces; R = system.corner_data['closure']['R']; z = mesh.centers[..., 2]
        for phi in (z, z**2):
            w = np.where(~f.radial_boundary, f.D@phi.ravel(), 0.)
            self.assertLess(np.linalg.norm(R@w), 1e-14*np.linalg.norm(w))

    def test_json_roundtrip_and_validation(self):
        c = StabilizationClosure(np.arange(len(FEATURE_NAMES))*.1, [1., -2., .5], name='x')
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'c.json'; path.write_text(json.dumps(c.to_dict()))
            back = StabilizationClosure.from_any(str(path))
        np.testing.assert_array_equal(back.theta, c.theta); np.testing.assert_array_equal(back.omega, c.omega)
        with self.assertRaises(ValueError):
            StabilizationClosure.from_any({**c.to_dict(), 'features': ['wrong']})
        with self.assertRaises(ValueError):
            StabilizationClosure([np.nan]*len(FEATURE_NAMES))
        with self.assertRaises(ValueError):
            solve({'stabilization': 0., 'stabilization_closure': c})


if __name__ == '__main__':
    unittest.main()
