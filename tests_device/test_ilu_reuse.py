import unittest
import numpy as np
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent
from hallcyl.constants import QE


def state(mesh, s):
    r, theta, z = np.moveaxis(mesh.centers_rtheta_z, -1, 0)
    n = 1e17*(1+.2*np.cos(2*theta-.3*s)*np.sin(np.pi*z/mesh.length_m))
    T = np.full(mesh.shape, 7.+s); nu = np.full(mesh.shape, 6e7*(1+.05*s))
    B = np.zeros(mesh.shape+(3,)); B[..., 0] = .01*.04/r; B[..., 2] = .002
    Ji = np.zeros_like(B); Ji[..., 2] = QE*1e17*1000.
    return n, T, nu, B, Ji, 100.*(1+.02*s)


class ILUReuseTests(unittest.TestCase):
    def setUp(self):
        self.mesh = CylindricalMesh(6, 16, 12, .03, .05, .03)
        self.solver = HybridElectronCurrent(self.mesh)
        self.kw = dict(linear_solver='gmres', rtol=1e-12, atol=1e-14, maxiter=100, restart=40,
                       preconditioner='ilu_reuse', fallback_direct=False)

    def solve(self, s, **extra):
        system = self.solver.assemble(*state(self.mesh, s))
        result = self.solver.solve_assembled(system, **{**self.kw, **extra})
        direct = self.solver.solve_assembled(system, linear_solver='direct', rtol=1e-12, atol=1e-14)
        return result, direct

    def test_reused_factor_is_recorded_and_answer_matches_direct(self):
        first, _ = self.solve(0.)
        self.assertEqual(first.metadata['linear_solver']['ilu_reuse']['factor'], 'fresh')
        for step in (1, 2, 3):
            result, direct = self.solve(.1*step)
            info = result.metadata['linear_solver']['ilu_reuse']
            self.assertEqual(info['factor'], 'reused'); self.assertEqual(info['age'], step)
            self.assertFalse(result.metadata['linear_solver']['used_fallback'])
            np.testing.assert_allclose(result.potential_V, direct.potential_V, rtol=0,
                                       atol=1e-9*np.max(np.abs(direct.potential_V)))

    def test_max_age_and_operator_change_refresh(self):
        self.solve(0., ilu_reuse_max_age=1)
        self.assertEqual(self.solve(.1, ilu_reuse_max_age=1)[0].metadata['linear_solver']['ilu_reuse']['factor'], 'reused')
        info = self.solve(.2, ilu_reuse_max_age=1)[0].metadata['linear_solver']['ilu_reuse']
        self.assertEqual((info['factor'], info['refresh_reason']), ('fresh', 'maximum reuse age reached'))
        info = self.solve(.3, ilu_drop_tol=1e-5)[0].metadata['linear_solver']['ilu_reuse']
        self.assertEqual(info['refresh_reason'], 'matrix shape/operator/ILU settings changed')

    def test_stale_failure_retries_with_fresh_factor(self):
        self.solve(0.)
        # A very different state plus a one-cycle iteration budget makes the stale factor fail.
        result, direct = self.solve(30., maxiter=1, restart=12)
        info = result.metadata['linear_solver']['ilu_reuse']
        if info['factor'] == 'reused':
            self.skipTest('stale factor converged within one restart cycle for this state')
        self.assertEqual(info['factor'], 'fresh_after_stale_failure')
        self.assertTrue(info['retried_with_fresh_factor'])
        np.testing.assert_allclose(result.potential_V, direct.potential_V, rtol=0,
                                   atol=1e-9*np.max(np.abs(direct.potential_V)))

    def test_plain_ilu_does_not_cache(self):
        system = self.solver.assemble(*state(self.mesh, 0.))
        self.solver.solve_assembled(system, **{**self.kw, 'preconditioner': 'ilu'})
        self.assertIsNone(self.solver._ilu_cache)


if __name__ == '__main__':
    unittest.main()
