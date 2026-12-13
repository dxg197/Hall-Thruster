"""Optional JAX checks; explicitly skipped when JAX is not installed."""
import importlib.util
import unittest
import numpy as np
from hallcyl.mesh import CylindricalMesh
from hallcyl.fields import CylindricalPoisson, EPS0
from hallcyl.jax_solver import JaxCylindricalPoisson, make_jax_potential_solver

JAX_AVAILABLE = importlib.util.find_spec("jax") is not None


def analytic_source(mesh):
    r, theta, z = np.moveaxis(mesh.centers, -1, 0)
    width = mesh.r_outer_m-mesh.r_inner_m
    f = 10*(r-mesh.r_inner_m)*(mesh.r_outer_m-r)/width**2
    fp = 10*(mesh.r_inner_m+mesh.r_outer_m-2*r)/width**2
    fpp = -20/width**2
    m, k = 2, 2*np.pi/mesh.length_m
    mode = np.cos(m*theta)*np.cos(k*z)
    rho = -EPS0*((fpp+fp/r)*(0.25+mode)-(m**2/r**2+k**2)*f*mode)
    return rho, f*(0.25+mode)


@unittest.skipUnless(JAX_AVAILABLE, "Optional JAX backend not installed; install the [jax] extra to run these tests")
class JaxPoissonTests(unittest.TestCase):
    def setUp(self):
        self.mesh = CylindricalMesh(6, 12, 8, 0.02, 0.04, 0.03)

    def test_matrix_free_operator_matches_integrated_scipy_matrix(self):
        operators = make_jax_potential_solver(self.mesh, dtype="float64")
        phi = np.random.default_rng(6).normal(size=self.mesh.shape)
        matrix = CylindricalPoisson(self.mesh).matrix
        expected = (matrix@phi.ravel()).reshape(self.mesh.shape)
        measured = np.asarray(operators.apply_operator(phi))
        np.testing.assert_allclose(measured, expected, rtol=2e-14, atol=2e-16)

    def test_float64_nonaxisymmetric_source_gauss_and_global_flux(self):
        rho, exact = analytic_source(self.mesh)
        reference = CylindricalPoisson(self.mesh).solve(rho)
        result = JaxCylindricalPoisson(self.mesh, dtype="float64", rtol=1e-11).solve(rho)
        error = self.mesh.volume_weighted_l2(result.potential_V-reference.potential_V)/self.mesh.volume_weighted_l2(reference.potential_V)
        self.assertLess(error, 1e-9)
        self.assertLess(result.relative_gauss_residual, 3e-11)
        self.assertLess(abs(result.boundary_flux_minus_charge_C)/self.mesh.integrate(np.abs(rho)), 3e-11)
        etheta = -(np.roll(result.potential_V, -1, axis=1)-np.roll(result.potential_V, 1, axis=1))/(2*self.mesh.r_centers_m[:, None, None]*self.mesh.dtheta_rad)
        self.assertGreater(self.mesh.volume_weighted_l2(etheta), 1.0)
        self.assertTrue(result.converged)
        self.assertEqual(result.metadata['device_array_dtype'], 'float64')

    def test_float32_nonzero_conductors_matches_reference(self):
        rho, _exact = analytic_source(self.mesh)
        reference = CylindricalPoisson(self.mesh, inner_potential_V=2, outer_potential_V=-1).solve(rho)
        result = JaxCylindricalPoisson(self.mesh, inner_potential_V=2, outer_potential_V=-1, dtype="float32").solve(rho)
        error = self.mesh.volume_weighted_l2(result.potential_V-reference.potential_V)/self.mesh.volume_weighted_l2(reference.potential_V)
        self.assertLess(error, 2e-4)
        self.assertLess(result.relative_residual, result.accepted_relative_residual)
        self.assertEqual(result.metadata['device_array_dtype'], 'float32')

    def test_exhausted_cg_is_rejected_by_actual_residual(self):
        rho = np.random.default_rng(82).normal(size=self.mesh.shape)*1e-5
        solver = JaxCylindricalPoisson(self.mesh, dtype="float64", rtol=1e-12, maxiter=1)
        with self.assertRaisesRegex(RuntimeError, "checked residual"):
            solver.solve(rho)
        result = solver.solve(rho, raise_on_nonconvergence=False)
        self.assertFalse(result.converged)
        self.assertGreater(result.relative_residual, result.accepted_relative_residual)

    def test_zero_rhs_and_potential_amplitude_derivative(self):
        import jax
        import jax.numpy as jnp
        rho, _exact = analytic_source(self.mesh)
        solver = JaxCylindricalPoisson(self.mesh, dtype="float64", rtol=1e-11)
        zero = solver.solve(np.zeros(self.mesh.shape))
        np.testing.assert_array_equal(zero.potential_V, 0)
        rho_jax = jnp.asarray(rho)
        def objective(amplitude):
            potential = solver.solve_potential_jax(amplitude*rho_jax)
            return jnp.sum(potential**2)
        derivative = float(jax.jit(jax.grad(objective))(1.0))
        expected = 2*float(objective(1.0))
        self.assertAlmostEqual(derivative/expected, 1.0, places=8)


if __name__ == "__main__":
    unittest.main()
