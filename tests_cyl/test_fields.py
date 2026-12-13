"""Verification of native cylindrical metrics, coupling, and field equations."""
import unittest
import numpy as np
from hallcyl.mesh import CylindricalMesh
from hallcyl.coupling import (deposit_charge, gather_scalar, gather_vector,
                              gather_potential_gradient, gather_electric_from_potential)
from hallcyl.fields import CylindricalPoisson, EPS0


class CylindricalMeshTests(unittest.TestCase):
    def test_exact_annular_volume_metrics_and_norm(self):
        mesh = CylindricalMesh(8, 12, 6, 0.02, 0.04, 0.03)
        self.assertEqual(mesh.shape, (8, 12, 6))
        self.assertEqual(mesh.centers.shape, (8, 12, 6, 3))
        expected = np.pi * (0.04**2 - 0.02**2) * 0.03
        self.assertAlmostEqual(np.sum(mesh.volumes_m3) / expected, 1.0, places=14)
        self.assertAlmostEqual(mesh.volume_weighted_l2(np.ones(mesh.shape)), 1.0, places=14)
        np.testing.assert_allclose(mesh.volumes_m3[:, 0, 0],
                                   mesh.r_centers_m * mesh.dr_m * mesh.dtheta_rad * mesh.dz_m,
                                   rtol=3e-15)
        np.testing.assert_allclose(mesh.theta_conductances_m,
                                   mesh.dz_m * np.log(mesh.r_edges_m[1:] / mesh.r_edges_m[:-1]) / mesh.dtheta_rad)
        np.testing.assert_allclose(mesh.radial_conductances_m[[0, -1]],
                                   2 * mesh.radial_face_areas_m2[[0, -1]] / mesh.dr_m)

    def test_invalid_mesh_rejected(self):
        for arguments in [(1, 8, 4, 0.02, 0.04, 0.03),
                          (4, 2, 4, 0.02, 0.04, 0.03),
                          (4, 8, 2, 0.02, 0.04, 0.03),
                          (4, 8, 4, 0.0, 0.04, 0.03),
                          (4, 8, 4, 0.04, 0.02, 0.03),
                          (4, 8, 4, 0.02, np.inf, 0.03)]:
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                CylindricalMesh(*arguments)


class CylindricalCouplingTests(unittest.TestCase):
    def setUp(self):
        self.mesh = CylindricalMesh(7, 10, 6, 0.02, 0.04, 0.03)
        self.rng = np.random.default_rng(316)
        count = 600
        self.positions = np.column_stack([
            np.sqrt(self.rng.uniform(self.mesh.r_inner_m**2, self.mesh.r_outer_m**2, count)),
            self.rng.uniform(-2 * np.pi, 6 * np.pi, count),
            self.rng.uniform(-self.mesh.length_m, 2 * self.mesh.length_m, count)])

    def test_charge_conservation_and_uniform_physical_inventory(self):
        charges = -self.rng.uniform(0.5, 2, len(self.positions)) * 1e-13
        rho = deposit_charge(self.mesh, self.positions, charges)
        self.assertAlmostEqual(self.mesh.integrate(rho) / charges.sum(), 1.0, places=14)
        # A uniform density on a uniform-r grid requires radius-dependent
        # particle weights. One cell-center macro represents its exact volume.
        centers = self.mesh.centers.reshape(-1, 3)
        target_rho = -2.3e-4
        cell_charges = target_rho * self.mesh.volumes_m3.ravel()
        uniform = deposit_charge(self.mesh, centers, cell_charges)
        np.testing.assert_allclose(uniform, target_rho, rtol=8e-15)

    def test_periodic_wrap_and_radial_clamping(self):
        charges = -np.ones(len(self.positions)) * 1e-13
        rho = deposit_charge(self.mesh, self.positions, charges)
        shifted = self.positions + np.array([0, 4 * np.pi, -3 * self.mesh.length_m])
        wrapped = deposit_charge(self.mesh, shifted, charges)
        np.testing.assert_allclose(wrapped, rho, atol=np.max(np.abs(rho))*4e-14)
        wall = np.array([[self.mesh.r_inner_m, 0, 0], [self.mesh.r_outer_m, 0, 0]])
        deposited = deposit_charge(self.mesh, wall, [1.0, 2.0]) * self.mesh.volumes_m3
        self.assertAlmostEqual(deposited[0].sum(), 1.0, places=14)
        self.assertAlmostEqual(deposited[-1].sum(), 2.0, places=14)
        np.testing.assert_array_equal(deposited[1:-1], 0)

    def test_volume_weighted_adjoint_and_vector_gather(self):
        charges = self.rng.normal(size=len(self.positions)) * 1e-12
        scalar = self.rng.normal(size=self.mesh.shape)
        rho = deposit_charge(self.mesh, self.positions, charges)
        grid_pairing = self.mesh.integrate(rho * scalar)
        particle_pairing = np.sum(charges * gather_scalar(self.mesh, scalar, self.positions))
        np.testing.assert_allclose(grid_pairing, particle_pairing, rtol=3e-14)
        vector = np.stack([scalar, 2*scalar, -scalar], axis=-1)
        gathered = gather_vector(self.mesh, vector, self.positions)
        np.testing.assert_allclose(gathered[:, 1], 2*gathered[:, 0], rtol=3e-15)
        np.testing.assert_allclose(gathered[:, 2], -gathered[:, 0], rtol=3e-15)

    def test_outside_radial_domain_rejected(self):
        invalid = self.positions.copy()
        invalid[0, 0] = self.mesh.r_inner_m - 1e-6
        with self.assertRaisesRegex(ValueError, "annulus"):
            deposit_charge(self.mesh, invalid, -1e-12)
        with self.assertRaisesRegex(ValueError, "annulus"):
            gather_scalar(self.mesh, np.ones(self.mesh.shape), invalid)

    def test_potential_gradient_radial_clamp_and_knot_convention(self):
        mesh = self.mesh
        # Linear phi(r) has unit radial gradient inside the center interval,
        # zero in the clamped layers, and the mean of one-sided slopes at its
        # two transition knots. Interior knot slopes agree and remain one.
        radial = [mesh.r_inner_m, mesh.r_centers_m[0], mesh.r_centers_m[2],
                  0.5*(mesh.r_centers_m[2]+mesh.r_centers_m[3]),
                  mesh.r_centers_m[-1], mesh.r_outer_m]
        positions = np.column_stack([radial, np.full(6, 0.2), np.full(6, 0.01)])
        gradient = gather_potential_gradient(mesh, mesh.centers[..., 0], positions)
        np.testing.assert_allclose(gradient[:, 0], [0, 0.5, 1, 1, 0.5, 0], atol=3e-14)
        np.testing.assert_allclose(gradient[:, 1:], 0, atol=3e-14)

    def test_particle_electric_force_matches_full_field_energy_virtual_work(self):
        mesh = self.mesh
        count = 160
        # Keep every particle away from knots and clamp transitions so the
        # continuous derivative of the CIC interpolant is uniquely defined.
        lower = np.column_stack([self.rng.integers(0, mesh.nr-1, count),
                                  self.rng.integers(0, mesh.ntheta-1, count),
                                  self.rng.integers(0, mesh.nz-1, count)])
        fraction = self.rng.uniform(0.2, 0.8, (count, 3))
        positions = np.column_stack([
            mesh.r_centers_m[0]+(lower[:, 0]+fraction[:, 0])*mesh.dr_m,
            mesh.theta_centers_rad[0]+(lower[:, 1]+fraction[:, 1])*mesh.dtheta_rad,
            mesh.z_centers_m[0]+(lower[:, 2]+fraction[:, 2])*mesh.dz_m])
        charges = -self.rng.uniform(0.5, 2, count)*1e-13
        background = -charges.sum()/mesh.volume_m3
        solver = CylindricalPoisson(mesh)
        field = solver.solve(deposit_charge(mesh, positions, charges)+background)
        electric = gather_electric_from_potential(mesh, field.potential_V, positions)
        h = 1e-5*min(mesh.dr_m, mesh.r_inner_m*mesh.dtheta_rad, mesh.dz_m)
        for axis in range(3):
            direction = np.sign(electric[:, axis])
            displacement = np.zeros_like(positions)
            displacement[:, axis] = h*direction
            if axis == 1:
                displacement[:, axis] /= positions[:, 0]
            plus = solver.solve(deposit_charge(mesh, positions+displacement, charges)+background).field_energy_J
            minus = solver.solve(deposit_charge(mesh, positions-displacement, charges)+background).field_energy_J
            measured_derivative = (plus-minus)/(2*h)
            expected_derivative = -np.sum(charges*electric[:, axis]*direction)
            with self.subTest(axis=axis):
                np.testing.assert_allclose(measured_derivative, expected_derivative, rtol=2e-7)


class CylindricalFieldTests(unittest.TestCase):
    def test_integrated_operator_is_symmetric_positive_definite(self):
        mesh = CylindricalMesh(3, 4, 3, 0.02, 0.04, 0.03)
        operator = CylindricalPoisson(mesh).matrix.toarray()
        np.testing.assert_array_equal(operator, operator.T)
        self.assertGreater(np.linalg.eigvalsh(operator)[0], 0)

    def test_nonneutral_charge_boundary_flux_and_energy(self):
        mesh = CylindricalMesh(8, 12, 6, 0.02, 0.04, 0.03)
        rho = np.full(mesh.shape, 1.1e-5)
        solution = CylindricalPoisson(mesh).solve(rho)
        self.assertGreater(np.min(solution.potential_V), 0)
        self.assertAlmostEqual(solution.net_charge_C / (1.1e-5 * mesh.volume_m3), 1, places=14)
        self.assertAlmostEqual(solution.boundary_flux_C / solution.net_charge_C, 1, places=13)
        self.assertLess(solution.relative_gauss_residual, 5e-13)
        charge_energy = 0.5 * mesh.integrate(rho * solution.potential_V)
        self.assertAlmostEqual(solution.field_energy_J / charge_energy, 1.0, places=13)
        self.assertGreater(solution.field_energy_J, 0)

    def test_coaxial_potential_field_and_energy_converge(self):
        potential_errors, field_errors, energy_errors = [], [], []
        for nr in [8, 16, 32]:
            mesh = CylindricalMesh(nr, 8, 4, 0.02, 0.04, 0.03)
            result = CylindricalPoisson(mesh, inner_potential_V=100, outer_potential_V=-25).solve(np.zeros(mesh.shape))
            r = mesh.centers[..., 0]
            phi_exact = 100 - 125*np.log(r/mesh.r_inner_m)/np.log(mesh.r_outer_m/mesh.r_inner_m)
            er_exact = 125/(r*np.log(mesh.r_outer_m/mesh.r_inner_m))
            energy_exact = np.pi * EPS0 * mesh.length_m * 125**2 / np.log(mesh.r_outer_m/mesh.r_inner_m)
            potential_errors.append(mesh.volume_weighted_l2(result.potential_V-phi_exact)/mesh.volume_weighted_l2(phi_exact))
            field_errors.append(mesh.volume_weighted_l2(result.electric_rtheta_z_V_m[..., 0]-er_exact)/mesh.volume_weighted_l2(er_exact))
            energy_errors.append(abs(result.field_energy_J/energy_exact-1))
            self.assertLess(result.relative_gauss_residual, 5e-13)
            self.assertLess(abs(result.boundary_flux_C)/abs(result.outer_boundary_flux_C), 5e-12)
            self.assertLess(np.max(np.abs(result.electric_rtheta_z_V_m[..., 1:])), 1e-7)
        for errors in [potential_errors, field_errors, energy_errors]:
            self.assertLess(errors[1], 0.28*errors[0])
            self.assertLess(errors[2], 0.28*errors[1])
        self.assertLess(potential_errors[-1], 4e-4)
        self.assertLess(field_errors[-1], 1e-4)

    def test_three_dimensional_manufactured_solution_converges(self):
        potential_errors, field_errors = [], []
        for n in [4, 8, 12]:
            mesh = CylindricalMesh(n, 2*n, n, 0.02, 0.04, 0.03)
            r, theta, z = np.moveaxis(mesh.centers, -1, 0)
            width = mesh.r_outer_m - mesh.r_inner_m
            k = 2*np.pi/mesh.length_m
            mode = 1
            radial = 10*(r-mesh.r_inner_m)*(mesh.r_outer_m-r)/width**2
            radial_derivative = 10*(mesh.r_inner_m+mesh.r_outer_m-2*r)/width**2
            phi_exact = radial*np.cos(mode*theta)*np.cos(k*z)
            # Continuous analytic Laplacian, independent of the discrete matrix.
            laplacian = (-20/width**2 + radial_derivative/r
                         - mode**2*radial/r**2 - k**2*radial)*np.cos(mode*theta)*np.cos(k*z)
            rho = -EPS0*laplacian
            result = CylindricalPoisson(mesh).solve(rho)
            electric_exact = np.stack([-radial_derivative*np.cos(mode*theta)*np.cos(k*z),
                                        mode*radial/r*np.sin(mode*theta)*np.cos(k*z),
                                        k*radial*np.cos(mode*theta)*np.sin(k*z)], axis=-1)
            potential_errors.append(mesh.volume_weighted_l2(result.potential_V-phi_exact)/mesh.volume_weighted_l2(phi_exact))
            field_errors.append(mesh.volume_weighted_l2(result.electric_rtheta_z_V_m-electric_exact)/mesh.volume_weighted_l2(electric_exact))
            self.assertLess(result.relative_gauss_residual, 5e-13)
        for errors in [potential_errors, field_errors]:
            self.assertLess(errors[1], 0.28*errors[0])
            self.assertLess(errors[2], 0.48*errors[1])
        self.assertLess(potential_errors[-1], 0.02)
        self.assertLess(field_errors[-1], 0.025)

    def test_gauss_with_unequal_conductor_potentials_and_reusable_solve(self):
        mesh = CylindricalMesh(6, 9, 5, 0.02, 0.04, 0.03)
        rho = np.random.default_rng(56).normal(size=mesh.shape) * 1e-5 + 4e-6
        solver = CylindricalPoisson(mesh, inner_potential_V=3.0, outer_potential_V=-2.0)
        result = solver.solve(rho)
        self.assertLess(result.relative_gauss_residual, 2e-13)
        self.assertLess(abs(result.boundary_flux_minus_charge_C)/mesh.integrate(np.abs(rho)), 2e-13)
        # Physical face-flux telescoping is an independent global charge check;
        # neither prescribed potentials nor total charge are subtracted away.
        outward_charge = EPS0 * np.sum(result.electric_flux_r_Vm[-1] - result.electric_flux_r_Vm[0])
        self.assertAlmostEqual(outward_charge/mesh.integrate(rho), 1, places=12)
        zero = solver.solve(np.zeros(mesh.shape))
        self.assertLess(zero.relative_gauss_residual, 2e-13)
        self.assertGreater(zero.field_energy_J, 0)

    def test_zero_solution_and_invalid_inputs(self):
        mesh = CylindricalMesh(4, 8, 4, 0.02, 0.04, 0.03)
        solver = CylindricalPoisson(mesh)
        result = solver.solve(np.zeros(mesh.shape))
        np.testing.assert_array_equal(result.potential_V, 0)
        np.testing.assert_array_equal(result.electric_rtheta_z_V_m, 0)
        self.assertEqual(result.relative_gauss_residual, 0)
        self.assertEqual(result.field_energy_J, 0)
        with self.assertRaises(ValueError):
            solver.solve(np.ones((4, 4, 4)))
        with self.assertRaises(ValueError):
            solver.solve(np.full(mesh.shape, np.nan))
        with self.assertRaises(ValueError):
            CylindricalPoisson(mesh, inner_potential_V=np.inf)


if __name__ == "__main__":
    unittest.main()
