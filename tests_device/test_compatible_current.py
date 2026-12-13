"""Work-compatible corner-flux current reconstruction (v8, opt-in).

Acceptance evidence required by the v7 assignment for a new current/force/
work formulation:
  * the discrete work identity between the local constitutive work density
    and the paired face-current ledger holds to roundoff (no rescaling);
  * the Hall (skew) tensor does exactly zero work at every corner,
    F.sigma_H.F = 0, and the symmetric part of the assembled operator is
    positive definite (F.sigma_s.F >= 0 in the discrete sense);
  * an unmagnetized problem reproduces the legacy two-point scheme;
  * a linear potential with a constant tilted tensor is reproduced exactly;
  * Boltzmann pressure equilibrium carries no electron current;
  * a uniform potential shift (gauge) changes no current;
  * the selected scheme is accepted by the device configuration.
"""
import unittest
import numpy as np

from hallcyl.constants import QE
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent


def _state(mesh, B=(.01, 0., .003), nu=3.7e7):
    n = np.full(mesh.shape, 1e17)
    T = np.full(mesh.shape, 5.)
    Bv = np.broadcast_to(B, mesh.shape + (3,)).copy()
    return n, T, np.full(mesh.shape, nu), Bv


class CompatibleCornerTests(unittest.TestCase):
    def setUp(self):
        self.mesh = CylindricalMesh(4, 12, 8, .03, .05, .03)
        self.solver = HybridElectronCurrent(self.mesh, reconstruction='compatible_corner')
        r, t, z = np.moveaxis(self.mesh.centers, -1, 0)
        self.n = 1e17 * (1 + .2 * np.cos(t) * np.sin(np.pi * z / self.mesh.length_m))
        self.T = 6 + .5 * np.sin(t) * np.sin(np.pi * z / self.mesh.length_m)
        self.nu = np.full(self.mesh.shape, 3e7)
        self.B = np.zeros(self.mesh.shape + (3,))
        self.B[..., 0] = .01 * .04 / r; self.B[..., 2] = .003
        self.Ji = np.zeros_like(self.B); self.Ji[..., 2] = QE * self.n * 1000.

    def test_exact_work_identity_and_zero_hall_work(self):
        result = self.solver.solve(self.n, self.T, self.nu, self.B, self.Ji, 80.)
        audit = result.metadata['compatible_work_audit']
        scale = abs(audit['paired_active_face_electron_work_W'])
        self.assertGreater(scale, 1.)
        self.assertLess(abs(audit['compatible_identity_residual_W']) / scale, 1e-11)
        self.assertLess(abs(audit['corner_hall_EE_work_W']) / scale, 1e-12)
        self.assertGreaterEqual(audit['stabilization_work_W'], -1e-12 * scale)
        self.assertLess(result.relative_current_residual, 1e-10)
        self.assertLess(abs(result.metadata['terminal_minus_face_work_W']) / scale, 1e-10)

    def test_symmetric_part_of_operator_is_positive_definite(self):
        mesh = CylindricalMesh(3, 8, 6, .03, .05, .03)
        solver = HybridElectronCurrent(mesh, reconstruction='compatible_corner')
        n, T, nu, B = _state(mesh, nu=1.5e7)  # Hall parameter ~120
        system = solver.assemble(n, T, nu, B, np.zeros_like(B), 50.)
        A = system.matrix.toarray()
        sym = .5 * (A + A.T)
        eig = np.linalg.eigvalsh(sym)
        self.assertGreater(eig.min(), 0.)

    def test_unmagnetized_problem_reproduces_legacy_two_point_scheme(self):
        # Uniform n and Te: the two schemes differ only in terminal pressure
        # closure, which is inactive here.
        n, T, nu, B = _state(self.mesh, B=(0., 0., 0.))
        Ji = np.zeros_like(B); Ji[..., 2] = 500. * (1 + .3 * np.cos(self.mesh.centers[..., 1]))
        legacy = HybridElectronCurrent(self.mesh).solve(n, T, nu, B, Ji, 40.)
        corner = self.solver.solve(n, T, nu, B, Ji, 40.)
        np.testing.assert_allclose(corner.potential_V, legacy.potential_V, rtol=0, atol=1e-9)
        self.assertAlmostEqual(corner.anode_current_A, legacy.anode_current_A, places=9)

    def test_linear_potential_with_tilted_tensor_is_exact(self):
        m = self.mesh
        n, T, nu, B = _state(m)
        sigma = HybridElectronCurrent(m).faces  # topology only
        from hallcyl.open_transport import electron_conductivity
        s = electron_conductivity(np.array(1e17), np.array(3.7e7), np.array([.01, 0., .003]))
        E = np.array([0., 0., 30. / m.length_m])
        je = s @ E
        f = self.solver.faces
        total = np.zeros(3); total[2] = 1000.
        ion_density = total - je
        ji = ion_density[f.axis] * f.area
        result = self.solver.solve(n, T, nu, B, np.zeros_like(B), 30., ion_face_current_A=f.split(ji))
        exact = 30. * (1 - m.centers[..., 2] / m.length_m)
        np.testing.assert_allclose(result.potential_V, exact, rtol=0, atol=1e-9)
        known = 1000. * np.pi * (m.r_outer_m**2 - m.r_inner_m**2)
        self.assertLess(abs(result.anode_current_A - known) / known, 1e-11)

    def test_boltzmann_equilibrium_carries_no_electron_current(self):
        m = self.mesh
        z = m.centers[..., 2]
        a = 40.
        n = 1e17 * np.exp(a * z)
        T = np.full(m.shape, 4.)
        nu = np.full(m.shape, 3e7)
        B = np.broadcast_to([.01, 0., .003], m.shape + (3,)).copy()
        # phi = T ln n + c: anode 0 V at z=0, cathode T*a*L at z=L.  A uniform
        # axial ion current is added because the relative continuity gate
        # cannot accept an exactly zero total current (see the v8 notes).
        ji = np.zeros_like(B); ji[..., 2] = 1000.
        result = self.solver.solve(n, T, nu, B, ji, 0., 4. * a * m.length_m)
        electron = self.solver.faces.flatten(result.electron_face_current_A)
        self.assertLess(np.max(np.abs(electron)), 1e-9)
        np.testing.assert_allclose(result.potential_V, 4. * a * z, rtol=0, atol=1e-9)
        known = 1000. * np.pi * (m.r_outer_m**2 - m.r_inner_m**2)
        self.assertAlmostEqual(result.anode_current_A, known, places=9)

    def test_uniform_potential_shift_changes_no_current(self):
        base = self.solver.solve(self.n, self.T, self.nu, self.B, self.Ji, 80., 0.)
        shifted = self.solver.solve(self.n, self.T, self.nu, self.B, self.Ji, 117., 37.)
        f = self.solver.faces
        np.testing.assert_allclose(f.flatten(shifted.total_face_current_A), f.flatten(base.total_face_current_A),
                                   rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(shifted.potential_V - 37., base.potential_V, rtol=0, atol=1e-8)

    def test_prescribed_wall_current_is_exported_and_balanced(self):
        f = self.solver.faces
        radial = np.zeros(f.nfaces)
        inner = f.radial_boundary & (f.left < 0)
        outer = f.radial_boundary & (f.right < 0)
        radial[inner] = .02 / inner.sum(); radial[outer] = .02 / outer.sum()  # net through-flow
        result = self.solver.solve(self.n, self.T, self.nu, self.B, self.Ji, 80.,
                                   radial_total_current_A=f.split(radial))
        total = f.flatten(result.total_face_current_A)
        np.testing.assert_allclose(total[f.radial_boundary], radial[f.radial_boundary], rtol=0, atol=1e-15)
        self.assertLess(np.max(np.abs(f.incidence @ total)), 1e-10 * np.max(np.abs(total)))

    def test_device_configuration_accepts_compatible_scheme(self):
        from hallcyl.device import DeviceConfig
        cfg = DeviceConfig(electron_current_reconstruction='compatible_corner').validate()
        self.assertEqual(cfg.electron_current_reconstruction, 'compatible_corner')
        with self.assertRaises(ValueError):
            HybridElectronCurrent(self.mesh, reconstruction='unknown_scheme')


if __name__ == '__main__':
    unittest.main()
