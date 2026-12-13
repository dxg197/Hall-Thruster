"""Exact (Stokes) face-average magnetic source fields and the round-wire interior (2026-12-13)."""
import unittest

import numpy as np

from hallcyl.material_magnetics import (NativeMagnetostaticSolver, TabulatedBHMaterial, _face_areas,
    _flux_divergence, magnetic_face_positions, stokes_source_faces, winding_source_fields)
from hallcyl.mesh import CylindricalMesh
from hallcyl.windings import MU0, CircularWinding, fields_from_currents


def faces_from(mesh, potential):
    return stokes_source_faces(mesh, lambda p, axis: potential(p)[..., axis])


class StokesFaces(unittest.TestCase):
    mesh = CylindricalMesh(5, 8, 6, .02, .06, .05)

    def test_analytic_fields_are_exact_face_averages(self):
        m = self.mesh
        def uniform_bz(p): A = np.zeros(p.shape); A[..., 1] = .3*p[..., 0]/2; return A
        def btheta_over_r(p): A = np.zeros(p.shape); A[..., 2] = -.02*np.log(p[..., 0]); return A
        def br_over_r(p): A = np.zeros(p.shape); A[..., 1] = -.01*p[..., 2]/p[..., 0]; return A
        f = faces_from(m, uniform_bz)
        np.testing.assert_allclose(f['z'], .3, rtol=1e-14); self.assertEqual(np.abs(f['r']).max(), 0.)
        f = faces_from(m, btheta_over_r)
        logmean = .02*np.log(m.r_edges_m[1:]/m.r_edges_m[:-1])/m.dr_m
        np.testing.assert_allclose(f['theta'], np.broadcast_to(logmean[:, None, None], m.shape), rtol=1e-13)
        f = faces_from(m, br_over_r)
        np.testing.assert_allclose(f['r'], np.broadcast_to(.01/m.r_edges_m[:, None, None], f['r'].shape), rtol=1e-13)

    def test_fluxes_are_solenoidal_for_any_potential(self):
        rng = np.random.default_rng(3); k = rng.normal(size=(3, 3))
        def potential(p):
            r, t, z = p[..., 0], p[..., 1], p[..., 2]
            return np.stack([np.sin(40*r*k[c, 0]+3*t*0+z*30*k[c, 1])*np.cos(t+k[c, 2]) for c in range(3)], -1)
        f = faces_from(self.mesh, potential)
        flux = {key: f[key]*_face_areas(self.mesh)[key] for key in f}
        scale = max(np.abs(v).max() for v in flux.values())
        self.assertLess(np.abs(_flux_divergence(flux)).max()/scale, 1e-14)

    def test_permeable_segment_around_axial_current_is_exact(self):
        # Iron sector around an axial current, B_theta = mu0*c/r source (review repro).
        for mur in (30, 3000):
            mesh = CylindricalMesh(4, 12, 5, .02, .06, .05); c = 50.; th = mesh.theta_centers_rad
            sector = (th > 1.) & (th < 3.2); mu = np.where(sector, mur*MU0, MU0)
            Bt = 2*np.pi*c/np.sum(mesh.dtheta_rad/mu)
            edge = np.r_[0, np.cumsum((c-Bt/mu)*mesh.dtheta_rad)]; psi = .5*(edge[1:]+edge[:-1])
            source = np.zeros(mesh.shape+(3,)); source[..., 1] = MU0*c/mesh.centers_rtheta_z[..., 0]
            law = TabulatedBHMaterial([0, 1e8], [[0, mur*MU0*1e8]], [300], source='linear test law')
            mask = np.broadcast_to(sector[None, :, None], mesh.shape)
            bc = {'r_inner': psi[:, None], 'r_outer': psi[:, None], 'z_start': psi[None, :], 'z_end': psi[None, :]}
            faces = stokes_source_faces(mesh, lambda p, axis: -MU0*c*np.log(p[..., 0]) if axis == 2 else np.zeros(p.shape[:-1]))
            res = NativeMagnetostaticSolver(mesh).solve(source, law, mask, 300, boundary_correction_A=bc, source_face_B_T=faces)
            flux = res.face_flux_Wb['theta']/(np.log(mesh.r_edges_m[1:]/mesh.r_edges_m[:-1])*mesh.dz_m)[:, None, None]
            np.testing.assert_allclose(flux/Bt, 1., atol=1e-9)

    def test_winding_faces_match_dense_face_average(self):
        m = self.mesh; w = CircularWinding(.04, .07, 10, wire_radius_m=4e-4)
        src = winding_source_fields(m, [w], [3.])
        n = 40; s = (np.arange(n)+.5)/n; r = m.r_edges_m[:-1, None]+m.dr_m*s
        P = np.stack(np.broadcast_arrays(r[:, :, None], 0., m.z_edges_m[None, None, :]), -1).reshape(-1, 3)
        Bz = fields_from_currents([w], [3.], P)[0][:, 2].reshape(m.nr, n, m.nz+1)
        average = (Bz*r[:, :, None]).sum(1)/r.sum(1)[:, None]
        self.assertLess(np.abs(src.face_normal_B_T['z'][:, 0, :]-average).max()/np.abs(average).max(), 3e-5)


class WireInterior(unittest.TestCase):
    wire = CircularWinding(.04, 0., 3, wire_radius_m=1e-3)

    def test_default_rejects_and_interior_is_continuous(self):
        inside = np.array([[.04+.5e-3, 0., 0.]])
        with self.assertRaisesRegex(ValueError, 'exclusion tube'):
            self.wire.field_per_amp(inside)
        for angle in (0., 1., 2.5):
            unit = np.array([np.cos(angle), 0., np.sin(angle)])
            out = np.array([.04, 0., 0.])+1.0001e-3*unit; inn = np.array([.04, 0., 0.])+.9999e-3*unit
            bo, ao = self.wire.field_per_amp(out[None]); bi, ai = self.wire.field_per_amp(inn[None], interior='uniform_current')
            self.assertLess(np.linalg.norm(bo-bi)/np.linalg.norm(bo), 1e-5)
            self.assertLess(abs(ao[0, 1]-ai[0, 1])/abs(ao[0, 1]), 2e-4)

    def test_interior_self_field_slope(self):
        rho = np.array([.25e-3, .75e-3]); pts = np.stack([.04+rho, 0*rho, 0*rho], -1)
        b, _ = self.wire.field_per_amp(pts, interior='uniform_current')
        slope = (b[1, 2]-b[0, 2])/(rho[1]-rho[0])
        self.assertAlmostEqual(slope/(-MU0*3/(2*np.pi*1e-3**2)), 1., places=2)

    def test_winding_source_accepts_mesh_points_inside_wires(self):
        mesh = CylindricalMesh(4, 4, 4, .036, .044, .008, )
        w = CircularWinding(.04, .004, 2, wire_radius_m=1.5e-3)       # centre corner lies inside the wire
        src = winding_source_fields(mesh, [w], [1.])
        self.assertTrue(all(np.all(np.isfinite(v)) for v in src.face_normal_B_T.values()))
        flux = {k: src.face_normal_B_T[k]*_face_areas(mesh)[k] for k in src.face_normal_B_T}
        self.assertLess(np.abs(_flux_divergence(flux)).max()/max(np.abs(v).max() for v in flux.values()), 1e-14)


if __name__ == '__main__':
    unittest.main()
