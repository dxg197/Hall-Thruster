"""Regression tests for the 2026-12-13 full-code review fixes."""
import json
import unittest
from pathlib import Path

import numpy as np

from hallcyl.constants import ME, QE
from hallcyl.device import DeviceConfig, run_device
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent
from hallcyl.plume import plume_diagnostics

ROOT = Path(__file__).resolve().parents[1]
BASE = json.loads((ROOT/'configs_device/boundary_current_v7.json').read_text())


def uniform_state(mesh, B=(0., 0., .01), nu=1e8):
    n = np.full(mesh.shape, 1e17); T = np.full(mesh.shape, 5.); nus = np.full(mesh.shape, nu)
    Bv = np.broadcast_to(np.asarray(B, float), mesh.shape+(3,)).copy()
    return n, T, nus, Bv, np.zeros(mesh.shape+(3,))


class TransportFixes(unittest.TestCase):
    def test_azimuthal_hall_guard(self):
        mesh = CylindricalMesh(4, 3, 6, .03, .05, .03)
        nu = QE*.01/(ME*5.)                                  # beta_theta = 5
        for method in ('legacy', 'boundary_constrained'):
            with self.assertRaisesRegex(ValueError, 'Azimuthal Hall parameter'):
                HybridElectronCurrent(mesh, reconstruction=method).assemble(*uniform_state(mesh, (0, .01, 0), nu), 30.)
        sol = HybridElectronCurrent(mesh, reconstruction='compatible_corner')
        cur = sol.solve(*uniform_state(mesh, (0, .01, 0), nu), 30.)
        self.assertTrue(-1. <= cur.potential_V.min() and cur.potential_V.max() <= 31.)

    def test_equipotential_state_is_accepted(self):
        mesh = CylindricalMesh(3, 8, 6, .03, .05, .03)
        for method in ('legacy', 'boundary_constrained', 'compatible_corner'):
            cur = HybridElectronCurrent(mesh, reconstruction=method).solve(*uniform_state(mesh), 30., 30.)
            np.testing.assert_allclose(cur.potential_V, 30., atol=1e-9)

    def test_ilu_reuse_reuses_with_compatible_corner(self):
        mesh = CylindricalMesh(3, 8, 6, .03, .05, .03)
        sol = HybridElectronCurrent(mesh, reconstruction='compatible_corner')
        factors = []
        for k in range(3):
            n, T, nu, B, Ji = uniform_state(mesh, (.01, 0, .002*(1+.01*k)))
            n = n*(1+.1*np.cos(mesh.centers[..., 1]+.01*k))
            cur = sol.solve(n, T, nu, B, Ji, 30., linear_solver='gmres', preconditioner='ilu_reuse')
            factors.append(cur.metadata['linear_solver']['ilu_reuse']['factor'])
        self.assertEqual(factors[0], 'fresh'); self.assertIn('reused', factors[1:])

    def test_compatible_wall_cells_carry_uniform_axial_current(self):
        mesh = CylindricalMesh(4, 8, 6, .03, .05, .03)
        sol = HybridElectronCurrent(mesh, reconstruction='compatible_corner')
        cur = sol.solve(*uniform_state(mesh), 30.)
        f = sol.faces; Iz = np.asarray(f.flatten(cur.electron_face_current_A))[f.slices['z']].reshape(f.shapes['z'])
        area = (mesh.r_edges_m[1:]**2-mesh.r_edges_m[:-1]**2)/2*mesh.dtheta_rad
        Jz = Iz[:, :, mesh.nz//2]/area[:, None]
        np.testing.assert_allclose(Jz/Jz.mean(), 1., atol=1e-10)


class DeviceFixes(unittest.TestCase):
    def test_snapshots_accumulate_between_snapshots(self):
        cfg = DeviceConfig(**{**BASE, 'steps': 4, 'snapshot_every': 2}); cfg.validate()
        s = run_device(cfg)['snapshots']
        mesh = CylindricalMesh(cfg.nr, cfg.ntheta, cfg.nz, cfg.r_inner_m, cfg.r_outer_m, cfg.length_m)
        N = s['n_ion_m3']*mesh.volumes_m3
        for t in (1, 2):
            fr, ft, fz = s['ion_face_r_atoms'][t], s['ion_face_theta_atoms'][t], s['ion_face_z_atoms'][t]
            div = (fr[1:]-fr[:-1])+(ft-np.roll(ft, 1, axis=1))+(fz[:, :, 1:]-fz[:, :, :-1])
            np.testing.assert_allclose(N[t-1]-div+s['ionized_atoms_cells'][t], N[t], rtol=0, atol=1e-12*N.max())

    def test_thrust_includes_injector_and_single_step_window(self):
        cfg = DeviceConfig(**{**BASE, 'steps': 4}); cfg.validate()
        t = run_device(cfg)['metadata']['thrust']
        self.assertAlmostEqual(t['second_half_mean_thrust_N']-t['channel_force_on_gas_N'], t['injected_gas_momentum_flux_N'], delta=1e-15)
        self.assertNotIn('injected_gas', t['components_N'])
        cfg = DeviceConfig(**{**BASE, 'steps': 1}); cfg.validate()
        t = run_device(cfg)['metadata']['thrust']
        self.assertGreater(t['averaging_window_s'][1]-t['averaging_window_s'][0], 0.)
        self.assertGreater(t['anode_mass_flow_kg_s'], 0.)


class PlumeFixes(unittest.TestCase):
    def test_backward_beam_is_not_collimated(self):
        w = np.ones(4)*1e9; pos = np.tile([.04, 0., .03], (4, 1))
        back = np.tile([0., 0., -1e4], (4, 1))
        out = plume_diagnostics(w, pos, back, 1e-8)
        self.assertIsNone(out['divergence_efficiency'])
        self.assertEqual(sum(out['far_field_current_density_A_m2']), 0.)
        mixed = np.array([[0, 0, 1e4], [0, 0, -1e4], [0, 0, -1e4], [0, 0, -1e4]], float)
        self.assertEqual(plume_diagnostics(w, pos, mixed, 1e-8)['divergence_efficiency'], 0.)
        fwd = np.tile([0., 0., 1e4], (4, 1))
        self.assertAlmostEqual(plume_diagnostics(w, pos, fwd, 1e-8)['divergence_efficiency'], 1.)


class MagneticsFixes(unittest.TestCase):
    def test_empty_cached_target(self):
        from hallcyl.current_graph import ConservativeCurrentGraph
        from hallcyl.open_transport import OpenCylindricalFaces
        mesh = CylindricalMesh(3, 8, 4, .03, .05, .03); faces = OpenCylindricalFaces(mesh)
        graph = ConservativeCurrentGraph(faces)
        cur = HybridElectronCurrent(mesh).solve(*uniform_state(mesh), 30.)
        out = graph.field(cur.total_face_current_A, np.zeros((0, 8, 2, 3)), cache_response=True)
        self.assertIsNotNone(out)


if __name__ == '__main__':
    unittest.main()
