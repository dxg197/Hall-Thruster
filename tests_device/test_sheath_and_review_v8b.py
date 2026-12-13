"""Regression tests for the time-averaged wall sheath and the remaining review fixes (2026-12-13)."""
import json
import unittest
from pathlib import Path

import numpy as np

import hallcyl.device as device_module
from hallcyl.boundary_energy import BOHM_EDGE_DENSITY_FACTOR, bohm_ion_current, floating_wall_coefficients
from hallcyl.constants import ME, QE
from hallcyl.device import DeviceConfig, run_device
from hallcyl.electromagnetics import CylindricalDEC, gather_magnetic_field
from hallcyl.material_magnetics import MU0, TabulatedBHMaterial
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent
from hallcyl.particles import XENON_MASS_KG

ROOT = Path(__file__).resolve().parents[1]
BASE = json.loads((ROOT/'configs_device/boundary_current_v7.json').read_text())


class SheathClosure(unittest.TestCase):
    def setUp(self):
        self.ion = np.array([0., 2e-4, 5e-3]); self.ne = np.full(3, 1e17); self.te = np.full(3, 8.)
        self.area = np.full(3, 1e-5)

    def test_default_drive_is_the_ion_current(self):
        a = floating_wall_coefficients(self.ion, self.ne, self.te, self.area, secondary_yield=.2)
        b = floating_wall_coefficients(self.ion, self.ne, self.te, self.area, secondary_yield=.2,
                                       sheath_current_A=self.ion)
        for name in ('log_current_ratio', 'coefficient_W_eV', 'constant_W'):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))

    def test_bohm_drive_gives_classical_floating_drop_and_paired_energy(self):
        gamma = .2; mi = XENON_MASS_KG-ME
        bohm = bohm_ion_current(self.ne, self.te, self.area, mi)
        c = floating_wall_coefficients(self.ion, self.ne, self.te, self.area, secondary_yield=gamma,
                                       sheath_current_A=bohm)
        classical = np.log((1-gamma)*np.sqrt(mi/(2*np.pi*ME))/BOHM_EDGE_DENSITY_FACTOR)
        np.testing.assert_allclose(c.log_current_ratio[1:], classical, rtol=1e-13)
        self.assertEqual(c.coefficient_W_eV[0], 0.)                   # no ions, no exchange
        ex = c.evaluate(self.te, 1e-9)
        np.testing.assert_allclose(ex.ion_sheath_work_J, self.ion*1e-9*classical*self.te, rtol=1e-13)
        self.assertLess(abs(ex.exchange_residual_J), 1e-25)

    def test_drive_must_cover_arriving_ions(self):
        with self.assertRaisesRegex(ValueError, 'positive where ions arrive'):
            floating_wall_coefficients(self.ion, self.ne, self.te, self.area, sheath_current_A=np.zeros(3))

    def test_device_modes_and_validation(self):
        with self.assertRaisesRegex(ValueError, 'wall_sheath_current'):
            DeviceConfig(**{**BASE, 'wall_sheath_current': 'bogus'}).validate()
        with self.assertRaisesRegex(ValueError, 'averaging_time'):
            DeviceConfig(**{**BASE, 'wall_sheath_averaging_time_s': 0.}).validate()
        self.assertEqual(DeviceConfig().wall_sheath_current, 'bohm')
        out = {}
        for mode in ('bohm', 'time_averaged', 'per_step'):
            # 24 steps so that ions reach the walls (4 steps had none, which made this test vacuous).
            r = run_device(DeviceConfig(**{**BASE, 'steps': 24, 'magnetic_refresh_every': 10**6,
                                           'wall_sheath_current': mode}))
            md = r['metadata']; out[mode] = md['maxima']
            self.assertGreater(len(r['impacts']), 0)
            self.assertLess(abs(md['totals']['wall_exchange_residual_J']), 1e-20)
            json.dumps(md, allow_nan=False)
        averaged, shot = out['time_averaged'], out['per_step']
        # A Bohm-initialized, pre-hit average stays near the classical drop (5.55 Te at gamma=0.2);
        # the per-step shot current gives a much smaller drop.
        self.assertGreater(averaged['wall_sheath_log_ratio_min'], 4.5)
        self.assertLess(averaged['wall_sheath_log_ratio_max'], 6.5)
        self.assertLess(shot['wall_sheath_log_ratio_min'], averaged['wall_sheath_log_ratio_min']-1.)
        # Classical default: one drop for given gamma, independent of the wall ion statistics.
        self.assertAlmostEqual(out['bohm']['wall_sheath_log_ratio_min'], out['bohm']['wall_sheath_log_ratio_max'], places=9)
        self.assertGreater(out['bohm']['wall_sheath_log_ratio_min'], 4.5)

class ReviewFixes(unittest.TestCase):
    def test_legacy_theta_faces_are_exact_for_axisymmetric_radial_field(self):
        for nt in (3, 8):
            mesh = CylindricalMesh(4, nt, 6, .03, .05, .03)
            n = np.full(mesh.shape, 1e17); T = np.full(mesh.shape, 5.); nu = np.full(mesh.shape, 1e8)
            B = np.zeros(mesh.shape+(3,)); B[..., 0] = .01
            beta = QE*.01/(ME*1e8); s0 = 1e17*QE**2/(ME*1e8)
            exact = -s0*beta/(1+beta**2)*30/mesh.length_m*mesh.theta_face_area_m2
            for rec in ('legacy', 'boundary_constrained'):
                res = HybridElectronCurrent(mesh, reconstruction=rec).solve(n, T, nu, B, np.zeros_like(B), 30.)
                ratio = res.total_face_current_A['theta'][:, :, 1:-1].mean()/exact
                self.assertAlmostEqual(ratio, 1., places=6, msg=f'{rec} ntheta={nt}')

    def test_rotated_v7_basis_reproduces_archived_operator(self):
        mesh = CylindricalMesh(4, 3, 6, .03, .05, .03)
        n = np.full(mesh.shape, 1e17); T = np.full(mesh.shape, 5.); nu = np.full(mesh.shape, 1e8)
        B = np.zeros(mesh.shape+(3,)); B[..., 0] = .01
        beta = QE*.01/(ME*1e8); s0 = 1e17*QE**2/(ME*1e8)
        exact = -s0*beta/(1+beta**2)*30/mesh.length_m*mesh.theta_face_area_m2
        sol = HybridElectronCurrent(mesh, theta_basis='rotated_v7')
        res = sol.solve(n, T, nu, B, np.zeros_like(B), 30.)
        self.assertAlmostEqual(res.total_face_current_A['theta'][:, :, 1:-1].mean()/exact, 1.981, places=2)
        self.assertTrue(sol.assemble(n, T, nu, B, np.zeros_like(B), 30.).operator_version.endswith('discretization_v1'))
        with self.assertRaises(ValueError):
            HybridElectronCurrent(mesh, reconstruction='compatible_corner', theta_basis='rotated_v7')

    def test_gather_reproduces_uniform_bz_off_centre(self):
        mesh = CylindricalMesh(4, 12, 4, .02, .08, .06); dec = CylindricalDEC(mesh)
        flux = np.zeros(dec.n_faces)
        flux[dec.face_index['z'].ravel()] = np.broadcast_to((.3*mesh.axial_face_areas_m2)[:, None, None], mesh.shape).ravel()
        p = np.array([[.025, .3, .01], [.03, 1., .02], [.0333, 2., .05], [.079, 6., .059]])
        np.testing.assert_allclose(gather_magnetic_field(dec, flux, p)[:, 2], .3, rtol=1e-12)

    def test_bh_table_rejects_sub_vacuum_slope(self):
        with self.assertRaisesRegex(ValueError, 'dB/dH'):
            TabulatedBHMaterial([0, 1e5, 1e6], [[0, 1.5, 1.6]], [300.], source='test')
        TabulatedBHMaterial([0, 1e5, 1e6], [[0, 1.5, 1.5+MU0*9e5]], [300.], source='test')

    def test_cex_runs_on_trailing_partial_interval(self):
        calls = []; original = device_module.charge_exchange
        def spy(particles, mesh, dt, rng, **kw):
            calls.append(dt); return original(particles, mesh, dt, rng, **kw)
        device_module.charge_exchange = spy
        try:
            run_device(DeviceConfig(**{**BASE, 'steps': 3, 'cex_every': 2, 'magnetic_refresh_every': 10**6}))
        finally:
            device_module.charge_exchange = original
        dt = BASE.get('dt_s', DeviceConfig().dt_s)
        np.testing.assert_allclose(calls, [2*dt, dt])


if __name__ == '__main__':
    unittest.main()
