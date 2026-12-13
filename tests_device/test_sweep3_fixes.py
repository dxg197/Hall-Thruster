"""Regression tests for the third bug sweep (2026-12-13): configs, sheath average, GUI, magnetics, windings, CEX."""
import http.client
import socket
import threading
import unittest
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

import hallcyl.gui.server as gui
from hallcyl.boundary_energy import pooled_sheath_flux
from hallcyl.constants import QE, ME
from hallcyl.device import DeviceConfig, DeviceMagnetics, load_device_config
from hallcyl.hardware import angular_mass_distribution
from hallcyl.material_magnetics import (MU0, NativeCurrentPath, NativeMagnetostaticSolver, TabulatedBHMaterial, magnetic_face_positions,
                                        winding_source_fields)
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent
from hallcyl.windings import CircularWinding
from hallcyl.xenon import XenonParticles, charge_exchange, charge_exchange_cross_section

ROOT = Path(__file__).resolve().parents[1]


class ConfigValidation(unittest.TestCase):
    def test_every_shipped_device_config_loads(self):
        files = sorted((ROOT/'configs_device').glob('*.json'))
        self.assertGreater(len(files), 3)
        for path in files:
            with self.subTest(path=path.name):
                load_device_config(path)

    def test_overrides_are_applied_before_validation(self):
        cfg = load_device_config(ROOT/'configs_device'/'cnn_device_smoke.json', {'electron_solver': 'gmres'})
        self.assertEqual((cfg.electron_solver, cfg.electron_preconditioner), ('gmres', 'ilu'))

    def test_types_and_ranges_are_checked(self):
        bad = [{'core_enabled': 'false'}, {'dt_s': True}, {'steps': 2.5}, {'magnetic_nr': 16.0},
               {'discharge_voltage_V': -5.}, {'output_capacitance_F': 0.}, {'wall_initial_temperature_K': 0.},
               {'feed_final_multiplier': -1.}, {'cex_range_policy': 'clip'}, {'coil_initial_current_A': 9.},
               {'r_outer_m': .09}, {'electron_solver': 'cnn'}, {'wall_sheath_averaging_time_s': 1e-10},
               {'coil_pack_radial_width_m': .1}, {'mass_flow_kg_s': float('nan')}]
        for change in bad:
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(DeviceConfig(), **change).validate()
        replace(DeviceConfig(), wall_sheath_current='bohm').validate()


class PooledSheathAverage(unittest.TestCase):
    def test_converges_to_the_ring_flux_ratio_and_drives_with_the_pre_step_value(self):
        bohm = np.full((8, 3), 2.); bohm[:, 1] = 4.
        ion = np.zeros((8, 3)); ion[0] = [8., 0., 4.]          # one hit cell per ring
        F = np.ones(3); w = .1
        drive, new, stats = pooled_sheath_flux(F, ion, bohm, w)
        np.testing.assert_array_equal(drive, bohm)              # pre-step F=1: the hit is not folded in
        np.testing.assert_allclose(new, [.9+.1*8/16, .9, .9+.1*4/16])
        self.assertAlmostEqual(stats['kick_max'], .1*8/16)
        for _ in range(400):
            drive, F, stats = pooled_sheath_flux(F, ion, bohm, w)
        np.testing.assert_allclose(F, [.5, 0., .25], atol=1e-12)
        np.testing.assert_allclose(drive[:, 1], 1e-3*bohm[:, 1])   # positive floor for an unhit ring
        self.assertIsNone(pooled_sheath_flux(F, np.zeros_like(ion), bohm, w)[2]['hits_per_tau_min'])

    def test_rejects_bad_inputs(self):
        for args in ((np.ones(3), np.ones((8, 3)), np.ones((8, 3)), 0.), (np.ones(3), -np.ones((8, 3)), np.ones((8, 3)), .1),
                     (np.ones(2), np.ones((8, 3)), np.ones((8, 3)), .1), (np.ones(3), np.ones((8, 3)), np.zeros((8, 3)), .1)):
            with self.assertRaises(ValueError):
                pooled_sheath_flux(*args)


class GuiRequests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), gui.Handler)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close()

    def post(self, path, body, length=None):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=30)
        c.putrequest('POST', path); c.putheader('Content-Type', 'application/json')
        c.putheader('Content-Length', str(len(body) if length is None else length)); c.endheaders()
        if body:
            c.send(body)
        if length is not None and length > len(body):
            c.sock.shutdown(socket.SHUT_WR)
        r = c.getresponse(); r.read(); c.close()
        return r.status

    def test_truncated_or_empty_bodies_never_launch_runs(self):
        before = len(gui._jobs)
        self.assertEqual(self.post('/api/device-run', b'', 0), 400)
        self.assertEqual(self.post('/api/device-run', b'{"con', 100), 400)
        self.assertEqual(self.post('/api/device-run', b'{}'), 400)       # config object is required
        self.assertEqual(len(gui._jobs), before)

    def test_bad_indices_are_client_errors_and_idle_clients_time_out(self):
        self.assertEqual(self.post('/api/current-solve', b'{"theta_index": 1e400}'), 400)
        self.assertEqual(self.post('/api/current-solve', b'{"z_index": 1.5}'), 400)
        self.assertEqual(gui.Handler.timeout, 30)

    def test_page_escapes_every_api_response(self):
        page = (ROOT/'src'/'hallcyl'/'gui'/'static'/'index.html').read_text()
        self.assertIn('return deepEsc(j)}', page)
        self.assertNotIn('parseInt(', page)


class MagneticSourceCorrection(unittest.TestCase):
    def test_mixed_normal_and_tangential_field_in_high_permeability_iron(self):
        # Radial H = 100/r through an iron shell (series reluctance) plus a uniform axial source B0.
        mesh = CylindricalMesh(16, 6, 25, .01, .09, .5); mur, B0 = 1000, 1e-2
        radial = mesh.centers_rtheta_z[..., 0]
        source = np.zeros(mesh.shape+(3,)); source[..., 0] = MU0*100/radial; source[..., 2] = B0
        faces = magnetic_face_positions(mesh)
        normal = {'r': MU0*100/faces['r'][..., 0], 'theta': np.zeros(faces['theta'].shape[:-1]),
                  'z': np.full(faces['z'].shape[:-1], B0)}
        mask = (radial >= .04) & (radial <= .06)
        law = TabulatedBHMaterial([0, 1e8], [[0, mur*MU0*1e8]], [300], source='linear analytic interface fixture')
        den = np.log(.04/.01)+np.log(.09/.06)+np.log(.06/.04)/mur
        coefficient = MU0*100*np.log(.09/.01)/den
        rr = mesh.r_centers_m
        resistance = (np.log(np.minimum(rr, .04)/.01)+np.log(np.maximum(np.minimum(rr, .06), .04)/.04)/mur
                      + np.log(np.maximum(rr, .06)/.06))
        bv = (100*np.log(rr/.01)-coefficient/MU0*resistance)[:, None]
        res = NativeMagnetostaticSolver(mesh).solve(source, law, mask, 300, source_face_B_T=normal,
                                                    boundary_correction_A={'z_start': bv, 'z_end': bv})
        b = res.magnetic_rtheta_z_T; use = mask & (abs(mesh.centers_rtheta_z[..., 2]-.25) < .01)
        self.assertLess(np.max(np.abs(b[..., 0][use]/(coefficient/radial[use])-1)), 1e-2)   # was 2.7 (271%)
        self.assertLess(np.max(np.abs(b[..., 2][use]/(mur*B0)-1)), 1e-2)


class WindingsFixes(unittest.TestCase):
    def test_near_axis_radial_field_is_continuous_at_the_series_threshold(self):
        coil = CircularWinding(.02, 0., 1, wire_radius_m=1e-4)
        for dz in (.001, .01, .03):
            scale = np.hypot(.02, dz)
            r = np.array([.9999e-4, 1.0001e-4])*scale
            b, _ = coil.field_per_amp(np.c_[r, np.zeros(2), np.full(2, dz)])
            ratio = b[:, 0]/r                          # B_r/r is smooth across the threshold
            self.assertLess(abs(ratio[1]/ratio[0]-1), 1e-10)

    def test_mixed_winding_currents_are_checked(self):
        mesh = CylindricalMesh(4, 6, 4, .03, .05, .03)
        loop = CircularWinding(.04, .015, 10, wire_radius_m=3e-4)
        path = NativeCurrentPath(np.array([[.04, 0., .0], [.04, 0., .03]]), 1e-3)
        for currents in ([1.], [1., np.nan]):
            with self.subTest(currents=currents), self.assertRaises(ValueError):
                winding_source_fields(mesh, [loop, path], currents)


class HardwareAndCoil(unittest.TestCase):
    def test_angular_bins_hold_the_exact_integral_of_the_sampled_density(self):
        N, A, m, phase = 12, .4, 2, .3
        edges = np.arange(N+1)*2*np.pi/N
        exact = np.diff(edges+A/m*np.sin(m*edges+phase))/(2*np.pi)
        np.testing.assert_allclose(angular_mass_distribution(1., N, A, m, phase), exact, rtol=1e-12)

    def test_pack_inductance_uses_the_cross_section_gmd(self):
        cfg = DeviceConfig().validate(); g = .2235*(cfg.coil_pack_radial_width_m+cfg.coil_pack_axial_height_m)
        expected = MU0*cfg.coil_turns**2*cfg.coil_radius_m*(np.log(8*cfg.coil_radius_m/g)-2)
        self.assertAlmostEqual(DeviceMagnetics(cfg).inductance/expected, 1., places=12)


class ChargeExchangeHeavyIons(unittest.TestCase):
    def test_ion_ten_times_heavier_than_neutrals_exchanges_at_the_physical_rate(self):
        m = CylindricalMesh(2, 3, 3, .03, .05, .03); V = m.volumes_m3[0, 0, 0]
        Ni, Nn, wi, g = 20, 200, 1e9, 1.2e4; wn = wi/10
        sigma = float(charge_exchange_cross_section(g, outside='endpoint')[0])
        dt = .02/(Nn*wn/V*sigma*g)
        pos = np.tile([.034, .5, .004], (Ni+Nn, 1)); vel = np.zeros((Ni+Nn, 3)); vel[:Ni, 2] = g
        p = XenonParticles(pos, vel, np.r_[np.full(Ni, wi), np.full(Nn, wn)], np.r_[np.ones(Ni), np.zeros(Nn)])
        rng = np.random.default_rng(3); total = []
        for _ in range(150):
            _, ledger = charge_exchange(p, m, dt, rng)
            total.append(ledger['exchanged_atoms']); self.assertEqual(ledger['atom_residual'], 0)
        total = np.array(total); expected = Ni*wi*(-np.expm1(-.02))
        z = (total.mean()-expected)/(total.std(ddof=1)/np.sqrt(len(total)))
        self.assertLess(abs(z), 4., (total.mean()/expected, z))          # one-partner rule gave 0.92 (z ~ -6)


class GmresEarlyAcceptance(unittest.TestCase):
    def test_iterate_accepted_by_the_gate_stops_gmres_before_its_tolerance(self):
        mesh = CylindricalMesh(6, 8, 16, .03, .05, .03); s = mesh.shape
        B = np.broadcast_to((.01, 0., 0.), s+(3,)).copy()
        current = HybridElectronCurrent(mesh, reconstruction='legacy')
        system = current.assemble(np.full(s, 1e17), np.full(s, 5.), np.full(s, QE*.01/ME/1e4), B, np.zeros(s+(3,)), 300., 0.)
        md = current.solve_assembled(system, linear_solver='gmres', preconditioner='ilu').metadata['linear_solver']
        self.assertFalse(md['used_fallback'])
        self.assertTrue(md.get('gmres_accepted_before_tolerance'))
        self.assertLess(md['iterations'], 1000)                           # previously 8000 iterations then fallback


if __name__ == '__main__':
    unittest.main()
