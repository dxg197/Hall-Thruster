"""Regression tests for the second bug sweep (2026-12-13): GUI server, closure loading and audits."""
import http.client
import json
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np

import hallcyl.gui.server as gui
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent
from hallcyl.stabilization_closure import FEATURE_NAMES, StabilizationClosure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))


class ServerHardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), gui.Handler)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close()

    def request(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=30)
        c.request(method, path, body=body, headers=headers or {})
        r = c.getresponse(); r.read(); c.close()
        return r.status

    def test_get_requires_local_host_and_post_requires_http_origin(self):
        local = f'127.0.0.1:{self.port}'
        self.assertEqual(self.request('GET', '/api/info', headers={'Host': f'evil.example:{self.port}'}), 403)
        self.assertEqual(self.request('GET', '/', headers={'Host': local}), 200)
        for origin in (f'https://localhost:{self.port}', local, 'null'):
            self.assertEqual(self.request('POST', '/api/device-run', '{}', {'Host': local, 'Origin': origin,
                                                                             'Content-Type': 'application/json'}), 403)

    def test_invalid_content_length_is_rejected_without_blocking(self):
        for value in ('-1', 'abc'):
            with socket.create_connection(('127.0.0.1', self.port), timeout=5) as s:
                s.sendall(f'POST /api/device-run HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n'
                          f'Content-Type: application/json\r\nContent-Length: {value}\r\n\r\n'.encode())
                self.assertIn(b' 400 ', s.recv(200))

    def test_study_loader_only_serves_listed_reports(self):
        with self.assertRaisesRegex(ValueError, 'listed study reports'):
            gui.load_study('results/stabilization_closure_v8/closures/field.json')

    def test_device_job_fields_types_and_bounds(self):
        for bad, message in (({'cnn_model_directory': '/etc'}, 'Not settable'), ({'magnetic_nr': 10**6}, 'Not settable'),
                             ({'ion_particles_per_cell': 10**8}, 'limit'), ({'steps': 2000.}, 'type int'),
                             ({'nr': True}, 'type int'), ({'dt_s': 'abc'}, 'type float')):
            with self.assertRaisesRegex(ValueError, message):
                gui._gui_device_config(bad)
        # Integers are accepted for float fields; a 1 s step is now rejected (shorter than the sheath average).
        self.assertEqual(gui._gui_device_config({'nr': 3, 'discharge_voltage_V': 150})['discharge_voltage_V'], 150.)
        with self.assertRaisesRegex(ValueError, 'at least dt_s'):
            gui._gui_device_config({'dt_s': 1})

    def test_job_limit_holds_under_concurrency(self):
        launched = []
        class FakeProcess:
            def __init__(self, *a, **k):
                launched.append(1); self.stdout = iter(()); self._done = threading.Event()
            def wait(self):
                self._done.wait(5); return 0
        with mock.patch.object(gui.subprocess, 'Popen', FakeProcess), \
             mock.patch.object(gui, 'RUNS', Path(tempfile.mkdtemp())), \
             mock.patch.dict(gui._jobs, clear=True):
            barrier = threading.Barrier(8); errors = []
            def start():
                barrier.wait()
                try: gui.start_device_job({'config': {'nr': 3, 'steps': 2}})
                except ValueError as error: errors.append(error)
            threads = [threading.Thread(target=start) for _ in range(8)]
            for t in threads: t.start()
            for t in threads: t.join()
        self.assertEqual(len(launched), gui.MAX_RUNNING_JOBS); self.assertEqual(len(errors), 8-gui.MAX_RUNNING_JOBS)

    def test_non_finite_outputs_are_json_safe(self):
        self.assertEqual(gui._json_safe({'a': float('nan'), 'b': [np.float64(np.inf), 1.5], 'c': np.int64(3)}),
                         {'a': None, 'b': [None, 1.5], 'c': 3})
        self.assertIsNone(gui._csv_number('True')); self.assertIsNone(gui._csv_number('nan'))

    def test_cli_rejects_bad_port_and_missing_config(self):
        env = {'PYTHONPATH': str(ROOT/'src'), 'PATH': '/usr/bin:/bin'}
        r = subprocess.run([sys.executable, '-m', 'hallcyl', 'gui', '--port', '70000'], cwd=ROOT, capture_output=True,
                           text=True, stdin=subprocess.DEVNULL, env=env)
        self.assertEqual(r.returncode, 2); self.assertIn('--port', r.stderr)
        r = subprocess.run([sys.executable, '-m', 'hallcyl', 'device-run', '--config', '/nonexistent.json', '--output', '/x'],
                           cwd=ROOT, capture_output=True, text=True, stdin=subprocess.DEVNULL, env=env)
        self.assertEqual(r.returncode, 2); self.assertIn('not found', r.stderr)


class ClosureLoadingAndAudit(unittest.TestCase):
    def test_from_any_rejects_misspelled_or_missing_weights(self):
        theta = [0.]*len(FEATURE_NAMES)
        for bad in ({'theta': theta, 'omega': [1., 1., 1.]}, {'thetas': theta}, {}, {'theta': theta, 's_max': 1.},
                    {'theta': [True]*len(FEATURE_NAMES)}):
            with self.assertRaises(ValueError):
                StabilizationClosure.from_any(bad)
        with self.assertRaises(ValueError):            # a training log is not a closure
            StabilizationClosure.from_any(ROOT/'results/stabilization_closure_v8/closures/field_hall_training.json')
        loaded = StabilizationClosure.from_any(ROOT/'results/stabilization_closure_v8/closures/field_hall.json')
        self.assertTrue(np.all(loaded.omega != 0))

    def test_boundary_split_closes_with_wall_extrapolation(self):
        import study_boundaries_v7 as S
        case = S.manufactured_cases()['tilted']; mesh = CylindricalMesh(3, 8, 8, .03, .05, .03)
        for options in ({}, {'wall_extrapolation': True}):
            sol = HybridElectronCurrent(mesh, reconstruction='compatible_corner', compatible_options=options); f = sol.faces
            n, T, nu, B, _ = case.state(mesh.centers, mesh); Ji, _, _ = case.currents(mesh.centers, mesh)
            ref = S.integrated_reference_currents(case, mesh, f)
            cur = sol.solve(n, T, nu, B, Ji, case.anode_V, ion_face_current_A=f.split(ref[0]))
            a = cur.metadata['compatible_work_audit']
            self.assertLess(abs(a['other_corner_work_W']), 1e-10*abs(a['compatible_constitutive_work_W']))

    def test_compatible_options_are_type_checked(self):
        mesh = CylindricalMesh(3, 8, 6, .03, .05, .03)
        for bad in ({'stabilization': True}, {'wall_extrapolation': 'no'}):
            with self.assertRaises(ValueError):
                HybridElectronCurrent(mesh, reconstruction='compatible_corner', compatible_options=bad)


class IndependentPushWork(unittest.TestCase):
    def test_field_work_matches_analytic_uniform_axial_field(self):
        # push_open's kinetic_balance_residual_J is zero by construction (work := dKE); check the work
        # against an independent closed form: uniform E_z, B = 0 gives dv_z = qE dt/m per ion.
        from hallcyl.xenon import XENON_MASS_KG, QE, XenonParticles, push_open
        mesh = CylindricalMesh(3, 8, 4, .02, .08, .06); rng = np.random.default_rng(3); n = 400
        pos = np.column_stack((rng.uniform(.035, .065, n), rng.uniform(0, 2*np.pi, n), rng.uniform(.02, .04, n)))
        vel = rng.normal(0, 300, (n, 3)); w = rng.uniform(1e8, 1e9, n); charge = rng.integers(0, 2, n)
        E = np.zeros(mesh.shape+(3,)); E[..., 2] = 2e3; B = np.zeros_like(E); dt = 2e-8
        out, _, summary = push_open(XenonParticles(pos, vel, w, charge), mesh, E, B, dt, max_cell_crossing=1.)
        self.assertEqual(len(out.weights_atoms), n)
        dv = QE*2e3*dt/XENON_MASS_KG*charge
        expected = float(np.sum(.5*XENON_MASS_KG*w*((vel[:, 2]+dv)**2-vel[:, 2]**2)))
        self.assertAlmostEqual(summary["field_work_J"]/expected, 1., places=10)


if __name__ == '__main__':
    unittest.main()
