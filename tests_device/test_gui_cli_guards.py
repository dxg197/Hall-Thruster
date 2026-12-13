"""GUI request guards and CLI flag validation (2026-12-13 review fixes)."""
import http.client
import json
import subprocess
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

from hallcyl.gui.server import Handler

ROOT = Path(__file__).resolve().parents[1]


class GuiGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close()

    def post(self, body, headers):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=30)
        c.request('POST', '/api/device-run', body=body, headers=headers)
        r = c.getresponse(); data = r.read(); c.close()
        return r.status, json.loads(data)

    def test_foreign_host_and_origin_are_rejected(self):
        local = f'127.0.0.1:{self.port}'
        self.assertEqual(self.post('{}', {'Host': 'evil.example', 'Content-Type': 'application/json'})[0], 403)
        self.assertEqual(self.post('{}', {'Host': local, 'Origin': 'http://evil.example',
                                          'Content-Type': 'application/json'})[0], 403)

    def test_non_json_content_type_and_non_object_body(self):
        local = f'127.0.0.1:{self.port}'
        self.assertEqual(self.post('{}', {'Host': local, 'Content-Type': 'text/plain'})[0], 415)
        self.assertEqual(self.post('[1, 2]', {'Host': local, 'Content-Type': 'application/json'})[0], 400)


class CliFlagTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, '-m', 'hallcyl', 'device-run', '--output', '/nonexistent/x', *args],
                              cwd=ROOT, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                              env={'PYTHONPATH': str(ROOT/'src'), 'PATH': '/usr/bin:/bin'})

    def test_preconditioner_without_iterative_solver_is_an_error(self):
        r = self.run_cli('--current-preconditioner', 'ilu_reuse')
        self.assertEqual(r.returncode, 2); self.assertIn('--current-preconditioner applies only', r.stderr)

    def test_cnn_model_without_cnn_solver_is_an_error(self):
        r = self.run_cli('--current-solver', 'gmres', '--cnn-model', '/nonexistent')
        self.assertEqual(r.returncode, 2); self.assertIn('--cnn-model applies only', r.stderr)


if __name__ == '__main__':
    unittest.main()
