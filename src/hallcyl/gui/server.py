"""Local web GUI for the cylindrical Hall framework (standard library only).

    python -m hallcyl gui [--port 8770] [--open]

Three workspaces:
  * Current lab - solve the electron-current problem for a manufactured
    continuum case or the frozen device state with any reconstruction, and
    inspect potential, current, local-work maps, gates and work audits.
  * Device run - launch a short coupled ``device-run`` in a subprocess,
    follow its progress, then plot its history and final fields.
  * Study - browse convergence reports written by
    ``scripts/study_boundaries_v7.py`` (current/work vs grid per method).

The server binds to 127.0.0.1 only. Every number shown comes from an accepted
solve (the solver raises otherwise); rejected solves are reported as errors.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, fields
import io
import json
import re
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
STATIC = Path(__file__).resolve().parent / 'static'
RUNS = ROOT / 'results' / 'gui_runs'
METHODS = ('legacy', 'boundary_constrained', 'compatible_corner')
MAX_CELLS = 40000
_solve_lock = threading.Lock()
_jobs_lock = threading.Lock()
_jobs = {}


def _study_module():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts import study_boundaries_v7 as study  # repository-relative helper
    return study


def _json_safe(value):
    """Replace non-finite floats (and non-JSON scalars) so allow_nan=False responses never fail."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (bool, str)) or value is None:
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return str(value)


def _csv_number(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _finite(x):
    a = np.asarray(x, dtype=float)
    return np.where(np.isfinite(a), a, 0.).round(10).tolist()


def _slices(mesh, values, theta_index, z_index):
    v = np.asarray(values).reshape(mesh.shape)
    return {'rz': _finite(v[:, theta_index, :]), 'rtheta': _finite(v[:, :, z_index])}


def current_solve(payload):
    from hallcyl.mesh import CylindricalMesh
    from hallcyl.open_transport import HybridElectronCurrent
    study = _study_module()
    grid = payload.get('grid', [6, 16, 16])
    if (not isinstance(grid, list) or len(grid) != 3
            or any(isinstance(x, bool) or not isinstance(x, int) or x < 2 for x in grid)
            or grid[0]*grid[1]*grid[2] > MAX_CELLS):
        raise ValueError(f'Grid must be a list of three integers >= 2 (nr, ntheta, nz) with at most {MAX_CELLS} cells')
    case_name = payload.get('case', 'frozen_device')
    if not isinstance(case_name, str):
        raise ValueError('case must be a string')
    methods = payload.get('methods', ['legacy'])
    if not isinstance(methods, list) or not methods or any(m not in METHODS for m in methods):
        raise ValueError('methods must be a nonempty list drawn from '+', '.join(METHODS))
    if case_name != 'frozen_device' and case_name not in study.manufactured_cases():
        raise ValueError('Unknown case')
    mesh = CylindricalMesh(*grid, .03, .05, .03)
    def index(key, default):
        value = payload.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f'{key} must be an integer')
        return value
    theta_index = index('theta_index', 0) % mesh.ntheta
    z_index = min(max(index('z_index', mesh.nz // 2), 0), mesh.nz - 1)
    case = None
    if case_name == 'frozen_device':
        (n, T, nu, B, Ji), info = study.load_frozen_state(mesh)
        anode = float(payload.get('anode_V', 100.))
    else:
        case = study.manufactured_cases()[case_name]
        n, T, nu, B, _ = case.state(mesh.centers, mesh)
        Ji, _, _ = case.currents(mesh.centers, mesh)
        anode = case.anode_V
    beta = 1.602176634e-19 * np.linalg.norm(B, axis=-1) / (9.1093837015e-31 * nu)
    out = {'mesh': {'nr': mesh.nr, 'ntheta': mesh.ntheta, 'nz': mesh.nz, 'r_inner_m': mesh.r_inner_m,
                    'r_outer_m': mesh.r_outer_m, 'length_m': mesh.length_m},
           'theta_index': theta_index, 'z_index': z_index, 'case': case_name,
           'state': {'hall_parameter': _slices(mesh, beta, theta_index, z_index),
                     'hall_parameter_max': float(beta.max())},
           'methods': {}}
    exact = None
    for method in methods:
        tick = time.perf_counter()
        solver = HybridElectronCurrent(mesh, reconstruction=method)
        f = solver.faces
        kwargs = {}
        if case is not None:
            reference = study.integrated_reference_currents(case, mesh, f)
            kwargs['ion_face_current_A'] = f.split(reference[0])
        with _solve_lock:
            system = solver.assemble(n, T, nu, B, Ji, anode, **kwargs)
            result = solver.solve_assembled(system, linear_solver='direct')
        md = result.metadata
        paired = float(np.sum(result.cell_electron_power_W))
        cell_work = paired + float(md['cell_constitutive_minus_face_electron_work_W'])
        E = result.electric_rtheta_z_V_m; je = result.electron_current_rtheta_z_A_m2
        V = mesh.volumes_m3
        cell_density = np.einsum('...i,...i->...', je, E)
        paired_density = result.cell_electron_power_W / V
        row = {'anode_current_A': result.anode_current_A, 'cathode_current_A': result.cathode_current_A,
               'terminal_power_W': result.terminal_power_W,
               'paired_electron_work_W': paired, 'cell_constitutive_work_W': cell_work,
               'cell_minus_paired_relative': (cell_work - paired) / max(abs(paired), 1e-30),
               'relative_current_residual': result.relative_current_residual,
               'true_relative_residual': md['linear_solver']['true_relative_residual_l2'],
               'accepted': bool(md['linear_solver']['accepted']),
               'operator_version': md['operator_version'],
               'potential_min_V': float(result.potential_V.min()), 'potential_max_V': float(result.potential_V.max()),
               'elapsed_s': time.perf_counter() - tick,
               'fields': {'potential_V': _slices(mesh, result.potential_V, theta_index, z_index),
                          'electron_current_A_m2': _slices(mesh, np.linalg.norm(je, axis=-1), theta_index, z_index),
                          'je_r': _slices(mesh, je[..., 0], theta_index, z_index),
                          'je_z': _slices(mesh, je[..., 2], theta_index, z_index),
                          'cell_work_W_m3': _slices(mesh, cell_density, theta_index, z_index),
                          'paired_work_W_m3': _slices(mesh, paired_density, theta_index, z_index),
                          'work_difference_W_m3': _slices(mesh, cell_density - paired_density, theta_index, z_index)}}
        if 'compatible_work_audit' in md:
            row['compatible_work_audit'] = md['compatible_work_audit']
        if case is not None:
            exact, _ = case.phi_and_gradient(mesh.centers, mesh)
            act = ~f.radial_boundary
            e = f.flatten(result.electron_face_current_A)
            row['potential_error_rms_V'] = study.weighted_rms(mesh, result.potential_V - exact)
            row['electron_flux_error_relative'] = (study.face_rms(f, (e - reference[1]) / f.area, act)
                                                   / study.face_rms(f, reference[1] / f.area, act))
            known = case.through_current_density_A_m2 * np.pi * (mesh.r_outer_m**2 - mesh.r_inner_m**2)
            row['terminal_current_error_relative'] = abs(result.anode_current_A - known) / known
            row['fields']['potential_error_V'] = _slices(mesh, result.potential_V - exact, theta_index, z_index)
        out['methods'][method] = row
    if exact is not None:
        out['exact_potential_V'] = _slices(mesh, exact, theta_index, z_index)
    return out


# ------------------------------------------------------------------ device jobs
def device_defaults():
    from hallcyl.device import DeviceConfig
    cfg = DeviceConfig()
    items = []
    for fld in fields(DeviceConfig):
        value = getattr(cfg, fld.name)
        if isinstance(value, (bool, int, float, str)) or value is None:
            items.append({'name': fld.name, 'value': value, 'type': type(value).__name__ if value is not None else 'none'})
    return items


MAX_RUNNING_JOBS = 2
# Fields the GUI form may set (the index.html DEVKEYS list) and per-field upper bounds.
GUI_DEVICE_FIELDS = ('nr', 'ntheta', 'nz', 'steps', 'dt_s', 'discharge_voltage_V', 'electron_current_reconstruction',
                     'electron_anode_inflow_temperature_eV', 'electron_cathode_inflow_temperature_eV',
                     'electron_anode_conduction', 'electron_cathode_conduction', 'ion_particles_per_cell',
                     'neutral_particles_per_cell', 'magnetic_refresh_every', 'thermal_update_every', 'cex_every',
                     'wall_sheath_current', 'wall_sheath_averaging_time_s', 'particle_field_basis', 'anomalous_collision_fraction',
                     'coil_initial_current_A', 'seed')
GUI_DEVICE_LIMITS = {'steps': 2000, 'ion_particles_per_cell': 512, 'neutral_particles_per_cell': 512}


def _gui_device_config(raw):
    from hallcyl.device import DeviceConfig
    if not isinstance(raw, dict):
        raise ValueError('config must be a JSON object')
    unknown = sorted(set(raw) - set(GUI_DEVICE_FIELDS))
    if unknown:
        raise ValueError('Not settable from the GUI (use the CLI): '+', '.join(unknown))
    defaults = DeviceConfig()
    config = {}
    for key, value in raw.items():
        default = getattr(defaults, key)
        if isinstance(default, bool) or isinstance(value, bool):
            ok = isinstance(value, bool) and isinstance(default, bool)
        elif isinstance(default, int):
            ok = isinstance(value, int)
        elif isinstance(default, float):
            ok = isinstance(value, (int, float)) and np.isfinite(value)
            value = float(value) if ok else value
        else:
            ok = isinstance(value, str)
        if not ok:
            raise ValueError(f'{key} must be of type {type(default).__name__}')
        if key in GUI_DEVICE_LIMITS and value > GUI_DEVICE_LIMITS[key]:
            raise ValueError(f'GUI device runs limit {key} to {GUI_DEVICE_LIMITS[key]}; use the CLI for larger runs')
        config[key] = value
    cfg = DeviceConfig(**config)
    cfg.validate()  # reject invalid settings before launching
    if cfg.nr * cfg.ntheta * cfg.nz > 4096:
        raise ValueError('GUI device runs are limited to 4096 cells and 2000 steps; use the CLI for larger runs')
    return config


def start_device_job(payload):
    if not isinstance(payload.get('config'), dict):
        raise ValueError('device-run needs a "config" object (use {} for all defaults)')
    config = _gui_device_config(payload['config'])
    # Count, reserve and launch under one lock (ThreadingHTTPServer handles requests concurrently).
    with _jobs_lock:
        if sum(1 for j in _jobs.values() if j['status'] == 'running') >= MAX_RUNNING_JOBS:
            raise ValueError(f'At most {MAX_RUNNING_JOBS} device runs may run at once')
        job = time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]
        folder = RUNS / job
        state = {'id': job, 'folder': str(folder), 'status': 'running', 'progress': [], 'started': time.time(),
                 'stderr': '', 'config': config}
        _jobs[job] = state
        try:
            folder.mkdir(parents=True, exist_ok=False)
            (folder / 'input_config.json').write_text(json.dumps(config, indent=2))
            command = [sys.executable, '-m', 'hallcyl', 'device-run', '--config', str(folder / 'input_config.json'),
                       '--output', str(folder / 'output'), '--progress']
            # stderr is merged into stdout so a chatty child can never fill an undrained pipe and stall.
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                       stdin=subprocess.DEVNULL)
        except Exception:
            _jobs.pop(job, None)
            raise

    def follow():
        other = []
        for line in process.stdout:
            line = line.strip()
            if line.startswith('{') and '"step"' in line:
                try:
                    state['progress'].append(json.loads(line))
                    continue
                except json.JSONDecodeError:
                    pass
            other.append(line)
            del other[:-200]
        state['stderr'] = '\n'.join(other)[-4000:]
        code = process.wait()
        state['status'] = 'finished' if code == 0 else 'failed'
        state['returncode'] = code
        state['elapsed_s'] = time.time() - state['started']
    threading.Thread(target=follow, daemon=True).start()
    return {'id': job}


def job_status(job):
    state = _jobs.get(job)
    if state is None and re.fullmatch(r'\d{8}-\d{6}-[0-9a-f]{6}', job or '') and (RUNS / job / 'output' / 'metadata.json').is_file():
        # Finished run from an earlier server session (strict id pattern; no path traversal).
        meta_time = (RUNS / job / 'output' / 'metadata.json').stat().st_mtime
        config_path = RUNS / job / 'input_config.json'
        state = {'id': job, 'folder': str(RUNS / job), 'status': 'finished', 'progress': [], 'started': meta_time,
                 'elapsed_s': None, 'stderr': '',
                 'config': json.loads(config_path.read_text()) if config_path.is_file() else None}
    if state is None:
        raise KeyError('Unknown job')
    out = {k: state[k] for k in ('id', 'status', 'progress', 'config') if k in state}
    out['elapsed_s'] = state['elapsed_s'] if 'elapsed_s' in state else time.time() - state['started']
    if state['status'] == 'failed':
        out['error'] = state['stderr']
    if state['status'] == 'finished':
        folder = Path(state['folder']) / 'output'
        with (folder / 'history.csv').open() as stream:
            reader = csv.reader(stream); header = next(reader)
            rows = [[_csv_number(x) for x in row] for row in reader]
        out['history'] = {name: [row[i] for row in rows] for i, name in enumerate(header)}
        meta = json.loads((folder / 'metadata.json').read_text())
        out['metadata'] = {k: meta[k] for k in ('coordinate_system', 'relative_atom_balance_residual',
                           'ion_particle_face_work_defect_J', 'wall_clock_seconds', 'current_solver',
                           'predictive_validation', 'thrust', 'plume') if k in meta}
        out['metadata'] = _json_safe(out['metadata'])
        out['final_current_diagnostics'] = _json_safe(meta.get('final_current_diagnostics', {}))
        with np.load(folder / 'result.npz') as data:
            phi = data['potential_V']; te = data['electron_temperature_eV']; ni = data['ion_density_m3']
            shape = phi.shape
            out['fields'] = {'shape': list(shape),
                             'potential_V': {'rz': _finite(phi[:, 0, :]), 'rtheta': _finite(phi[:, :, shape[2] // 2])},
                             'electron_temperature_eV': {'rz': _finite(te[:, 0, :]), 'rtheta': _finite(te[:, :, shape[2] // 2])},
                             'ion_density_m3': {'rz': _finite(ni[:, 0, :]), 'rtheta': _finite(ni[:, :, shape[2] // 2])}}
        out['folder'] = str(folder)
    return out


# ------------------------------------------------------------------ studies
def list_studies():
    found = []
    for base in (ROOT / 'results', ROOT / 'sample_results'):
        if base.exists():
            for path in sorted(base.rglob('*_report.json')):
                if path.name in ('manufactured_report.json', 'device_report.json'):
                    found.append(str(path.relative_to(ROOT)))
    return found


def load_study(relative):
    if relative not in list_studies():
        raise ValueError('Study path must be one of the listed study reports')
    path = (ROOT / relative).resolve()
    if ROOT not in path.parents or path.suffix != '.json':
        raise ValueError('Study path must be a report inside the repository')
    report = json.loads(path.read_text())
    if not isinstance(report, dict):
        raise ValueError('Study report must be a JSON object')
    rows = []
    records = report.get('records', [])
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError('Study report records must be a list of objects')
    for r in records:
        if r.get('status') != 'accepted':
            rows.append({'case': r.get('case'), 'method': r.get('method'), 'mesh': r.get('mesh'), 'status': r.get('status')})
            continue
        row = {k: r.get(k) for k in ('case', 'method', 'mesh', 'cells', 'anode_current_A', 'potential_error_rms_V',
                                     'electron_flux_error_relative', 'terminal_current_error_relative',
                                     'paired_electron_face_work_W', 'cell_constitutive_electron_work_W',
                                     'cell_minus_paired_electron_work_relative', 'hall_parameter_max', 'elapsed_s')}
        row['status'] = 'accepted'
        rows.append(row)
    return {'path': relative, 'suite': report.get('suite'), 'rows': rows,
            'sources_changed': report.get('sources_changed_during_study'),
            'all_accepted': report.get('all_requested_cases_accepted')}


# ------------------------------------------------------------------ HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = 'hallcyl-gui/0.8'
    timeout = 30                     # idle or slow clients release their handler thread

    def log_message(self, *_):
        pass

    def _send(self, code, body, content_type='application/json'):
        data = body if isinstance(body, bytes) else json.dumps(body, allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def _guard(self, action):
        try:
            self._send(200, action())
        except (ValueError, KeyError, TypeError, OverflowError, FileNotFoundError) as error:
            self._send(400, {'error': f'{type(error).__name__}: {error}'})
        except RuntimeError as error:
            self._send(422, {'error': f'Rejected by acceptance gates: {error}'})
        except Exception as error:  # pragma: no cover - surfaced to the user
            self._send(500, {'error': f'{type(error).__name__}: {error}', 'trace': traceback.format_exc()[-3000:]})

    def do_GET(self):
        if not self._local_request():
            return self._send(403, {'error': 'forbidden: requests must be addressed to the local GUI server'})
        path = self.path.split('?')[0]
        if path in ('/', '/index.html'):
            return self._send(200, (STATIC / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        if path == '/api/info':
            def info():
                study = _study_module()
                return {'version': '0.8.0-dev', 'methods': list(METHODS),
                        'cases': ['frozen_device'] + list(study.manufactured_cases()),
                        'device_defaults': device_defaults(), 'studies': list_studies()}
            return self._guard(info)
        if path.startswith('/api/jobs/'):
            return self._guard(lambda: job_status(path.rsplit('/', 1)[-1]))
        if path == '/api/study':
            query = dict(part.split('=', 1) for part in self.path.split('?', 1)[-1].split('&') if '=' in part)
            from urllib.parse import unquote
            return self._guard(lambda: load_study(unquote(query.get('path', ''))))
        self._send(404, {'error': 'not found'})

    def _local_request(self):
        """Only same-origin requests addressed to this loopback server (blocks cross-site and DNS-rebinding POSTs)."""
        port = self.server.server_address[1]
        allowed = {f'127.0.0.1:{port}', f'localhost:{port}'}
        origin = self.headers.get('Origin')
        return self.headers.get('Host') in allowed and (origin is None or origin in {'http://'+a for a in allowed})

    def do_POST(self):
        if not self._local_request():
            return self._send(403, {'error': 'forbidden: requests must come from the local GUI page'})
        if (self.headers.get('Content-Type') or '').split(';')[0].strip() != 'application/json':
            return self._send(415, {'error': 'Content-Type must be application/json'})
        try:
            length = int(self.headers.get('Content-Length', 0))
        except ValueError:
            return self._send(400, {'error': 'invalid Content-Length'})
        if length < 0:
            return self._send(400, {'error': 'invalid Content-Length'})
        if length > 1_000_000:
            return self._send(413, {'error': 'request too large'})
        raw = self.rfile.read(length)
        if len(raw) != length or not raw:
            # A truncated or empty body used to be read as {} and launch a default device run.
            return self._send(400, {'error': 'request body missing or truncated'})
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return self._send(400, {'error': 'invalid JSON'})
        if not isinstance(payload, dict):
            return self._send(400, {'error': 'request body must be a JSON object'})
        if self.path == '/api/current-solve':
            return self._guard(lambda: current_solve(payload))
        if self.path == '/api/device-run':
            return self._guard(lambda: start_device_job(payload))
        self._send(404, {'error': 'not found'})


def serve(port=8770, open_browser=False):
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    url = f'http://127.0.0.1:{port}/'
    print(json.dumps({'gui': url, 'root': str(ROOT)}), flush=True)
    if open_browser:
        threading.Timer(.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Local Hall-thruster framework GUI')
    parser.add_argument('--port', type=int, default=8770)
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args(argv)
    serve(args.port, args.open)


if __name__ == '__main__':
    main()
