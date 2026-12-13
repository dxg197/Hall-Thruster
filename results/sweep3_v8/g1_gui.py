"""GUI server probes on an ephemeral port (never 8770). RUNS/ROOT are redirected into fable3_d for file-writing tests."""
import http.client, json, socket, threading, time, sys, os, subprocess, shutil
from http.server import ThreadingHTTPServer
from pathlib import Path
import numpy as np
import hallcyl.gui.server as gui

HERE = Path(__file__).resolve().parent
# SAFETY: never write into the snapshot and never launch a real device run from this probe.
gui.RUNS = HERE/'runs_tmp'; shutil.rmtree(gui.RUNS, ignore_errors=True)
LAUNCHED = []
class FakeProcess:
    def __init__(self, command, **kw): LAUNCHED.append(command); self.stdout = iter(())
    def wait(self): time.sleep(3); return 0
gui.subprocess.Popen = FakeProcess
study = gui._study_module()            # import scripts.* from the real snapshot root first
# snapshot has no sample_results/ (frozen-state cache): substitute a synthetic frozen state so the anode_V path can be exercised
def _fake_frozen(mesh):
    case = study.manufactured_cases()['tilted']; n, T, nu, B, _ = case.state(mesh.centers, mesh); Ji, _, _ = case.currents(mesh.centers, mesh)
    return (n, T, nu, B, Ji), {}
REAL_FROZEN = study.load_frozen_state
server = ThreadingHTTPServer(('127.0.0.1', 0), gui.Handler); port = server.server_address[1]
threading.Thread(target=server.serve_forever, daemon=True).start()
local = f'127.0.0.1:{port}'

def req(method, path, body=None, headers=None, timeout=120):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    h = {'Host': local}; h.update(headers or {})
    if body is not None and 'Content-Type' not in h: h['Content-Type'] = 'application/json'
    c.request(method, path, body=body, headers=h); r = c.getresponse(); data = r.read(); c.close()
    try: js = json.loads(data)
    except Exception: js = data[:200]
    return r.status, js

s0, js0 = None, None
print('--- 0. default GUI case in this snapshot ---')
c = http.client.HTTPConnection('127.0.0.1', port); c.request('POST', '/api/current-solve', body='{}', headers={'Host': local, 'Content-Type': 'application/json'}); r = c.getresponse(); d = json.loads(r.read()); c.close()
print('POST {} (all defaults: frozen_device) ->', r.status, d.get('error', '')[:230])
study.load_frozen_state = _fake_frozen
print('--- 1. /api/current-solve payload fuzz (status, error head); frozen state replaced by a synthetic one ---')
base = {'case': 'frozen_device', 'grid': [3, 8, 8], 'methods': ['legacy']}
for label, extra in [('baseline', {}), ('anode_V NaN', 'NaN'), ('anode_V Infinity', 'Infinity'), ('anode_V 1e308', {'anode_V': 1e308}),
                     ('anode_V 0', {'anode_V': 0}), ('anode_V -1e6', {'anode_V': -1e6}), ('anode_V list', {'anode_V': [1]}),
                     ('theta_index 1e400', '1e400'), ('theta_index "x"', {'theta_index': 'x'}), ('z_index null', {'z_index': None}),
                     ('grid [2,3,3]', {'grid': [2, 3, 3]}), ('grid [2,2,2]', {'grid': [2, 2, 2]}), ('methods dup x30', {'methods': ['legacy']*30}),
                     ('case manufactured tilted', {'case': 'tilted'})]:
    if extra == 'NaN': body = '{"case":"frozen_device","grid":[3,8,8],"methods":["legacy"],"anode_V":NaN}'
    elif extra == 'Infinity': body = '{"case":"frozen_device","grid":[3,8,8],"methods":["legacy"],"anode_V":Infinity}'
    elif extra == '1e400': body = '{"case":"frozen_device","grid":[3,8,8],"methods":["legacy"],"theta_index":1e400}'
    else: body = json.dumps({**base, **extra})
    t = time.time(); s, js = req('POST', '/api/current-solve', body)
    head = js.get('error', '')[:110] if isinstance(js, dict) else js
    info = ''
    if s == 200:
        row = js['methods']['legacy']; info = f"anode_current_A={row['anode_current_A']!r} accepted={row['accepted']} residual={row['true_relative_residual']:.1e}"
    print(f'{label:26s} -> {s} {head} {info} trace={"trace" in js if isinstance(js, dict) else None} ({time.time()-t:.1f}s)')

print('--- 2. GUI device-config validation (no launch) ---')
for cfg in [{'coil_initial_current_A': 1e9}, {'discharge_voltage_V': -100.}, {'discharge_voltage_V': 0}, {'anomalous_collision_fraction': -1.},
            {'seed': -1}, {'electron_anode_inflow_temperature_eV': -5.}, {'dt_s': 1.0}, {'dt_s': 1e-300}, {'wall_sheath_averaging_time_s': 1e-300},
            {'nr': 2, 'ntheta': 682, 'nz': 3}, {'magnetic_refresh_every': 10**9}, {'electron_anode_conduction': 'bogus'}, {'steps': 0}, {'nr': 10**30}]:
    try: print(cfg, '-> accepted', gui._gui_device_config(cfg))
    except Exception as e: print(cfg, '-> rejected', type(e).__name__, str(e)[:90])

print('--- 3. stalled / truncated request bodies ---')
before = threading.active_count(); socks = []
for _ in range(40):
    time.sleep(.02); s = socket.create_connection(('127.0.0.1', port)); socks.append(s)          # connect and send nothing
time.sleep(6)
print('threads before', before, '; after 6 s with 40 idle connections', threading.active_count(), '; Handler.timeout =', gui.Handler.timeout, '; server still answers:', req('GET', '/')[0])
for s in socks: s.close()
time.sleep(1); print('threads after closing clients', threading.active_count())
n0 = len(LAUNCHED)
s = socket.create_connection(('127.0.0.1', port))
s.sendall(f'POST /api/device-run HTTP/1.1\r\nHost: {local}\r\nContent-Type: application/json\r\nContent-Length: 1000\r\n\r\n'.encode())
time.sleep(.5); s.shutdown(socket.SHUT_WR); reply = s.recv(400); s.close()
print('POST /api/device-run, Content-Length: 1000, client aborts before sending any body ->', reply.split(b'\r\n')[0], reply.split(b'\r\n\r\n')[-1][:80], '; device runs launched:', len(LAUNCHED)-n0)
if len(LAUNCHED) > n0: print('   launched command:', ' '.join(LAUNCHED[-1][1:5]), '... config file:', Path(LAUNCHED[-1][5]).read_text())
time.sleep(4)
st, js = req('POST', '/api/device-run', '', {'Content-Type': 'application/json'}); print('POST /api/device-run with empty body ->', st, js, '(default 200-step DeviceConfig run)')
time.sleep(4)
print('--- 4. HTTP method / header handling ---')
for label, (m, p, b, h) in {'OPTIONS preflight': ('OPTIONS', '/api/device-run', None, {'Origin': 'http://evil.example', 'Access-Control-Request-Method': 'POST'}),
        'GET cross-origin (Origin evil)': ('GET', '/api/info', None, {'Origin': 'http://evil.example'}),
        'GET no Origin (e.g. <script src>)': ('GET', '/api/info', None, {}),
        'GET Host localhost': ('GET', '/', None, {'Host': f'localhost:{port}'}),
        'GET Host rebinding': ('GET', '/api/info', None, {'Host': f'attacker.example:{port}'}),
        'POST text/plain': ('POST', '/api/device-run', '{}', {'Content-Type': 'text/plain'}),
        'POST json;charset + Origin local': ('POST', '/api/current-solve', '{"grid":[1,1,1]}', {'Content-Type': 'application/json; charset=utf-8', 'Origin': f'http://{local}'}),
        'POST too large': ('POST', '/api/current-solve', '{"a":"' + 'x'*1_000_001 + '"}', {}),
        'GET /api/jobs/../../etc': ('GET', '/api/jobs/..%2F..%2Fetc', None, {}),
        'GET /static traversal': ('GET', '/../../etc/passwd', None, {}),
        'GET study traversal': ('GET', '/api/study?path=..%2F..%2F..%2Fetc%2Fpasswd', None, {}),
        'GET study abs': ('GET', '/api/study?path=%2Fetc%2Fpasswd', None, {})}.items():
    try:
        s, js = req(m, p, b, h); print(f'{label:36s} -> {s} {str(js)[:90]}')
    except Exception as e: print(f'{label:36s} -> EXC {type(e).__name__} {e}')

print('--- 5. unescaped strings reaching innerHTML: study path, report "method", stored-job metadata ---')
fake = HERE/'fakeroot'; shutil.rmtree(fake, ignore_errors=True)
evil_dir = '<img src=x onerror=document.body.dataset.xssname=1>'
(fake/'results'/evil_dir).mkdir(parents=True)
rec = lambda method, nr: {'status': 'accepted', 'case': 'tilted', 'method': method, 'mesh': [nr, 8*nr//3, 8*nr//3], 'cells': 1, 'anode_current_A': 1.0+nr}
report = {'suite': 'x', 'records': [rec('<img src=x onerror=document.body.dataset.xssmethod=1>', 3), rec('<img src=x onerror=document.body.dataset.xssmethod=1>', 6)]}
(fake/'results'/evil_dir/'manufactured_report.json').write_text(json.dumps(report))
job = '20261213-000000-abcdef'; out = fake/'results'/'gui_runs'/job/'output'; out.mkdir(parents=True)
(out.parent/'input_config.json').write_text('{}')
(out/'history.csv').write_text('step,time_s,anode_current_A,electron_temperature_min_eV,electron_temperature_max_eV\n0,0,1,1,1\n1,1e-9,1,1,1\n')
(out/'metadata.json').write_text(json.dumps({'thrust': {'status': '<img src=x onerror=document.body.dataset.xssjob=1>', 'definition': 'd', 'second_half_mean_thrust_N': 0.,
    'specific_impulse_s': None, 'thrust_to_power_mN_per_kW': None, 'components_N': {'exhaust_ions': 0, 'exhaust_neutrals': 0, 'channel_momentum_change': 0, 'exit_electron_pressure': 0}}}))
z = np.ones((3, 8, 8)); np.savez(out/'result.npz', potential_V=z, electron_temperature_eV=z, ion_density_m3=z)
gui.ROOT = fake; gui.RUNS = fake/'results'/'gui_runs'
s, info = req('GET', '/api/info'); print('GET /api/info studies:', info['studies'])
s, st = req('GET', '/api/study?path='+__import__('urllib.parse').parse.quote(info['studies'][0])); print('GET /api/study ->', s, 'method field:', st['rows'][0]['method'])
s, jb = req('GET', '/api/jobs/'+job); print('GET /api/jobs/<stored id> ->', s, 'thrust.status:', jb['metadata']['thrust']['status'])
chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
def dom(url):
    prof = HERE/'chrome_profile'; shutil.rmtree(prof, ignore_errors=True)
    r = subprocess.run([chrome, '--headless=new', '--disable-gpu', '--no-first-run', f'--user-data-dir={prof}', '--virtual-time-budget=10000', '--dump-dom', url],
                       capture_output=True, text=True, timeout=90, stdin=subprocess.DEVNULL)
    return r.stdout
if os.path.exists(chrome):
    for url in (f'http://127.0.0.1:{port}/#study', f'http://127.0.0.1:{port}/#job={job}'):
        try:
            d = dom(url); body = d[d.find('<body'):d.find('<body')+200]
            print('headless Chrome', url.split('/')[-1], '-> <body> tag:', body.split('>')[0]+'>')
        except Exception as e: print('chrome failed', type(e).__name__, e)

print('--- 6. stored job with missing/malformed files ---')
job2 = '20261213-000001-abcdef'; out2 = fake/'results'/'gui_runs'/job2/'output'; out2.mkdir(parents=True); (out2/'metadata.json').write_text('{}')
s, js = req('GET', '/api/jobs/'+job2); print('missing input_config.json ->', s, str(js)[:160])
(fake/'results'/'bad').mkdir(); (fake/'results'/'bad'/'device_report.json').write_text(json.dumps({'records': [1, 2]}))
s, js = req('GET', '/api/study?path=results/bad/device_report.json'); print('report with non-object records ->', s, str(js)[:160])
server.shutdown(); server.server_close()
