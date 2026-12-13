"""Second XSS path: report 'method' string -> lineChart legend (<text>${se.name}</text>, index.html:117); clean directory name."""
import json, threading, subprocess, shutil
from http.server import ThreadingHTTPServer
from pathlib import Path
import hallcyl.gui.server as gui
HERE = Path(__file__).resolve().parent
gui._study_module(); fake = HERE/'fakeroot2'; shutil.rmtree(fake, ignore_errors=True); (fake/'results'/'shared_study').mkdir(parents=True)
gui.ROOT = fake; gui.RUNS = fake/'results'/'gui_runs'
evil = '<img src=x onerror=document.body.dataset.xssmethod=1>'
rec = lambda nr: {'status': 'accepted', 'case': 'tilted', 'method': evil, 'mesh': [nr, 8*nr//3, 8*nr//3], 'cells': 1, 'anode_current_A': 1.0+nr}
(fake/'results'/'shared_study'/'manufactured_report.json').write_text(json.dumps({'suite': 'x', 'records': [rec(3), rec(6)]}))
server = ThreadingHTTPServer(('127.0.0.1', 0), gui.Handler); port = server.server_address[1]
threading.Thread(target=server.serve_forever, daemon=True).start()
chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'; prof = HERE/'chrome_profile2'
try:
    r = subprocess.run([chrome, '--headless=new', '--disable-gpu', '--no-first-run', f'--user-data-dir={prof}', '--virtual-time-budget=15000', '--dump-dom', f'http://127.0.0.1:{port}/#study'],
                       capture_output=True, text=True, timeout=420, stdin=subprocess.DEVNULL)
    d = r.stdout; i = d.find('<body'); print('study tab with malicious report "method" -> rendered <body> tag:', d[i:d.find('>', i)+1])
    j = d.find('id="studytable"'); print('table cell (escaped correctly):', d[j:j+420].replace('\n', ' '))
except Exception as e: print('chrome failed', type(e).__name__, str(e)[:100])
shutil.rmtree(prof, ignore_errors=True); server.shutdown()
