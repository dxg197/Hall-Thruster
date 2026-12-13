"""Headless-Chrome confirmation that unescaped server strings execute in the GUI page. Uses the fakeroot made by g1_gui.py."""
import json, threading, subprocess, shutil, sys, time
from http.server import ThreadingHTTPServer
from pathlib import Path
import hallcyl.gui.server as gui
HERE = Path(__file__).resolve().parent
gui._study_module(); fake = HERE/'fakeroot'; gui.ROOT = fake; gui.RUNS = fake/'results'/'gui_runs'
server = ThreadingHTTPServer(('127.0.0.1', 0), gui.Handler); port = server.server_address[1]
threading.Thread(target=server.serve_forever, daemon=True).start()
chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
job = '20261213-000000-abcdef'
for tag, url in (('study tab', f'http://127.0.0.1:{port}/#study'), ('stored job', f'http://127.0.0.1:{port}/#job={job}')):
    prof = HERE/'chrome_profile'; shutil.rmtree(prof, ignore_errors=True)
    try:
        r = subprocess.run([chrome, '--headless=new', '--disable-gpu', '--no-first-run', f'--user-data-dir={prof}', '--virtual-time-budget=15000', '--dump-dom', url],
                           capture_output=True, text=True, timeout=240, stdin=subprocess.DEVNULL)
        d = r.stdout; i = d.find('<body'); print(tag, '-> rendered <body> tag:', d[i:d.find('>', i)+1] if i >= 0 else ('no dom', r.stderr[-300:]))
        print('   img elements injected:', d.count('<img src="x"'), '; deverr:', d[d.find('id="deverr"'):d.find('id="deverr"')+120].replace('\n', ' '))
    except Exception as e: print(tag, 'chrome failed', type(e).__name__, e)
shutil.rmtree(HERE/'chrome_profile', ignore_errors=True)
server.shutdown()
