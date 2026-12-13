"""Execute independent suites and retain exact commands, source hashes and logs."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,json,os,platform,re,subprocess,sys,time


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--jax-runtime')
    parser.add_argument('--output',default='sample_results/verification_v7')
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    out=root/args.output;out.mkdir(parents=True,exist_ok=True)
    def suite(folder):
        env=os.environ.copy();env['PYTHONPATH']=str(root/'src')
        env['OPENBLAS_NUM_THREADS']='1';env['OMP_NUM_THREADS']='1'
        if args.jax_runtime and folder in ('tests_cyl','tests_device'):
            env['PYTHONPATH']=str(Path(args.jax_runtime).resolve())+os.pathsep+env['PYTHONPATH']
        command=[sys.executable,'-m','unittest','discover','-s',folder,'-v'];start=time.perf_counter()
        result=subprocess.run(command,cwd=root,env=env,capture_output=True,text=True)
        log=result.stdout+result.stderr;(out/f'{folder}_v7.log').write_text(log)
        match=re.search(r'Ran (\d+) tests?',log);skip=re.search(r'OK \(skipped=(\d+)\)',log)
        return {'suite':folder,'command':command,'tests':int(match.group(1)) if match else 0,
            'skipped':int(skip.group(1)) if skip else 0,'returncode':result.returncode,
            'seconds':time.perf_counter()-start,'log':str((out/f'{folder}_v7.log').relative_to(root)),
            'summary':log.strip().splitlines()[-1] if log.strip() else 'no output'}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(suite,['tests','extras','tests_cyl','tests_device']))
    report={'version':'0.7.0','date':'2026-12-12','environment':{'python':platform.python_version(),
        'platform':platform.platform(),'jax_runtime_requested':bool(args.jax_runtime),'M1_or_GPU_tested':False},
        'suites':results,'tests_total':sum(row['tests'] for row in results),
        'skipped_total':sum(row['skipped'] for row in results),'all_passed':all(row['returncode']==0 for row in results),
        'source_sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted((root/'src').rglob('*.py'))}}
    (out/'verification_v7.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2))
    if not report['all_passed']:raise SystemExit(1)


if __name__=='__main__':main()
