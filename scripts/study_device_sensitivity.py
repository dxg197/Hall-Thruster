"""Bounded 80 ns integrated startup sensitivity; no temporal-order claim.

Three seeds compare two timesteps and doubled initial particle counts on the
same small plasma grid. Physical update periods and injected macro-particle
rate are matched. One additional matched-seed magnetic-refresh comparison is
optional. Every failed run is retained in the study report and on disk.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback

# Set before NumPy/SciPy imports, including in spawned worker processes.
for _thread_variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                         'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_thread_variable]='1'


def _json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def _run_one(job):
    import numpy as np
    from hallcyl.device import DeviceConfig,run_device,write_device_results
    from hallcyl.particles import XENON_MASS_KG

    case,seed,configuration,output=job
    folder=Path(output)/f'{case}_seed{seed}';folder.mkdir(parents=True,exist_ok=True)
    cfg=DeviceConfig(**configuration).validate()
    result={'case':case,'seed':seed,'config':asdict(cfg),'status':'running',
            'output_directory':str(folder),'last_progress':None}
    _json(folder/'run_report.json',result)
    start=time.perf_counter()
    def progress(value):
        result['last_progress']=value
        _json(folder/'progress.json',{'elapsed_seconds':time.perf_counter()-start,**value})
    try:
        simulation=run_device(cfg,progress=progress)
        write_device_results(simulation,folder)
        h=simulation['history'];md=simulation['metadata'];m=cfg.mesh
        volume=m.volumes_m3
        ion_mass=float(np.sum(simulation['ion_density_m3']*volume)*XENON_MASS_KG)
        work=float(md['totals']['terminal_work_J'])
        result.update(status='completed',metrics={
            'final_time_s':float(h['time_s'][-1]),
            'anode_current_A':float(h['anode_current_A'][-1]),
            'cathode_current_A':float(h['cathode_current_A'][-1]),
            'electron_temperature_volume_mean_eV':float(np.sum(simulation['electron_temperature_eV']*volume)/m.volume_m3),
            'electron_temperature_volume_rms_eV':m.volume_weighted_l2(simulation['electron_temperature_eV']),
            'potential_volume_rms_V':m.volume_weighted_l2(simulation['potential_V']),
            'ion_mass_kg':ion_mass,
            'terminal_work_J':work,
            'plasma_material_energy_defect_J':float(md['plasma_material_energy_residual_J']),
            'ion_particle_face_work_defect_J':float(md['ion_particle_face_work_defect_J']),
            'energy_defect_relative_to_terminal_work':float(md['plasma_material_energy_residual_J'])/max(abs(work),1e-300),
            'accounting_residual_after_reported_ion_defect_J':float(md['plasma_material_residual_minus_ion_work_defect_J']),
            'supply_partition_work_defect_J':float(md['supply_partition_work_defect_J']),
            'relative_atom_balance_residual':float(md['relative_atom_balance_residual']),
            'magnetic_volume_rms_T':float(h['magnetic_B_rms_T'][-1]),
            'computational_particles':int(h['computational_particles'][-1]),
        }, source_sha256=md['source_sha256_at_start'],device_wall_clock_seconds=md['wall_clock_seconds'],
            maximum_cathode_unmet_A=md['maxima']['cathode_unmet_A'],
            density_floor_cells=md['maxima']['density_floor_cells'],
            magnetic_refresh_times_s=md['magnetic_refresh_times_s'])
    except Exception as exc:
        result.update(status='failed',exception_type=type(exc).__name__,exception_message=str(exc),
                      traceback=traceback.format_exc())
        (folder/'failure_traceback.txt').write_text(result['traceback'])
    result['elapsed_seconds']=time.perf_counter()-start
    _json(folder/'run_report.json',result)
    return result


def _statistics(runs,case):
    import numpy as np
    selected=[r for r in runs if r['case']==case]
    good=[r for r in selected if r['status']=='completed']
    result={'case':case,'requested_runs':len(selected),'completed_runs':len(good),
            'failed_seeds':[r['seed'] for r in selected if r['status']!='completed'],
            'completed_seeds':[r['seed'] for r in good],'metrics':{}}
    if good:
        for key in good[0]['metrics']:
            values=np.asarray([r['metrics'][key] for r in good],dtype=float)
            result['metrics'][key]={'mean':float(values.mean()),
                'sample_standard_deviation':float(values.std(ddof=1)) if len(values)>1 else None,
                'minimum':float(values.min()),'maximum':float(values.max()),
                'peak_to_peak':float(np.ptp(values))}
    return result


def _paired_comparisons(runs):
    import numpy as np
    from hallcyl.device import DeviceConfig
    lookup={(r['case'],r['seed']):r for r in runs if r['status']=='completed'}
    comparisons=[]
    for case in ('time_1ns','particles_2x','magnetic_10ns'):
        for seed in (197,198,199):
            base=lookup.get(('baseline_2ns',seed));other=lookup.get((case,seed))
            if base is None or other is None:continue
            row={'case':case,'seed':seed,'baseline':'baseline_2ns','metric_differences':{}}
            for metric,value in other['metrics'].items():
                reference=base['metrics'][metric]
                row['metric_differences'][metric]={'difference':value-reference,
                    'relative_difference':(value-reference)/abs(reference) if reference else None}
            m=DeviceConfig(**base['config']).mesh
            with np.load(Path(base['output_directory'])/'result.npz') as a,np.load(Path(other['output_directory'])/'result.npz') as b:
                for field,label in [('potential_V','potential'),('electron_temperature_eV','electron_temperature'),
                                    ('ion_density_m3','ion_density')]:
                    difference=m.volume_weighted_l2(b[field]-a[field]);reference=m.volume_weighted_l2(a[field])
                    row[f'{label}_volume_rms_field_difference']=difference
                    row[f'{label}_relative_volume_L2_field_difference']=difference/max(reference,1e-300)
            comparisons.append(row)
    return comparisons


def run(output='sample_results/device_sensitivity_v5',workers=3,include_magnetic_refresh=False):
    import csv
    from hallcyl.device import DeviceConfig
    root=Path(__file__).resolve().parents[1]
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    cases={'baseline_2ns':{'dt_s':2e-9,'steps':40,'injected_particles_per_step':4,
             'magnetic_refresh_every':10,'thermal_update_every':10,'cex_every':5},
           'time_1ns':{'dt_s':1e-9,'steps':80,'injected_particles_per_step':2,
             'magnetic_refresh_every':20,'thermal_update_every':20,'cex_every':10},
           'particles_2x':{'dt_s':2e-9,'steps':40,'injected_particles_per_step':4,
             'magnetic_refresh_every':10,'thermal_update_every':10,'cex_every':5,
             'ion_particles_per_cell':128,'neutral_particles_per_cell':256}}
    if include_magnetic_refresh:
        cases['magnetic_10ns']={**cases['baseline_2ns'],'magnetic_refresh_every':5}
    jobs=[]
    for seed in (197,198,199):
        for case,overrides in cases.items():
            if case=='magnetic_10ns' and seed!=197:continue
            cfg=DeviceConfig(nr=2,ntheta=8,nz=4,seed=seed,**overrides)
            jobs.append((case,seed,asdict(cfg),str(output)))
    specification={
        'study':'bounded integrated stochastic startup sensitivity',
        'duration_s':80e-9,'plasma_grid':[2,8,4],'magnetic_grid':[16,8,20],
        'seeds':[197,198,199],'workers':workers,'worker_numerical_threads':1,
        'fixed_physics':'DeviceConfig defaults: xenon hybrid, finite200-turnpack, synthetic nonlinear core, closed conservative current graph, real configured supply and feed dynamics.',
        'default_physical_update_periods_s':{'magnetic':20e-9,'thermal':20e-9,'CEX':10e-9},
        'default_particle_counts_per_cell':{'ion':64,'neutral':128},
        'injection_macro_rate_s_1':2e9,
        'cases':cases,'run_count':len(jobs),
        'interpretation_limits':['Only80ns of startup on one coarse plasma mesh is covered.',
          'Three seeds quantify observed sample spread; they are not a broad uncertainty estimate.',
          'Identical seed numbers do not create identical random histories after timestep or particle-count changes.',
          'No formal temporal order, spatial convergence, equilibrium, operating-performance or experimental validation is claimed.',
          'Doubled particle case refines initial particles; injected macro rate stays fixed across all cases.',
          'The single magnetic10ns run is a matched-seed sensitivity check, not an ensemble estimate.'],
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_sha256_before_study':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in (root/'src/hallcyl').glob('*.py')}}
    _json(output/'study_specification.json',specification)
    completed=[];start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        futures={pool.submit(_run_one,job):job for job in jobs}
        for future in as_completed(futures):
            try:result=future.result()
            except Exception as exc:
                case,seed,configuration,folder=futures[future]
                result={'case':case,'seed':seed,'config':configuration,'status':'worker_failed',
                        'exception_type':type(exc).__name__,'exception_message':str(exc),'traceback':traceback.format_exc()}
            completed.append(result)
            _json(output/'completed_runs.json',completed)
            notice={k:result[k] for k in ('case','seed','status')}
            notice['completed_count']=len(completed);notice['run_count']=len(jobs)
            if result['status']=='completed':
                notice.update({k:result['metrics'][k] for k in ('anode_current_A','electron_temperature_volume_mean_eV',
                    'potential_volume_rms_V','energy_defect_relative_to_terminal_work')})
            else:notice['error']=result.get('exception_message')
            print(json.dumps(notice),flush=True)
    completed.sort(key=lambda row:(list(cases).index(row['case']),row['seed']))
    summary=[_statistics(completed,case) for case in cases]
    hashes=[r['source_sha256'] for r in completed if r['status']=='completed']
    code_consistent=all(h==specification['source_sha256_before_study'] for h in hashes)
    report={'specification':specification,'elapsed_seconds':time.perf_counter()-start,
        'completed_runs':sum(r['status']=='completed' for r in completed),
        'failed_runs':sum(r['status']!='completed' for r in completed),
        'source_code_consistent_across_completed_runs':code_consistent,
        'cases':summary,'paired_seed_comparisons':_paired_comparisons(completed),'runs':completed,
        'conclusion':'Bounded sensitivity evidence only; inspect seed spread, paired field changes and explicit energy defects before interpretation.'}
    _json(output/'study_report.json',report)
    with (output/'ensemble_summary.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['case','completed_runs','failed_runs','metric','mean','sample_standard_deviation','minimum','maximum'])
        for case in summary:
            for metric,values in case['metrics'].items():
                writer.writerow([case['case'],case['completed_runs'],len(case['failed_seeds']),metric,
                                 values['mean'],values['sample_standard_deviation'],values['minimum'],values['maximum']])
    print(json.dumps({'study_finished':True,'completed_runs':report['completed_runs'],
                      'failed_runs':report['failed_runs'],'elapsed_seconds':report['elapsed_seconds'],
                      'source_code_consistent':code_consistent,'report':str(output/'study_report.json')}),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='sample_results/device_sensitivity_v5')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--include-magnetic-refresh',action='store_true')
    args=parser.parse_args()
    if not 1<=args.workers<=3:parser.error('This bounded study permits one to three workers')
    run(args.output,args.workers,args.include_magnetic_refresh)
