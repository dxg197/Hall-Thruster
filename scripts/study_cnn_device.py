"""Compare optional current-solver modes inside the coupled xenon driver.

This short, single-seed startup checks integration and rejection behavior.
It is not a steady operating prediction or a hardware timing benchmark.
"""
from pathlib import Path
from dataclasses import asdict,replace
import argparse
import hashlib
import json
import platform
import time
import numpy as np

from hallcyl.device import DeviceConfig,load_device_config,run_device,write_device_results


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs_device/cnn_device_smoke.json')
    parser.add_argument('--model',default='sample_results/v6_cnn/model')
    parser.add_argument('--output',default='sample_results/v6_device_comparison')
    args=parser.parse_args()
    cfg=load_device_config(args.config)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    model=Path(args.model).resolve()
    if not all((model/f).is_file() for f in ('model.json','weights.npz')):
        raise FileNotFoundError('Run the CNN study or supply a complete saved model first')
    model_hashes={n:hashlib.sha256((model/n).read_bytes()).hexdigest() for n in ('model.json','weights.npz')}
    results={};start=time.perf_counter()
    for mode in ('direct','gmres','cnn'):
        case=replace(cfg,electron_solver=mode,cnn_model_directory=str(model) if mode=='cnn' else None)
        result=run_device(case,progress=lambda row:print(json.dumps({'solver':mode,**row}),flush=True))
        write_device_results(result,out/mode)
        write_json(out/mode/'config.json',asdict(case))
        results[mode]=result
    truth=results['direct'];mesh=cfg.mesh
    def error(a,b):
        return float(mesh.volume_weighted_l2(a-b)/max(mesh.volume_weighted_l2(b),1e-30))
    records={}
    for mode,result in results.items():
        md=result['metadata'];trace=result['current_solver_trace']
        linear=[row['linear_solver'] for row in trace]
        h=result['history'];refh=truth['history']
        # History field names are retained from the original physical driver.
        current_key='discharge_current_A' if 'discharge_current_A' in h else 'anode_current_A'
        records[mode]={
            'current_solver':md['current_solver'],
            'wall_clock_seconds':md['wall_clock_seconds'],
            'total_GMRES_iterations':sum(row['iterations'] for row in linear),
            'direct_fallback_calls':sum(row['used_fallback'] for row in linear),
            'max_true_relative_residual':max(row['true_relative_residual_l2'] for row in linear),
            'max_relative_current_residual':max(row['relative_current_residual'] for row in linear),
            'final_potential_relative_volume_l2_vs_direct':error(result['potential_V'],truth['potential_V']),
            'final_temperature_relative_volume_l2_vs_direct':error(result['electron_temperature_eV'],truth['electron_temperature_eV']),
            'final_ion_density_relative_volume_l2_vs_direct':error(result['ion_density_m3'],truth['ion_density_m3']),
            'current_history_max_abs_difference_A':float(np.max(np.abs(h[current_key]-refh[current_key]))),
            'relative_atom_balance_residual':md['relative_atom_balance_residual'],
            'ion_particle_face_work_defect_J':md['ion_particle_face_work_defect_J'],
            'plasma_material_residual_minus_ion_work_defect_J':md['plasma_material_residual_minus_ion_work_defect_J'],
            'supply_partition_work_defect_J':md['supply_partition_work_defect_J'],
            'accepted_closure_calls':len(trace),
        }
    report={
        'version':'0.6.0','scope':'Short single-seed coupled-driver integration comparison; no tuning on this case',
        'coordinate_system':'native cylindrical r theta z','mesh':list(mesh.shape),
        'steps':cfg.steps,'dt_s':cfg.dt_s,'duration_s':cfg.steps*cfg.dt_s,
        'base_config':asdict(cfg),'model_file_sha256':model_hashes,'results':records,
        'same_seed_and_physical_inputs':True,
        'timing_scope':'One full execution per mode, including its own startup, coil/material fields, particles, hardware and current solves. Cold costs and OS load are not averaged; these times do not establish speedup.',
        'domain_policy':'Training-only range envelope unchanged; physical device states may all reject the synthetic CNN. Rejection is recorded, not bypassed.',
        'physical_validation':False,'M1_or_GPU_tested':False,
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform()},
        'elapsed_seconds':time.perf_counter()-start,
    }
    write_json(out/'comparison_report.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
