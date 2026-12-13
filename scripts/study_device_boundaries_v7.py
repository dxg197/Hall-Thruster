"""Short coupled boundary-policy checks, not an operating-thruster validation.

The four runs share geometry, power inputs, particle seed, timestep and finite
winding/core/return-current feedback. Changes are introduced one at a time:
current reconstruction, cathode plasma-reservoir temperature, anode conductive
closure. Reservoir choices are sensitivity cases, not measured device data.
"""
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import hashlib
import json
import platform
import time

import numpy as np

from hallcyl.device import DeviceConfig, run_device, write_device_results
from hallcyl.energy_audit import audit_device_energy_history


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='sample_results/v7_boundaries/device')
    parser.add_argument('--steps',type=int,default=16)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    output=Path(args.output)
    if not output.is_absolute():output=root/output
    output.mkdir(parents=True,exist_ok=True)
    base=DeviceConfig(nr=3,ntheta=8,nz=8,steps=args.steps,dt_s=1e-9,
        neutral_particles_per_cell=64,ion_particles_per_cell=64,
        magnetic_refresh_every=4,thermal_update_every=4,cex_every=4,
        electron_current_reconstruction='legacy')
    improved=replace(base,electron_current_reconstruction='boundary_constrained')
    hotter=replace(improved,electron_cathode_inflow_temperature_eV=3.)
    cases=[('legacy_fixed2',base),('boundary_fixed2',improved),
           ('boundary_cathode3',hotter),
           ('boundary_anode_outflow',replace(hotter,electron_anode_conduction='zero_flux'))]
    report={'version':'0.7.0','date':'2026-12-12',
        'purpose':'Short coupled verification and boundary-closure sensitivity',
        'predictive_validation':False,'steady_state_demonstrated':False,
        'thermal_parameters_measured':False,'particle_seed':base.seed,
        'environment':{'python':platform.python_version(),'numpy':np.__version__,
                       'platform':platform.platform(),'M1_or_GPU_tested':False},
        'study_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_sha256_at_start':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((root/'src'/'hallcyl').rglob('*.py'))},'cases':[]}
    started=time.perf_counter()
    for name,cfg in cases:
        directory=output/name
        directory.mkdir(exist_ok=True)
        (directory/'config.json').write_text(json.dumps(asdict(cfg),indent=2)+'\n')
        result=run_device(cfg)
        write_device_results(result,directory)
        audit=audit_device_energy_history(result['history'])
        (directory/'energy_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        md=result['metadata'];h=result['history'];totals=md['totals']
        energy_scale=max(md['initial_electron_energy_J'],abs(totals['terminal_work_J']),1e-300)
        ledger_error=0.
        for terminal in ('anode','cathode'):
            prefix=f'electron_{terminal}_'
            ledger_error=max(ledger_error,abs(totals[prefix+'energy_out_J']-
                totals[prefix+'advective_outward_J']-totals[prefix+'conductive_outward_J']))
        summary={'name':name,'config':asdict(cfg),'elapsed_s':md['wall_clock_seconds'],
            'simulation_time_s':float(h['time_s'][-1]),
            'initial_current_A':float(h['anode_current_A'][0]),
            'final_current_A':float(h['anode_current_A'][-1]),
            'final_voltage_V':float(h['discharge_voltage_V'][-1]),
            'minimum_temperature_eV':float(np.min(h['electron_temperature_min_eV'])),
            'maximum_temperature_eV':float(np.max(h['electron_temperature_max_eV'])),
            'final_magnetic_rms_T':float(h['magnetic_B_rms_T'][-1]),
            'current_relative_residual':md['maxima']['electron_current_relative'],
            'relative_atom_balance_residual':md['relative_atom_balance_residual'],
            'ion_particle_face_work_defect_J':md['ion_particle_face_work_defect_J'],
            'ion_work_defect_fraction_terminal':md['ion_particle_face_work_defect_J']/max(abs(totals['terminal_work_J']),1e-300),
            'unexplained_energy_residual_J':md['plasma_material_residual_minus_ion_work_defect_J'],
            'unexplained_energy_fraction':md['plasma_material_residual_minus_ion_work_defect_J']/energy_scale,
            'terminal_component_ledger_error_J':ledger_error,
            'terminal_energy_components_J':{k:v for k,v in totals.items()
                if k.startswith(('electron_anode_','electron_cathode_'))},
            'cathode_attachment_energy_gap_J':totals['cathode_attachment_energy_gap_J'],
            'final_current_diagnostics':md['final_current_diagnostics'],
            'energy_audit':audit}
        summary['passed']=(summary['current_relative_residual']<=1e-8
            and summary['relative_atom_balance_residual']<1e-11
            and summary['minimum_temperature_eV']>0
            and abs(summary['unexplained_energy_fraction'])<1e-9
            and ledger_error/energy_scale<1e-11)
        report['cases'].append(summary)
        print(json.dumps({k:summary[k] for k in ('name','final_current_A','elapsed_s','passed')}),flush=True)
        (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    report['wall_clock_seconds']=time.perf_counter()-started
    report['source_unchanged_during_study']=all(hashlib.sha256((root/name).read_bytes()).hexdigest()==value
        for name,value in report['source_sha256_at_start'].items())
    report['all_passed']=(all(row['passed'] for row in report['cases'])
                          and report['source_unchanged_during_study'])
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if not report['all_passed']:raise SystemExit(1)


if __name__=='__main__':main()
