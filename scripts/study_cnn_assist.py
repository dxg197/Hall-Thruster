"""Fit and benchmark a real cylindrical CNN on the actual Hall current matrix.

The data are prescribed-state synthetic sequences, not kinetic thruster runs.
Whole sequence groups are split before fitting.  No reference boundary current
or current-step reference potential enters the CNN's features or correction.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import time
import numpy as np
import scipy

from hallcyl.mesh import CylindricalMesh
from hallcyl.constants import QE
from hallcyl.open_transport import HybridElectronCurrent
from hallcyl.cnn_features import (FEATURE_NAMES,FEATURE_UNITS,feature_contract,
    operator_contract,build_cnn_features,axial_linear_potential,
    physical_state_summary,make_training_domain,validate_cnn_context)
from hallcyl.cnn import CNNConfig,CylindricalResidualCNN


ROOT=Path(__file__).resolve().parents[1]


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def hashes():
    paths=['src/hallcyl/open_transport.py','src/hallcyl/cnn.py',
           'src/hallcyl/cnn_features.py','scripts/study_cnn_assist.py']
    return {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}


def verified_dataset_sha256(out, *, expected_model_sha256=None):
    """Reject changed staged inputs before fitting or evaluating a checkpoint."""
    digest=hashlib.sha256((out/'dataset.npz').read_bytes()).hexdigest()
    recorded=json.loads((out/'generation_report.json').read_text()).get('dataset_sha256')
    if not isinstance(recorded,str) or digest!=recorded:
        raise ValueError('Dataset SHA256 differs from the data-generation record')
    if expected_model_sha256 is not None and digest!=expected_model_sha256:
        raise ValueError('Dataset SHA256 differs from the trained checkpoint metadata')
    return digest


def state_arrays(mesh,parameters,step,steps):
    """Analytic states with div B=0: Br~1/r, Btheta~1/r, Bz constant."""
    r,theta,z=np.moveaxis(mesh.centers_rtheta_z,-1,0)
    s=step/max(steps-1,1);phase=parameters['phase']+s*parameters['phase_drift']
    mode=parameters['mode'];profile=np.sin(np.pi*z/mesh.length_m)
    radial=(r-.5*(mesh.r_inner_m+mesh.r_outer_m))/(mesh.r_outer_m-mesh.r_inner_m)
    n0=parameters['density']*(1+s*parameters['density_drift'])
    density=n0*(1+parameters['modulation']*np.cos(mode*theta-phase)*profile
                  +parameters['radial_gradient']*radial)
    temp=parameters['temperature']*(1+s*parameters['temperature_drift'])*(1+.12*np.sin(mode*theta-phase+.4)*profile)
    nu=np.full(mesh.shape,parameters['collision']*(1+s*parameters['collision_drift']))
    B=np.zeros(mesh.shape+(3,));br=parameters['Br']*(1+s*parameters['magnetic_drift'])
    B[...,0]=br*.04/r;B[...,1]=parameters['swirl']*br*.04/r
    B[...,2]=parameters['tilt']*br
    Ji=np.zeros_like(B)
    Ji[...,2]=QE*n0*parameters['ion_speed']*(1+.08*np.cos(mode*theta-phase))
    voltage=parameters['voltage']*(1+s*parameters['voltage_drift'])
    return density,temp,nu,B,Ji,voltage


def assemble_saved(solver,data,index):
    return solver.assemble(data['density_m3'][index],data['temperature_eV'][index],
        data['collision_frequency_s_1'][index],data['magnetic_rtheta_z_T'][index],
        data['ion_current_rtheta_z_A_m2'][index],float(data['anode_V'][index]))


def specification(args):
    if args.groups<10 or args.states<2:raise ValueError('At least10 groups and2states are required')
    groups=np.random.default_rng(args.seed).permutation(args.groups)
    ntrain=int(.6*args.groups);nval=int(.2*args.groups)
    mesh=CylindricalMesh(*args.mesh,.03,.05,.03)
    return {
      'version':'0.6.0','data_scope':'synthetic prescribed-state electron-current sequences; no particle or transient-physics evolution',
      'seed':args.seed,'groups':args.groups,'states_per_group':args.states,
      'train_group_ids':groups[:ntrain].tolist(),'validation_group_ids':groups[ntrain:ntrain+nval].tolist(),
      'test_group_ids':groups[ntrain+nval:].tolist(),
      'split_policy':'Whole prescribed-state sequences; all states and cells remain in their group. Final test is not used for fitting or epoch selection.',
      'mesh':{'nr':mesh.nr,'ntheta':mesh.ntheta,'nz':mesh.nz,'r_inner_m':.03,'r_outer_m':.05,'length_m':.03},
      'feature_contract':feature_contract(mesh),'operator_contract':operator_contract(),
      'baseline':'Axial linear potential for the first state; previous accepted direct potential for later states.',
      'reference_solver':'Direct solve of actual assembled full-Hall current matrix, with physical acceptance.',
      'CNN':{'width':args.width,'blocks':args.blocks,'seed':197,'residual_scale':.25},
      'training':{'epochs':args.epochs,'batch_size':8,'learning_rate':1e-3,'seed':4197,
                  'patience':40,'normalize_features':True,'target_scale':100.,'gradient_clip_norm':5.},
      'benchmark':{'rtol':1e-12,'atol':1e-14,'maxiter':100,'restart':40,
                   'preconditioner':args.preconditioner,'fallback_direct':True,'repeats':args.repeats},
      'gate':'Training-only physical-summary box with10%range padding; CNN candidate additionally requires a smaller true residual than its baseline in gated evaluation.',
      'selection_policy':'This architecture, epoch budget, split, tolerances and baselines are saved before data generation. Best epoch selected on validation only.',
    }


def generate(spec,out):
    started=time.perf_counter();before=hashes();rng=np.random.default_rng(spec['seed']+1)
    mesh=CylindricalMesh(**spec['mesh']);solver=HybridElectronCurrent(mesh)
    arrays={k:[] for k in ['density_m3','temperature_eV','collision_frequency_s_1',
        'magnetic_rtheta_z_T','ion_current_rtheta_z_A_m2','anode_V','potential_V',
        'face_current_A','baseline_potential_V','features','target_correction_V','group_id','step_id']}
    parameters=[];training_systems=[];references=[];steps=spec['states_per_group']
    for group in range(spec['groups']):
        p={'density':float(rng.uniform(.7e17,1.6e17)),
           'temperature':float(rng.uniform(4.,11.)),
           'collision':float(10**rng.uniform(np.log10(2e7),np.log10(1.8e8))),
           'Br':float(rng.uniform(.004,.014)),'tilt':float(rng.uniform(-.32,.32)),
           'swirl':float(rng.uniform(-.08,.08)),'voltage':float(rng.uniform(60.,140.)),
           'modulation':float(rng.uniform(.08,.32)),'phase':float(rng.uniform(0,2*np.pi)),
           'mode':int(rng.choice([1,2])),'phase_drift':float(rng.uniform(-.35,.35)),
           'radial_gradient':float(rng.uniform(-.2,.2)),'ion_speed':float(rng.uniform(600.,1600.)),
           'density_drift':float(rng.uniform(-.1,.1)),'temperature_drift':float(rng.uniform(-.1,.1)),
           'collision_drift':float(rng.uniform(-.08,.08)),'magnetic_drift':float(rng.uniform(-.06,.06)),
           'voltage_drift':float(rng.uniform(-.12,.12))}
        parameters.append({'group_id':group,**p});previous=None
        for step in range(steps):
            n,T,nu,B,Ji,V=state_arrays(mesh,p,step,steps)
            system=solver.assemble(n,T,nu,B,Ji,V)
            baseline=axial_linear_potential(system) if previous is None else previous.copy()
            result=solver.solve_assembled(system,linear_solver='direct',rtol=1e-12,atol=1e-14)
            x=build_cnn_features(system,baseline,expected_contract=spec['feature_contract'])
            vals={'density_m3':n,'temperature_eV':T,'collision_frequency_s_1':nu,
                  'magnetic_rtheta_z_T':B,'ion_current_rtheta_z_A_m2':Ji,'anode_V':V,
                  'potential_V':result.potential_V,'face_current_A':solver.faces.flatten(result.total_face_current_A),
                  'baseline_potential_V':baseline,'features':x,'target_correction_V':result.potential_V-baseline,
                  'group_id':group,'step_id':step}
            for key,value in vals.items():arrays[key].append(value)
            references.append({'case_id':len(references),'group_id':group,'step_id':step,
                'assembly_seconds':system.assembly_seconds,'reference_solve_seconds':result.metadata['linear_solver']['total_seconds'],
                'relative_current_residual':result.relative_current_residual,
                'true_relative_residual_l2':result.metadata['linear_solver']['true_relative_residual_l2'],
                'anode_current_A':result.anode_current_A,'terminal_power_W':result.terminal_power_W})
            if group in spec['train_group_ids']:training_systems.append(system)
            previous=result.potential_V.copy()
        if (group+1)%5==0:print(json.dumps({'stage':'generate','groups_completed':group+1,'seconds':time.perf_counter()-started}),flush=True)
    data={k:np.asarray(v) for k,v in arrays.items()}
    data['cell_volumes_m3']=mesh.volumes_m3
    for split,key in [('train','train_group_ids'),('validation','validation_group_ids'),('test','test_group_ids')]:
        data[split+'_case_ids']=np.flatnonzero(np.isin(data['group_id'],spec[key]))
    assert not (set(data['train_case_ids'])&set(data['validation_case_ids']) or set(data['train_case_ids'])&set(data['test_case_ids']))
    domain=make_training_domain(training_systems,padding_fraction=.10)
    np.savez_compressed(out/'dataset.npz',**data)
    write_json(out/'sequence_parameters.json',parameters)
    write_json(out/'training_domain.json',domain)
    report={'cases':len(references),'independent_groups':spec['groups'],'references':references,
            'generation_seconds':time.perf_counter()-started,'source_hashes':before,
            'source_unchanged_during_generation':before==hashes(),
            'dataset_sha256':hashlib.sha256((out/'dataset.npz').read_bytes()).hexdigest(),
            'no_current_step_truth_in_features':True,'no_reference_boundary_current_input':True}
    if not report['source_unchanged_during_generation']:raise RuntimeError('Source changed during data generation')
    write_json(out/'generation_report.json',report)
    return data


def fit(spec,out,data):
    train=data['train_case_ids'];val=data['validation_case_ids']
    domain=json.loads((out/'training_domain.json').read_text())
    model=CylindricalResidualCNN(CNNConfig(**spec['CNN']),feature_names=FEATURE_NAMES,
        feature_units=FEATURE_UNITS,geometry_contract=spec['feature_contract'],operator_contract=spec['operator_contract'],
        metadata={'training_domain':domain,'data_scope':spec['data_scope'],
                  'feature_builder':'hallcyl.cnn_features.build_cnn_features',
                  'prediction_units':'V','prediction_role':'potential correction to a supplied physical baseline',
                  'dataset_sha256':verified_dataset_sha256(out),
                  'train_group_ids':spec['train_group_ids'],'validation_group_ids':spec['validation_group_ids'],
                  'test_group_ids':spec['test_group_ids'],'test_targets_used_for_selection':False})
    report=model.fit(data['features'][train],data['target_correction_V'][train],
        data['features'][val],data['target_correction_V'][val],data['cell_volumes_m3'],
        **spec['training'],training_groups=data['group_id'][train],validation_groups=data['group_id'][val],
        progress=lambda row:print(json.dumps({'stage':'train',**row}),flush=True),log_every=10)
    model.save(out/'model')
    write_json(out/'training_report.json',report)
    return model


def field_error(mesh,guess,truth):
    return float(mesh.volume_weighted_l2(guess-truth)/max(mesh.volume_weighted_l2(truth),1e-30))


def raw_diagnostics(system,guess,truth_phi,truth_current):
    flux=system.face_currents_from_potential(guess);f=system.faces
    terminal=system.anode_V*np.sum(flux[f.anode])-system.cathode_V*np.sum(flux[f.cathode])
    emf=-(f.D@np.asarray(guess).ravel()+system.boundary_gradient_V_m)*f.distance
    emf+=system.inductive_face_V_m[np.arange(f.nfaces),f.axis]*f.distance
    return {'potential_relative_volume_l2':field_error(system.mesh,guess,truth_phi),
            'current_relative_l2':float(np.linalg.norm(flux-truth_current)/max(np.linalg.norm(truth_current),1e-30)),
            'true_residual_l2':float(np.linalg.norm(system.residual(guess))),
            'anode_current_A':float(np.sum(flux[f.anode])),
            'local_current_max_residual_A':float(np.max(np.abs(f.incidence@flux))),
            'terminal_minus_face_work_W':float(terminal-np.dot(flux,emf)),
            'accepted_physical_solution':False}


def evaluate(spec,out,data,model):
    model_data_hash=model.metadata.get('dataset_sha256')
    if not isinstance(model_data_hash,str):
        raise ValueError('Checkpoint is missing its supervised dataset SHA256')
    verified_dataset_sha256(out,expected_model_sha256=model_data_hash)
    started=time.perf_counter();before=hashes();mesh=CylindricalMesh(**spec['mesh'])
    solver=HybridElectronCurrent(mesh);test=data['test_case_ids'];settings=spec['benchmark'].copy()
    repeats=settings.pop('repeats');rng=np.random.default_rng(spec['seed']+2)
    domain=json.loads((out/'training_domain.json').read_text())
    context={'feature_names':FEATURE_NAMES,'feature_units':FEATURE_UNITS,
             'geometry_contract':spec['feature_contract'],'operator_contract':operator_contract()}
    # Single-state inference is the actual deployment shape; report cold JIT separately.
    begin=time.perf_counter();model.predict(data['features'][test[:1]],**context)
    compile_seconds=time.perf_counter()-begin
    records=[];predictions=[];corrected=[];gated_corrected=[];timing_rows=[]
    for index in test:
        system=assemble_saved(solver,data,index);baseline=data['baseline_potential_V'][index]
        truth=data['potential_V'][index];true_current=data['face_current_A'][index]
        feature_started=time.perf_counter()
        x=build_cnn_features(system,baseline,expected_contract=spec['feature_contract'])
        feature_build_seconds=time.perf_counter()-feature_started
        np.testing.assert_array_equal(x,data['features'][index])
        domain_check=validate_cnn_context(system,feature_spec=spec['feature_contract'],domain=domain)
        begin=time.perf_counter();delta=model.predict(x[None],**context)[0].astype(float)
        inference_seconds=time.perf_counter()-begin;guess=baseline+delta
        predictions.append(guess)
        better=np.linalg.norm(system.residual(guess))<np.linalg.norm(system.residual(baseline))
        use_cnn=bool(domain_check['accepted'] and better)
        extrap=baseline.copy()
        if data['step_id'][index]>=2:
            extrap=2*data['potential_V'][index-1]-data['potential_V'][index-2]
        guesses={'zero':np.zeros(mesh.shape),'axial_linear':axial_linear_potential(system),
                 'previous_or_axial':baseline,'extrapolated_or_previous':extrap,
                 'cnn_unconditional':guess,'cnn_gated':guess if use_cnn else baseline}
        measurements={name:[] for name in [*guesses,'direct']}
        for repeat in range(repeats):
            for label in rng.permutation(list(measurements)):
                prep_start=time.perf_counter();this_guess=guesses.get(label)
                preparation_seconds=0.
                if label in ('cnn_unconditional','cnn_gated'):
                    dc=validate_cnn_context(system,feature_spec=spec['feature_contract'],domain=domain) if label=='cnn_gated' else {'accepted':True}
                    if dc['accepted']:
                        inference_features=build_cnn_features(system,baseline,expected_contract=spec['feature_contract'])
                        d=model.predict(inference_features[None],**context)[0].astype(float)
                        candidate=baseline+d
                        if label=='cnn_gated':
                            candidate=candidate if np.linalg.norm(system.residual(candidate))<np.linalg.norm(system.residual(baseline)) else baseline
                        this_guess=candidate
                    else:
                        this_guess=baseline
                    preparation_seconds=time.perf_counter()-prep_start
                else:
                    if label=='zero':this_guess=np.zeros(mesh.shape)
                    elif label=='axial_linear':this_guess=axial_linear_potential(system)
                    elif label=='previous_or_axial':this_guess=baseline.copy()
                    elif label=='extrapolated_or_previous':
                        this_guess=2*data['potential_V'][index-1]-data['potential_V'][index-2] if data['step_id'][index]>=2 else baseline.copy()
                    preparation_seconds=time.perf_counter()-prep_start
                begin=time.perf_counter()
                result=solver.solve_assembled(system,initial_guess=this_guess,
                    linear_solver='direct' if label=='direct' else 'gmres',**settings)
                elapsed=time.perf_counter()-begin
                linear=result.metadata['linear_solver']
                measurement={'repeat':repeat,'iterations':int(linear['iterations']),
                    'matvec_count':int(linear['matvec_count']),
                    'linear_and_recovery_seconds':elapsed,'preparation_seconds':preparation_seconds,
                    'total_after_assembly_seconds':elapsed+preparation_seconds,
                    'total_with_shared_assembly_seconds':elapsed+preparation_seconds+system.assembly_seconds,
                    'fallback_used':bool(linear['used_fallback']),
                    'true_relative_residual_l2':float(linear['true_relative_residual_l2']),
                    'relative_current_residual':result.relative_current_residual,
                    'corrected_potential_relative_volume_l2':field_error(mesh,result.potential_V,truth),
                    'corrected_current_relative_l2':float(np.linalg.norm(solver.faces.flatten(result.total_face_current_A)-true_current)/max(np.linalg.norm(true_current),1e-30)),
                    'anode_current_A':result.anode_current_A,
                    'terminal_minus_face_work_W':result.metadata['terminal_minus_face_work_W']}
                measurements[label].append(measurement)
                if repeat==0 and label=='cnn_unconditional':corrected.append(result.potential_V)
                if repeat==0 and label=='cnn_gated':gated_corrected.append(result.potential_V)
        raw=raw_diagnostics(system,guess,truth,true_current)
        record={'case_id':int(index),'group_id':int(data['group_id'][index]),'step_id':int(data['step_id'][index]),
                'assembly_seconds':system.assembly_seconds,'feature_build_seconds':feature_build_seconds,
                'single_inference_seconds':inference_seconds,
                'domain_accepted':domain_check['accepted'],'domain_reasons':domain_check['reasons'],
                'CNN_true_residual_better_than_baseline':bool(better),'CNN_gated_used':use_cnn,
                'baseline_raw':raw_diagnostics(system,baseline,truth,true_current),'CNN_raw':raw,
                'measurements':measurements}
        records.append(record)
        if len(records)%10==0:print(json.dumps({'stage':'evaluate','test_cases_completed':len(records),'seconds':time.perf_counter()-started}),flush=True)
    def aggregate(label,subset=None):
        rows=records if subset is None else [r for r in records if subset(r)]
        if not rows:return None
        per_case=[{key:float(np.median([m[key] for m in r['measurements'][label]]))
                   for key in ('iterations','matvec_count','total_after_assembly_seconds','total_with_shared_assembly_seconds','linear_and_recovery_seconds','preparation_seconds')}
                  for r in rows]
        all_m=[m for r in rows for m in r['measurements'][label]]
        return {'cases':len(rows),'total_iterations_one_median_repeat':int(sum(r['iterations'] for r in per_case)),
            'median_iterations':float(np.median([r['iterations'] for r in per_case])),
            'sum_per_case_median_total_seconds':float(sum(r['total_after_assembly_seconds'] for r in per_case)),
            'sum_per_case_median_with_assembly_seconds':float(sum(r['total_with_shared_assembly_seconds'] for r in per_case)),
            'median_total_seconds':float(np.median([r['total_after_assembly_seconds'] for r in per_case])),
            'sum_per_case_median_inference_gate_seconds':float(sum(r['preparation_seconds'] for r in per_case)),
            'fallback_solves_all_repeats':sum(m['fallback_used'] for m in all_m),
            'max_corrected_potential_error':max(m['corrected_potential_relative_volume_l2'] for m in all_m),
            'max_corrected_current_error':max(m['corrected_current_relative_l2'] for m in all_m),
            'max_true_relative_residual_l2':max(m['true_relative_residual_l2'] for m in all_m),
            'max_relative_current_residual':max(m['relative_current_residual'] for m in all_m),
            'max_abs_terminal_face_work_defect_W':max(abs(m['terminal_minus_face_work_W']) for m in all_m)}
    # Explicitly test operator feature rotation and the trained CNN's seam behavior.
    index=int(test[0]);system=assemble_saved(solver,data,index);shift=3
    rotated=solver.assemble(np.roll(system.ne_m3,shift,1),np.roll(system.temperature_eV,shift,1),
        np.roll(system.collision_frequency_s_1,shift,1),np.roll(system.B_T,shift,1),
        np.roll(system.ion_current_rtheta_z_A_m2,shift,1),system.anode_V,system.cathode_V)
    xr=build_cnn_features(rotated,np.roll(data['baseline_potential_V'][index],shift,1))
    y=model.predict(data['features'][index:index+1],**context)[0]
    yr=model.predict(xr[None],**context)[0]
    outside=solver.assemble(system.ne_m3*10,system.temperature_eV,system.collision_frequency_s_1,
                            system.B_T,system.ion_current_rtheta_z_A_m2,system.anode_V*3)
    ood=validate_cnn_context(outside,feature_spec=spec['feature_contract'],domain=domain)
    wrong_mesh=feature_contract(CylindricalMesh(mesh.nr,mesh.ntheta*2,mesh.nz,.03,.05,.03))
    mismatch_rejected=False
    try:model.predict(data['features'][index:index+1],geometry_contract=wrong_mesh)
    except ValueError:mismatch_rejected=True
    summary={}
    for key in ('potential_relative_volume_l2','current_relative_l2'):
        for family in ('baseline_raw','CNN_raw'):
            values=[r[family][key] for r in records]
            summary[family+'_'+key]={'median':float(np.median(values)),'max':float(max(values))}
    report={'version':'0.6.0','scope':spec['data_scope'],'coordinate_system':'native cylindrical r theta z',
        'mesh':spec['mesh'],'independent_groups':spec['groups'],'test_groups':len(spec['test_group_ids']),
        'test_cases':len(test),'train_cases':len(data['train_case_ids']),'validation_cases':len(data['validation_case_ids']),
        'parameter_count':model.parameter_count,'operator':'actual assembled Hall electron-current matrix; not manufactured Poisson',
        'unknown_terminal_currents':'recovered from proposed/corrected potential with physical electrode closure; no reference boundary-current input',
        'heldout_groups':spec['test_group_ids'],'raw_error_summary':summary,
        'domain_accepted_test_cases':sum(r['domain_accepted'] for r in records),
        'gated_CNN_used_test_cases':sum(r['CNN_gated_used'] for r in records),
        'solver_aggregates':{label:aggregate(label) for label in records[0]['measurements']},
        'cold_start_aggregates':{label:aggregate(label,lambda r:r['step_id']==0) for label in records[0]['measurements']},
        'continuation_aggregates':{label:aggregate(label,lambda r:r['step_id']>0) for label in records[0]['measurements']},
        'records':records,'benchmark_settings':spec['benchmark'],
        'timing_scope':'Three randomized strategy-order repeats by default. Per-case median times include feature construction, model prediction/context validation and the gated residual comparisons for CNN, plus all preconditioner setup, solve, acceptance and recovery. Shared physical assembly is reported separately and in an additional total; this is a current-solve benchmark, not a complete-simulation speedup.',
        'cold_single_state_inference_compile_and_execution_seconds':compile_seconds,
        'total_evaluation_seconds':time.perf_counter()-started,
        'rotation_check':{'shift_cells':shift,'feature_max_abs_difference':float(np.max(np.abs(xr-np.roll(data['features'][index],shift,1)))),
                          'CNN_delta_max_abs_error_V':float(np.max(np.abs(yr-np.roll(y,shift,1))))},
        'OOD_probe':{'rejected':not ood['accepted'],'reasons':ood['reasons']},
        'wrong_mesh_rejected':mismatch_rejected,'source_hashes':before,
        'source_unchanged_during_evaluation':before==hashes(),
        'measurement_revision':json.loads((out/'benchmark_timing_revision.json').read_text()) if (out/'benchmark_timing_revision.json').exists() else None,
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
                       'platform':platform.platform(),'M1_or_GPU_tested':False},
        'limitations':['Prescribed-state synthetic sequences do not evolve particles, energy, hardware or magnetic materials.',
                       'The v5 spatial discretization is unchanged and its device-current convergence remains unresolved.',
                       'Domain range acceptance does not certify a new spatial pattern or physical regime.',
                       'No particle-flow forecast, kinetic closure or denoising model is trained.',
                       'Current-step reference potentials and currents are used only for supervised labels/evaluation, never proposal features.',
                       'Previous accepted physical potentials are legitimate known history within held-out sequences.',
                       'Small CPU timings do not establish M1 or GPU performance.']}
    if not report['source_unchanged_during_evaluation']:raise RuntimeError('Source changed during evaluation')
    write_json(out/'study_report.json',report)
    np.savez_compressed(out/'test_predictions.npz',test_case_ids=test,raw_CNN_potential_V=np.asarray(predictions),
        corrected_CNN_potential_V=np.asarray(corrected),gated_corrected_potential_V=np.asarray(gated_corrected))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='sample_results/v6_cnn')
    parser.add_argument('--stage',choices=['all','generate','train','evaluate'],default='all')
    parser.add_argument('--groups',type=int,default=40);parser.add_argument('--states',type=int,default=5)
    parser.add_argument('--mesh',type=int,nargs=3,default=(4,12,8))
    parser.add_argument('--epochs',type=int,default=120);parser.add_argument('--width',type=int,default=16)
    parser.add_argument('--blocks',type=int,default=4);parser.add_argument('--seed',type=int,default=20261218)
    parser.add_argument('--preconditioner',choices=['ilu','jacobi','none'],default='ilu')
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if args.stage in ('all','generate'):
        if (out/'dataset.npz').exists():raise FileExistsError('Choose a fresh output directory or an explicit train/evaluate stage')
        spec=specification(args);write_json(out/'study_specification.json',spec)
        data=generate(spec,out)
    else:
        spec=json.loads((out/'study_specification.json').read_text())
        if spec['operator_contract']!=operator_contract():raise ValueError('Numerical/feature source changed since data generation')
        verified_dataset_sha256(out)
        with np.load(out/'dataset.npz',allow_pickle=False) as saved:data={k:saved[k] for k in saved.files}
    model=None
    if args.stage in ('all','train'):model=fit(spec,out,data)
    if args.stage in ('all','evaluate'):
        if model is None:model=CylindricalResidualCNN.load(out/'model',expected_feature_names=FEATURE_NAMES,
            expected_feature_units=FEATURE_UNITS,expected_geometry_contract=spec['feature_contract'],expected_operator_contract=operator_contract())
        result=evaluate(spec,out,data,model)
        print(json.dumps({k:result[k] for k in ['test_cases','parameter_count','raw_error_summary','domain_accepted_test_cases',
                        'gated_CNN_used_test_cases','solver_aggregates','rotation_check','OOD_probe']},indent=2),flush=True)


if __name__=='__main__':main()
