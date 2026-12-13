"""Independent plasma/material transfer audit for the partitioned device run.

This checks the actual exported state and energy transfers. Agreement with
the measured particle/face work defect does not make that defect disappear,
and it is not a full electromagnetic or complete-hardware energy theorem.
"""
from pathlib import Path
import csv,hashlib,json
import numpy as np


STORED=('electron_energy_J','heavy_kinetic_energy_J','ionization_stored_energy_J')
OUTWARD=('electron_anode_energy_out_J','electron_cathode_energy_out_J',
    'anode_heavy_kinetic_J','exhaust_kinetic_J','anode_ionization_J','exhaust_ionization_J',
    'wall_heat_J','wall_erosion_energy_J','excitation_loss_J')
INWARD=('injected_kinetic_J','terminal_work_J')
DIAGNOSTIC=('particle_field_work_J','ion_face_work_J','electron_electric_work_J',
    'ionization_storage_gain_J','electron_radial_energy_out_J')


def device_energy_terms(history):
    """Return independent cumulative balance arrays relative to the first row.

    Axial electron energies are signed outward, so cathode injection normally
    enters with a negative sign. Wall heat is energy delivered to the solid,
    including absorbed neutral K and ion recombination; it is a transfer at
    this control boundary, not the later solid internal-energy increment.
    """
    required=STORED+OUTWARD+INWARD+DIAGNOSTIC
    missing=[name for name in required if name not in history]
    if missing:raise ValueError(f'Missing explicit energy ledger columns: {missing}')
    values={name:np.asarray(history[name],float) for name in required}
    shape=values[STORED[0]].shape
    if len(shape)!=1 or shape[0]<1 or any(x.shape!=shape or np.any(~np.isfinite(x)) for x in values.values()):
        raise ValueError('Energy history needs equally sized, finite one-dimensional arrays')
    def delta(name):return values[name]-values[name][0]
    stored=sum((delta(k) for k in STORED),np.zeros(shape))
    outward=sum((delta(k) for k in OUTWARD),np.zeros(shape))
    inward=sum((delta(k) for k in INWARD),np.zeros(shape))
    combined=stored+outward-inward
    defect=delta('particle_field_work_J')-delta('ion_face_work_J')
    electron=(delta('electron_energy_J')+delta('ionization_storage_gain_J')+
        delta('excitation_loss_J')+delta('electron_anode_energy_out_J')+
        delta('electron_cathode_energy_out_J')+delta('electron_radial_energy_out_J')-
        delta('electron_electric_work_J'))
    face=delta('electron_electric_work_J')+delta('ion_face_work_J')-delta('terminal_work_J')
    return {'stored_plasma_energy_change_J':stored,'outward_transfers_J':outward,
        'inward_transfers_J':inward,'combined_balance_residual_J':combined,
        'particle_face_work_defect_J':defect,'unexplained_balance_residual_J':combined-defect,
        'electron_budget_residual_J':electron,'compatible_face_work_residual_J':face}


def audit_device_energy_history(history):
    """Summarize the history audit; never subtract the defect from the state."""
    terms=device_energy_terms(history)
    initial=float(sum(np.asarray(history[k],float)[0] for k in STORED))
    terminal=float(np.asarray(history['terminal_work_J'])[-1]-np.asarray(history['terminal_work_J'])[0])
    normalization=max(abs(initial),float(np.max(np.abs(terms['stored_plasma_energy_change_J']))),
        float(np.max(np.abs(terms['outward_transfers_J']))),float(np.max(np.abs(terms['inward_transfers_J']))),1e-300)
    result={'scope':'plasma stored energy plus material/boundary transfers; separate hardware and field ledgers',
        'expected_identity':'combined_balance_residual_J = particle_field_work_J - ion_face_work_J + numerical residuals',
        'initial_plasma_stored_energy_J':initial,'normalization_J':normalization,
        'final':{name:float(values[-1]) for name,values in terms.items()},
        'max_abs':{name:float(np.max(np.abs(values))) for name,values in terms.items()},
        'max_relative_unexplained_balance_residual':float(np.max(np.abs(terms['unexplained_balance_residual_J'])))/normalization,
        'final_coupling_defect_relative_to_terminal_work':None if terminal==0 else float(terms['particle_face_work_defect_J'][-1])/abs(terminal),
        'defect_corrected_away':False,'full_electromagnetic_energy_conservation_claim':False,
        'neutral_wall_model':'absorbing; kinetic energy thermalized; no reflected/desorbed/recycled Xe population',
        'radial_ion_model':'absorbed and recombined, full ionization energy transferred to wall; no recycled neutral',
        'notes':[
            'Do not add electron radial energy or ionization-storage gain again to the combined balance; both cancel as internal transfers.',
            'Wall heat is a transfer to the separate solid thermal ledger; adding solid stored energy as well would double count it.',
            'The output capacitor/supply, coil/core fields, cathode attachment gap and plenum reservoir remain separate ledgers.',
            'First-order partitioned particle/face work mismatch remains a numerical coupling error even when its origin is fully accounted for.']}
    local=('electron_energy_residual_J','surface_energy_residual_J','wall_exchange_residual_J')
    if all(k in history for k in local):
        arrays={k:np.asarray(history[k],float) for k in local}
        if any(a.shape!=terms['combined_balance_residual_J'].shape or np.any(~np.isfinite(a)) for a in arrays.values()):
            raise ValueError('Invalid recorded local-residual columns')
        d={k:a-a[0] for k,a in arrays.items()}
        predicted=d[local[0]]+d[local[1]]-d[local[2]]+terms['compatible_face_work_residual_J']
        remainder=terms['unexplained_balance_residual_J']-predicted
        result['recorded_local_residual_prediction_final_J']=float(predicted[-1])
        result['remaining_heavy_reaction_and_accumulation_residual_final_J']=float(remainder[-1])
        result['remaining_heavy_reaction_and_accumulation_residual_max_abs_J']=float(np.max(np.abs(remainder)))
    return result


def audit_device_output_directory(output,*,write_report=True):
    """Audit a completed history.csv and optionally save energy_audit.json."""
    folder=Path(output);path=folder/'history.csv'
    with path.open(newline='') as stream:
        reader=csv.DictReader(stream);rows=list(reader)
        if not rows:raise ValueError('No history rows')
        history={k:np.asarray([float(row[k]) for row in rows]) for k in reader.fieldnames}
    report=audit_device_energy_history(history)
    report['history_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    report['audit_code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report['rows']=len(rows)
    if 'time_s' in history:report['time_interval_s']=[float(history['time_s'][0]),float(history['time_s'][-1])]
    if write_report:(folder/'energy_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report
