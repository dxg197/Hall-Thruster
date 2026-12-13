"""Declared cylindrical CNN inputs and bounded deployment context.

All learned inputs are dimensionless with fixed physical reference scales.
There is no absolute-angle input.  The native current equation is the only
source of the residual feature; no reference potential/current enters it.
The context gate detects schema/range violations, not physical accuracy.
"""
from pathlib import Path
import hashlib
import numpy as np


FEATURE_SCHEMA_VERSION = 'hall_cylindrical_current_features_v6_1'
FEATURE_NAMES = (
    'electron_density', 'electron_temperature', 'collision_frequency',
    'magnetic_r', 'magnetic_theta', 'magnetic_z',
    'ion_current_r', 'ion_current_theta', 'ion_current_z',
    'baseline_potential_relative_cathode', 'jacobi_residual_voltage',
    'radial_channel_fraction', 'axial_channel_fraction', 'radius',
    'radial_cell_width', 'angular_arc_cell_width', 'axial_cell_width',
    'inner_wall_adjacent', 'outer_wall_adjacent', 'anode_adjacent',
    'cathode_adjacent', 'discharge_voltage',
)
FEATURE_UNITS = ('1',) * len(FEATURE_NAMES)
PHYSICAL_UNITS = (
    'm^-3','eV','s^-1','T','T','T','A m^-2','A m^-2','A m^-2',
    'V','V','1','1','m','m','m','m','1','1','1','1','V')
FEATURE_SCALES = (
    1e17,10.,1e8,.01,.01,.01,100.,100.,100.,100.,100.,1.,1.,
    .04,.005,.01,.005,1.,1.,1.,1.,100.)


def feature_contract(mesh):
    """Exact schema and geometry binding; no grid-transfer claim is made."""
    return {
        'schema_version':FEATURE_SCHEMA_VERSION,
        'coordinates':'native cylindrical r theta z',
        'axis_order':['r','theta','z','feature'],
        'shape':[int(v) for v in mesh.shape],
        'r_inner_m':float(mesh.r_inner_m),'r_outer_m':float(mesh.r_outer_m),
        'length_m':float(mesh.length_m),'theta_period_rad':float(2*np.pi),
        'feature_names':list(FEATURE_NAMES),'feature_units':list(FEATURE_UNITS),
        'physical_units_before_scaling':list(PHYSICAL_UNITS),
        'physical_reference_scales':list(FEATURE_SCALES),
        'potential_target_units':'V',
        'target':'correction to supplied baseline potential; not a directly accepted field',
        'boundary_policy':'theta periodic; physical radial/axial faces are supplied by the current operator',
        'absolute_angle_feature':False,
    }


def operator_contract(reconstruction='legacy'):
    """Bind learned weights to exact numerical/feature source, independent of path."""
    from .open_transport import ELECTRON_CURRENT_OPERATOR_VERSION,BOUNDARY_CURRENT_OPERATOR_VERSION
    if reconstruction not in ('legacy','boundary_constrained'):
        raise ValueError('Unsupported current reconstruction for CNN contract')
    directory=Path(__file__).resolve().parent
    return {
        'operator_version':(ELECTRON_CURRENT_OPERATOR_VERSION if reconstruction=='legacy'
                            else BOUNDARY_CURRENT_OPERATOR_VERSION),
        'current_reconstruction':reconstruction,
        'source_sha256':{name:hashlib.sha256((directory/name).read_bytes()).hexdigest()
                         for name in ('open_transport.py','mesh.py','constants.py','cnn_features.py')},
        'equation':'actual assembled divergence(Ji+Je)=0 with full Hall conductivity',
    }


def axial_linear_potential(system):
    mesh=system.mesh
    z=mesh.centers_rtheta_z[...,2]
    return (system.cathode_V+(system.anode_V-system.cathode_V)*(1-z/mesh.length_m)).astype(float)


def build_cnn_features(system, baseline_potential_V, *, expected_contract=None):
    """Create finite float32 (nr,ntheta,nz,C) inputs from an assembled problem.

    ``(rhs-A@baseline)/diag(A)`` is a cheap local voltage estimate, not a
    reference solution.  Electrode face values are kept separate from nearest
    cell centers.  Geometry channels help conditioning but do not guarantee
    metric correctness, conservation or resolution independence.
    """
    m=system.mesh
    if expected_contract is not None and feature_contract(m)!=expected_contract:
        raise ValueError('CNN feature/geometry contract mismatch')
    base=np.asarray(baseline_potential_V,dtype=float)
    if base.shape!=m.shape or not np.all(np.isfinite(base)):
        raise ValueError('CNN baseline must be finite and match the native cell grid')
    diagonal=np.asarray(system.matrix.diagonal())
    if not np.all(np.isfinite(diagonal)) or np.any(np.abs(diagonal)<1e-300):
        raise ValueError('CNN residual feature requires a finite nonzero operator diagonal')
    local_delta=((system.rhs-system.matrix@base.ravel())/diagonal).reshape(m.shape)
    r,_,z=np.moveaxis(m.centers_rtheta_z,-1,0)
    width=m.r_outer_m-m.r_inner_m
    masks=[]
    for axis,index in ((0,0),(0,-1),(2,0),(2,-1)):
        a=np.zeros(m.shape);sl=[slice(None)]*3;sl[axis]=index;a[tuple(sl)]=1.
        masks.append(a)
    values=[np.asarray(system.ne_m3),np.asarray(system.temperature_eV),
            np.asarray(system.collision_frequency_s_1)]
    values.extend(np.asarray(system.B_T)[...,i] for i in range(3))
    values.extend(np.asarray(system.ion_current_rtheta_z_A_m2)[...,i] for i in range(3))
    values.extend([base-system.cathode_V,local_delta,(r-m.r_inner_m)/width,z/m.length_m,
                   r,np.full(m.shape,m.dr_m),r*m.dtheta_rad,np.full(m.shape,m.dz_m)])
    values.extend(masks)
    values.append(np.full(m.shape,system.anode_V-system.cathode_V))
    if any(v.shape!=m.shape or not np.all(np.isfinite(v)) for v in values):
        raise ValueError('CNN physical feature state is nonfinite or has an incorrect shape')
    result=np.stack(values,axis=-1)/np.asarray(FEATURE_SCALES)
    result=result.astype(np.float32)
    if not np.all(np.isfinite(result)):
        raise ValueError('CNN fixed-scale features overflow float32')
    return result


def physical_state_summary(system):
    """Scalar diagnostics for a simple training-envelope gate, not a certificate."""
    w=system.mesh.volumes_m3/system.mesh.volume_m3
    values={'discharge_voltage_V':float(system.anode_V-system.cathode_V)}
    def add(name,array):
        a=np.asarray(array,dtype=float)
        if a.shape!=system.mesh.shape or not np.all(np.isfinite(a)):
            raise ValueError('Invalid physical state for CNN domain summary')
        values[name+'_min']=float(a.min());values[name+'_max']=float(a.max())
        values[name+'_mean']=float(np.sum(a*w))
    add('electron_density_m3',system.ne_m3)
    add('electron_temperature_eV',system.temperature_eV)
    add('collision_frequency_s_1',system.collision_frequency_s_1)
    add('magnetic_magnitude_T',np.linalg.norm(system.B_T,axis=-1))
    for a,name in enumerate(('r','theta','z')):
        add('magnetic_'+name+'_T',system.B_T[...,a])
    values['ion_cell_current_max_A_m2']=float(np.max(np.linalg.norm(system.ion_current_rtheta_z_A_m2,axis=-1)))
    values['ion_face_current_rms_A']=float(np.sqrt(np.mean(system.ion_face_current_A**2)))
    values['radial_total_current_max_A']=float(np.max(np.abs(system.radial_total_current_A[system.faces.radial_boundary])))
    values['imposed_inductive_field_max_V_m']=float(np.max(np.linalg.norm(system.inductive_face_V_m,axis=-1)))
    return values


def make_training_domain(systems, padding_fraction=.10):
    """Fit ranges from training systems only. Padding is declared, not calibrated."""
    if not np.isfinite(padding_fraction) or padding_fraction<0:
        raise ValueError('Domain padding must be finite and nonnegative')
    summaries=[physical_state_summary(s) for s in systems]
    if not summaries:raise ValueError('Training systems are required for a domain gate')
    limits={}
    for key in summaries[0]:
        x=np.array([s[key] for s in summaries]);lo=float(x.min());hi=float(x.max())
        pad=padding_fraction*(hi-lo)
        # This tolerance only accommodates roundoff for truly constant fields.
        tol=1e-12*max(abs(lo),abs(hi),1.)
        limits[key]={'training_min':lo,'training_max':hi,
                     'lower':lo-pad-tol,'upper':hi+pad+tol}
    return {'kind':'training-only physical-summary box','padding_fraction':float(padding_fraction),
            'training_system_count':len(summaries),'limits':limits,
            'accuracy_guaranteed':False,
            'limitations':['Does not identify new spatial patterns, source families, kinetic regimes or model discrepancy.',
                           'Passing this gate only permits a numerical warm-start proposal followed by physical correction.']}


def validate_cnn_context(system, *, feature_spec, domain):
    """Return a clear rejection reason for geometry or scalar-envelope mismatch."""
    reasons=[]
    if feature_contract(system.mesh)!=feature_spec:reasons.append('feature_or_geometry_contract_mismatch')
    summary=physical_state_summary(system)
    if not isinstance(domain,dict) or domain.get('kind')!='training-only physical-summary box':
        reasons.append('missing_or_invalid_training_domain')
        return {'accepted':False,'reasons':reasons,'summary':summary,'accuracy_guaranteed':False}
    limits=domain.get('limits',{})
    if set(limits)!=set(summary):
        reasons.append('domain_summary_schema_mismatch')
    else:
        for key,value in summary.items():
            item=limits[key]
            low=item.get('lower');high=item.get('upper')
            if not isinstance(low,(float,int)) or not isinstance(high,(float,int)) or not np.isfinite(low) or not np.isfinite(high) or low>high:
                reasons.append('invalid_domain_bound:'+key)
            elif not low<=value<=high:
                reasons.append('outside_training_range:'+key)
    return {'accepted':not reasons,'reasons':reasons,'summary':summary,'accuracy_guaranteed':False}
