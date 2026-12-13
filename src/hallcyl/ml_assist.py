"""Optional small-data ML assistance with explicit physics acceptance gates.

No model in this module is a validated Hall-thruster replacement. Predictions
are proposals; residual correction and current projection are deterministic
numerical safeguards, not proofs of constitutive accuracy or convergence.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


class OutOfDistributionError(ValueError):
    """The requested feature vector is outside the fitted trust region."""


def _matrix(values, name):
    array=np.asarray(values,dtype=float)
    if array.ndim==1:array=array[None,:]
    if array.ndim!=2 or not np.all(np.isfinite(array)):
        raise ValueError(f'{name} must be a finite sample-by-component matrix')
    return array


class RidgeSurrogate:
    """Standardized degree-two ridge model with empirical error calibration.

    Split operating-point or trajectory GROUPS before calling fit. The class
    checks group disjointness when IDs are supplied. Input scaling, output
    scaling, coefficients and the OOD region use training data only. Calibration
    errors are empirical and carry no probability-coverage guarantee.
    """
    def __init__(self, *, ridge=1e-6, quadratic=True, ood_padding=0.0):
        if ridge<=0 or not np.isfinite(ridge) or ood_padding<0 or not np.isfinite(ood_padding):
            raise ValueError('Require positive ridge and nonnegative OOD padding')
        self.ridge=float(ridge);self.quadratic=bool(quadratic);self.ood_padding=float(ood_padding)
        self.fitted=False

    def _design(self, standardized):
        columns=[np.ones(len(standardized))]+[standardized[:,i] for i in range(standardized.shape[1])]
        if self.quadratic:
            columns += [standardized[:,i]*standardized[:,j]
                        for i in range(standardized.shape[1]) for j in range(i,standardized.shape[1])]
        return np.column_stack(columns)

    def fit(self, X, Y, *, calibration_X=None, calibration_Y=None,
            training_groups=None, calibration_groups=None, feature_names=None,
            quantile=.95, data_provenance='unspecified; do not claim measured data'):
        X=_matrix(X,'X');Y=_matrix(Y,'Y')
        if len(X)!=len(Y) or len(X)<2 or not 0<quantile<1:
            raise ValueError('Matching training samples and quantile in (0,1) required')
        if (calibration_X is None)!=(calibration_Y is None):
            raise ValueError('Calibration X and Y must be supplied together')
        if (training_groups is None)!=(calibration_groups is None):
            raise ValueError('Supply both training and calibration groups, or neither')
        if training_groups is not None:
            if len(training_groups)!=len(X) or calibration_X is None or len(calibration_groups)!=len(calibration_X):
                raise ValueError('Group counts must match their samples')
            if set(training_groups)&set(calibration_groups):
                raise ValueError('Operating-point groups overlap between training and calibration')
        self.x_mean=X.mean(axis=0);self.x_scale=X.std(axis=0)
        self.x_scale=np.where(self.x_scale>0,self.x_scale,1.)
        self.x_min=X.min(axis=0);self.x_max=X.max(axis=0)
        self.y_mean=Y.mean(axis=0);self.y_scale=Y.std(axis=0)
        self.y_scale=np.where(self.y_scale>1e-14*np.maximum(1.,np.abs(self.y_mean)),self.y_scale,1.)
        z=(X-self.x_mean)/self.x_scale;design=self._design(z)
        penalty=np.eye(design.shape[1])*self.ridge;penalty[0,0]=0.
        self.coefficients=np.linalg.solve(design.T@design+penalty,design.T@((Y-self.y_mean)/self.y_scale))
        self.covariance_inverse=np.linalg.inv(z.T@z/len(z)+np.eye(z.shape[1])*1e-8)
        self.max_mahalanobis_squared=float(np.max(np.einsum('ni,ij,nj->n',z,self.covariance_inverse,z)))
        self.feature_names=list(feature_names) if feature_names is not None else [f'feature_{i}' for i in range(X.shape[1])]
        if len(self.feature_names)!=X.shape[1]:raise ValueError('Feature name count mismatch')
        self.empirical_abs_error_quantile=None;self.empirical_standardized_rms_errors=None
        self.fitted=True
        if calibration_X is not None:
            cx=_matrix(calibration_X,'calibration_X');cy=_matrix(calibration_Y,'calibration_Y')
            if cx.shape[1]!=X.shape[1] or cy.shape!=(len(cx),Y.shape[1]):
                raise ValueError('Calibration shape mismatch')
            errors=self.predict(cx,reject_ood=False)['mean']-cy
            self.empirical_abs_error_quantile=np.quantile(np.abs(errors),quantile,axis=0)
            self.empirical_standardized_rms_errors=np.sqrt(np.mean((errors/self.y_scale)**2,axis=1))
        self.metadata={'model':'standardized quadratic ridge' if self.quadratic else 'standardized linear ridge',
                       'training_samples':len(X),'calibration_samples':0 if calibration_X is None else len(calibration_X),
                       'group_split_checked':training_groups is not None,'empirical_quantile':float(quantile),
                       'uncertainty':'held-out calibration residual quantile; no coverage guarantee',
                       'data_provenance':data_provenance,'physics_acceptance_required':True}
        return self

    def predict(self, X, *, reject_ood=True):
        if not self.fitted:raise RuntimeError('Fit or load the model first')
        X=_matrix(X,'X')
        if X.shape[1]!=len(self.x_mean):raise ValueError('Feature count mismatch')
        width=self.x_max-self.x_min
        lower=self.x_min-self.ood_padding*width;upper=self.x_max+self.ood_padding*width
        outside_box=np.any((X<lower)|(X>upper),axis=1)
        z=(X-self.x_mean)/self.x_scale
        distance=np.einsum('ni,ij,nj->n',z,self.covariance_inverse,z)
        outside_distance=distance>self.max_mahalanobis_squared*(1+self.ood_padding)**2+1e-10
        ood=outside_box|outside_distance
        if reject_ood and np.any(ood):
            raise OutOfDistributionError('Features outside trained box or covariance radius; use the physics solver')
        mean=self._design(z)@self.coefficients*self.y_scale+self.y_mean
        return {'mean':mean,'out_of_distribution':ood,'outside_box':outside_box,
                'outside_covariance_radius':outside_distance,
                'empirical_abs_error_quantile':None if self.empirical_abs_error_quantile is None else self.empirical_abs_error_quantile.copy(),
                'uncertainty_is_guaranteed':False}

    def save(self, path):
        if not self.fitted:raise RuntimeError('Cannot save an unfitted model')
        fields=('x_mean','x_scale','x_min','x_max','y_mean','y_scale','coefficients',
                'covariance_inverse','empirical_abs_error_quantile','empirical_standardized_rms_errors')
        obj={name:None if getattr(self,name) is None else getattr(self,name).tolist() for name in fields}
        obj.update(schema_version=1,ridge=self.ridge,quadratic=self.quadratic,ood_padding=self.ood_padding,
                   max_mahalanobis_squared=self.max_mahalanobis_squared,feature_names=self.feature_names,metadata=self.metadata)
        Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

    @classmethod
    def load(cls,path):
        obj=json.loads(Path(path).read_text())
        if obj.get('schema_version')!=1:raise ValueError('Unsupported surrogate schema')
        out=cls(ridge=obj['ridge'],quadratic=obj['quadratic'],ood_padding=obj['ood_padding'])
        for name in ('x_mean','x_scale','x_min','x_max','y_mean','y_scale','coefficients',
                     'covariance_inverse','empirical_abs_error_quantile','empirical_standardized_rms_errors'):
            value=obj[name];setattr(out,name,None if value is None else np.asarray(value,dtype=float))
        out.max_mahalanobis_squared=float(obj['max_mahalanobis_squared'])
        out.feature_names=obj['feature_names'];out.metadata=obj['metadata'];out.fitted=True
        if np.any(out.x_scale<=0) or np.any(out.y_scale<=0) or not np.all(np.isfinite(out.coefficients)):
            raise ValueError('Invalid stored model')
        return out


def correct_linear_system(matrix, rhs, proposed_solution=None, *, solve=None,
                          relative_tolerance=1e-10, absolute_tolerance=0., physics_acceptance=None):
    """Correct a prediction using the real A,b; fall back to a full solve.

    A supplied solve callable must solve A*x=argument. Residuals and optional
    additional physical constraints are checked after either path. The default
    direct correction is correctness scaffolding, not a demonstrated speedup.
    """
    A=sparse.csr_matrix(matrix);b=np.asarray(rhs,dtype=float)
    if A.shape!=(len(b),len(b)) or b.ndim!=1 or np.any(~np.isfinite(b)) or np.any(~np.isfinite(A.data)):
        raise ValueError('Finite square system and matching vector required')
    if not np.isfinite(relative_tolerance) or not np.isfinite(absolute_tolerance) or relative_tolerance<=0 or absolute_tolerance<0:
        raise ValueError('Invalid residual tolerance')
    apply=spsolve if solve is None else None
    solver=(lambda vector:apply(A,vector)) if solve is None else solve
    started=time.perf_counter();solve_calls=0
    def apply_solver(vector):
        nonlocal solve_calls
        solve_calls+=1
        return np.asarray(solver(vector))
    tolerance=absolute_tolerance+relative_tolerance*np.linalg.norm(b)
    def acceptable(candidate):
        if candidate.shape!=b.shape or np.any(~np.isfinite(candidate)):return False
        if np.linalg.norm(A@candidate-b)>tolerance:return False
        if physics_acceptance is None:return True
        decision=physics_acceptance(candidate)
        if not isinstance(decision,(bool,np.bool_)):
            raise ValueError('Physical acceptance callback must return a boolean')
        return bool(decision)
    guessed=proposed_solution is not None
    guess=None if not guessed else np.asarray(proposed_solution,dtype=float)
    valid_guess=guessed and guess.shape==b.shape and np.all(np.isfinite(guess))
    initial_residual=float(np.linalg.norm(A@guess-b)) if valid_guess else None
    fallback=not valid_guess
    candidate=None
    if valid_guess:
        candidate=guess.copy() if acceptable(guess) else guess+apply_solver(b-A@guess)
        fallback=not acceptable(candidate)
    if fallback:
        candidate=apply_solver(b)
    if not acceptable(candidate):
        raise RuntimeError('Physics solve failed its true residual or physical acceptance gate')
    residual=float(np.linalg.norm(A@candidate-b))
    return candidate,{'used_model_guess':bool(valid_guess),'full_solve_fallback':bool(fallback),
                      'initial_residual_l2':initial_residual,'final_residual_l2':residual,
                      'relative_residual_l2':residual/max(float(np.linalg.norm(b)),np.finfo(float).tiny),
                      'correction_l2':float(np.linalg.norm(candidate-guess)) if valid_guess else None,
                      'correction_relative_l2':float(np.linalg.norm(candidate-guess)/max(np.linalg.norm(candidate),np.finfo(float).tiny)) if valid_guess else None,
                      'linear_solve_calls':solve_calls,'correction_and_acceptance_seconds':time.perf_counter()-started,
                      'physics_acceptance_checked':physics_acceptance is not None}


@dataclass
class FluxProjectionResult:
    face_current_A: dict
    pre_projection_max_residual_A: float
    post_projection_max_residual_A: float
    correction_relative_l2: float
    boundary_preserved_exactly: bool
    metadata: dict


def project_conservative_current(faces, predicted_face_current_A, trusted_boundary_current_A, *,
                                 target_cell_net_outflow_A=None, relative_tolerance=1e-10,
                                 absolute_tolerance_A=1e-12, maximum_relative_correction=None):
    """Weighted least-change interior-current projection with fixed boundaries.

    The constraint is incidence @ I = target. For evolving charge, target is
    -DeltaQ/dt; for total quasineutral current it is zero. Boundary values MUST
    come from trusted physical boundary/circuit conditions. No constitutive or
    energy law is established by this projection; physical re-solve remains
    required before a surrogate proposal can be accepted as the field solution.
    """
    prediction=np.asarray(faces.flatten(predicted_face_current_A),dtype=float)
    boundary=np.asarray(faces.flatten(trusted_boundary_current_A),dtype=float)
    target=np.zeros(faces.ncells) if target_cell_net_outflow_A is None else np.asarray(target_cell_net_outflow_A,dtype=float).reshape(-1)
    if prediction.shape!=(faces.nfaces,) or boundary.shape!=(faces.nfaces,) or target.shape!=(faces.ncells,) or any(np.any(~np.isfinite(v)) for v in (prediction,boundary,target)):
        raise ValueError('Finite face currents and cell source arrays required')
    if not np.isfinite(relative_tolerance) or not np.isfinite(absolute_tolerance_A) or relative_tolerance<=0 or absolute_tolerance_A<0:
        raise ValueError('Invalid projection tolerance')
    if maximum_relative_correction is not None and (not np.isfinite(maximum_relative_correction) or maximum_relative_correction<0):
        raise ValueError('Invalid correction trust limit')
    current=prediction.copy();exterior=~faces.interior;current[exterior]=boundary[exterior]
    incidence=faces.incidence
    defect=np.asarray(incidence@current-target)
    compatibility_scale=max(float(np.sum(np.abs(boundary[exterior]))),float(np.sum(np.abs(target))),np.finfo(float).tiny)
    if abs(float(defect.sum()))>absolute_tolerance_A+relative_tolerance*compatibility_scale:
        raise ValueError('Boundary current is incompatible with total charge/source change; projection cannot repair it')
    interior=np.flatnonzero(faces.interior);G=incidence[:,interior]
    conductance=faces.area[interior]/faces.distance[interior]
    laplacian=(G@sparse.diags(conductance)@G.T).tocsr()
    multiplier=np.zeros(faces.ncells)
    multiplier[1:]=spsolve(laplacian[1:,1:],defect[1:])
    correction=-conductance*(G.T@multiplier)
    current[interior]+=correction
    corrected=np.asarray(incidence@current-target)
    scale=max(float(np.max(np.abs(current))),float(np.max(np.abs(target))),np.finfo(float).tiny)
    if np.any(~np.isfinite(current)) or np.max(np.abs(corrected))>absolute_tolerance_A+relative_tolerance*scale:
        raise RuntimeError('Current projection failed its local conservation residual')
    relative=float(np.linalg.norm(current-prediction)/max(np.linalg.norm(current),np.finfo(float).tiny))
    if maximum_relative_correction is not None and relative>maximum_relative_correction:
        raise ValueError('Current correction exceeds model trust limit; use the full physics solver')
    return FluxProjectionResult(faces.split(current),float(np.max(np.abs(defect))),float(np.max(np.abs(corrected))),
        relative,bool(np.array_equal(current[exterior],boundary[exterior])),
        {'constraint':'incidence @ current = supplied cell net outflow',
         'projection':'least change weighted by inverse face area/distance; first cell fixes the multiplier gauge',
         'constitutive_law_verified':False,'energy_law_verified':False,'physics_resolve_required':True})
