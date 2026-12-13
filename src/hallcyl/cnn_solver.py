"""Optional CNN proposals for the actual cylindrical electron-current equation.

The physical solver owns every accepted field/current and the associated work.
The learned proposal is domain checked, compared with the ordinary starting
guess, and corrected at the original physical tolerance. No neural field is
returned without that solve. This controller does not change the discretization.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import time
import numpy as np


def _timed(record,key,operation):
    start=time.perf_counter()
    try:return operation()
    finally:record[key]=time.perf_counter()-start


def _finite_diagnostic(value):
    value=float(value)
    return value if np.isfinite(value) else None


@dataclass(frozen=True)
class CurrentSolveOptions:
    mode: str = 'direct'
    initial_guess: str = 'previous'
    rtol: float = 1e-10
    atol: float = 1e-14
    maxiter: int = 50
    restart: int = 40
    preconditioner: str = 'jacobi'
    model_directory: str | None = None
    maximum_proposal_residual_ratio: float = 1.0

    def validate(self):
        if self.mode not in ('direct', 'gmres', 'cnn'):
            raise ValueError('Current solver mode must be direct, gmres, or cnn')
        if self.initial_guess not in ('previous', 'axial', 'zero'):
            raise ValueError('Current initial_guess must be previous, axial, or zero')
        if self.preconditioner not in ('none', 'jacobi', 'ilu', 'ilu_reuse'):
            raise ValueError('Unsupported current preconditioner')
        if not np.isfinite(self.rtol) or not 0 < self.rtol < 1:
            raise ValueError('Current rtol must lie in (0,1)')
        if not np.isfinite(self.atol) or self.atol < 0:
            raise ValueError('Current atol must be finite and nonnegative')
        for name in ('maxiter', 'restart'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not np.isfinite(self.maximum_proposal_residual_ratio) or not 0 < self.maximum_proposal_residual_ratio <= 1:
            raise ValueError('CNN quality gate may not relax the ordinary initial residual')
        return self


class CurrentSolveController:
    """Stateful, auditable starting-guess selection for successive closure calls.

``previous`` means the previous accepted *closure call*, including iterations
inside supply coupling; it is not necessarily the previous physical timestep.
Model-loading/inference errors reject the proposal and are recorded. Exceptions
from the final physical solver propagate if its own checked fallback fails.
"""
    def __init__(self, solver, options=None, *, model=None):
        self.solver = solver
        self.options = (options or CurrentSolveOptions()).validate()
        self.previous_potential_V = None
        self.records = []
        self._model = model
        self._model_attempted = model is not None
        self._model_error = None
        self._model_load_seconds = 0.0
        self._model_files = {}
        self._runtime_operator_contract = None

    def _load_model(self):
        if self._model_attempted:
            return
        self._model_attempted = True
        start = time.perf_counter()
        try:
            from .cnn import CylindricalResidualCNN
            from .cnn_features import feature_contract, operator_contract, FEATURE_NAMES, FEATURE_UNITS
            if not self.options.model_directory:
                raise ValueError('CNN mode requires a model directory')
            directory = Path(self.options.model_directory)
            self._runtime_operator_contract = operator_contract(self.solver.reconstruction)
            self._model = CylindricalResidualCNN.load(directory,
                expected_feature_names=FEATURE_NAMES, expected_feature_units=FEATURE_UNITS,
                expected_geometry_contract=feature_contract(self.solver.mesh),
                expected_operator_contract=self._runtime_operator_contract)
            for path in sorted(directory.iterdir()):
                if path.is_file() and path.suffix in ('.json', '.npz'):
                    self._model_files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        except Exception as exc:
            self._model = None
            self._model_error = f'{type(exc).__name__}: {exc}'
        finally:
            self._model_load_seconds = time.perf_counter() - start

    def _baseline(self, system):
        if self.options.initial_guess == 'zero':
            return np.zeros(system.mesh.shape), 'zero'
        if self.options.initial_guess == 'previous' and self.previous_potential_V is not None:
            if self.previous_potential_V.shape == system.mesh.shape:
                return self.previous_potential_V.copy(), 'previous_accepted_closure'
        # Electrode values live on faces, not on the nearest cell centers.
        z = system.mesh.centers[..., 2]
        axial = system.anode_V + (system.cathode_V-system.anode_V)*z/system.mesh.length_m
        return axial, 'axial_linear'

    def solve(self, system):
        options = self.options
        start = time.perf_counter()
        baseline, baseline_kind = self._baseline(system)
        bnorm = float(np.linalg.norm(system.rhs))
        initial_norm = float(np.linalg.norm(system.matrix @ baseline.ravel() - system.rhs))
        threshold = max(options.rtol*bnorm, options.atol)
        record = {
            'closure_call': len(self.records), 'mode': options.mode,
            'baseline_kind': baseline_kind, 'rhs_l2_A': bnorm,
            'baseline_residual_l2_A': initial_norm,
            'cnn_attempted': False, 'cnn_proposal_used': False,
            'cnn_status': 'disabled', 'cnn_rejection_reason': None,
            'cnn_domain_check': None, 'cnn_residual_l2_A': None,
            'cnn_to_baseline_residual_ratio': None,
            'cnn_proposal_delta_rms_V': None,
            'feature_seconds': 0.0, 'inference_seconds': 0.0,
            'domain_seconds': 0.0, 'proposal_check_seconds': 0.0,
        }
        selected = baseline
        if options.mode == 'cnn':
            baseline_accepted=(initial_norm <= threshold and self.solver.assess_candidate(
                system,baseline,rtol=options.rtol,atol=options.atol)['accepted'])
            if baseline_accepted:
                record['cnn_status'] = 'ordinary_guess_already_converged'
            else:
                self._load_model()
                if self._model is None:
                    record['cnn_status'] = 'model_unavailable'
                    record['cnn_rejection_reason'] = self._model_error
                else:
                    record['cnn_attempted'] = True
                    try:
                        from .cnn_features import (build_cnn_features,validate_cnn_context,
                                                   operator_contract,FEATURE_NAMES,FEATURE_UNITS)
                        model = self._model
                        feature_spec = model.geometry_contract
                        domain = model.metadata.get('training_domain')
                        if domain is None:
                            raise ValueError('CNN model lacks its training-domain contract')
                        domain_check = _timed(record,'domain_seconds',lambda:validate_cnn_context(
                            system,feature_spec=feature_spec,domain=domain))
                        record['cnn_domain_check'] = domain_check
                        if not domain_check['accepted']:
                            record['cnn_status'] = 'outside_training_domain'
                            record['cnn_rejection_reason'] = '; '.join(domain_check['reasons'])
                        else:
                            inputs = _timed(record,'feature_seconds',lambda:build_cnn_features(
                                system,baseline,expected_contract=feature_spec))
                            if self._runtime_operator_contract is None:
                                self._runtime_operator_contract = operator_contract(system.reconstruction)
                            delta = np.asarray(_timed(record,'inference_seconds',lambda:model.predict(inputs[None],
                                feature_names=FEATURE_NAMES,feature_units=FEATURE_UNITS,
                                geometry_contract=feature_spec,
                                operator_contract=self._runtime_operator_contract)),dtype=float)
                            if delta.shape != (1,) + system.mesh.shape or not np.all(np.isfinite(delta)):
                                raise ValueError('CNN correction has an invalid shape or nonfinite values')
                            proposal_start = time.perf_counter()
                            with np.errstate(over='ignore',invalid='ignore'):
                                candidate = baseline + delta[0]
                                candidate_norm = float(np.linalg.norm(system.matrix @ candidate.ravel() - system.rhs))
                                ratio = candidate_norm/max(initial_norm, np.finfo(float).tiny)
                                scale=float(np.max(np.abs(delta[0])))
                                rms=(scale*np.sqrt(np.sum(system.mesh.volumes_m3*(delta[0]/scale)**2)/
                                    np.sum(system.mesh.volumes_m3))) if scale>0 else 0.
                            record['cnn_residual_l2_A'] = _finite_diagnostic(candidate_norm)
                            record['cnn_to_baseline_residual_ratio'] = _finite_diagnostic(ratio)
                            record['cnn_proposal_delta_rms_V'] = _finite_diagnostic(rms)
                            if np.isfinite(candidate_norm) and candidate_norm <= options.maximum_proposal_residual_ratio*initial_norm:
                                selected = candidate
                                record['cnn_proposal_used'] = True
                                record['cnn_status'] = 'proposal_selected_for_physical_correction'
                            else:
                                record['cnn_status'] = 'proposal_residual_not_better'
                                record['cnn_rejection_reason'] = ('Nonfinite proposal residual or ratio' if not np.isfinite(candidate_norm)
                                    else 'True initial equation residual exceeds the declared baseline ratio')
                            record['proposal_check_seconds'] = time.perf_counter() - proposal_start
                    except Exception as exc:
                        record['cnn_status'] = 'proposal_error'
                        record['cnn_rejection_reason'] = f'{type(exc).__name__}: {exc}'
                        selected = baseline
        record['selected_initial_residual_l2_A'] = float(np.linalg.norm(system.matrix @ selected.ravel() - system.rhs))
        physical_start = time.perf_counter()
        result = self.solver.solve_assembled(system,
            initial_guess=None if options.mode == 'direct' else selected,
            linear_solver='direct' if options.mode == 'direct' else 'gmres',
            rtol=options.rtol, atol=options.atol, maxiter=options.maxiter,
            restart=options.restart, preconditioner=options.preconditioner,
            fallback_direct=True)
        record['physical_correction_seconds'] = time.perf_counter() - physical_start
        record['controller_total_seconds'] = time.perf_counter() - start
        record['physical_current_relative_residual'] = float(result.relative_current_residual)
        record['linear_solver'] = result.metadata.get('linear_solver', {})
        # Only an accepted physical result becomes the next call's baseline.
        self.previous_potential_V = result.potential_V.copy()
        self.records.append(record)
        result.metadata['cnn_assistance'] = record
        return result

    def summary(self):
        statuses = {}
        for row in self.records:
            key = row['cnn_status']; statuses[key] = statuses.get(key, 0) + 1
        return {
            'mode': self.options.mode, 'initial_guess': self.options.initial_guess,
            'closure_calls': len(self.records),
            'cnn_proposals_attempted': sum(int(r['cnn_attempted']) for r in self.records),
            'cnn_proposals_selected': sum(int(r['cnn_proposal_used']) for r in self.records),
            'statuses': statuses, 'model_load_seconds': self._model_load_seconds,
            'model_error': self._model_error, 'model_file_sha256': self._model_files,
            'feature_seconds': sum(r['feature_seconds'] for r in self.records),
            'inference_seconds': sum(r['inference_seconds'] for r in self.records),
            'controller_total_seconds': sum(r['controller_total_seconds'] for r in self.records),
            'baseline_semantics': 'previous accepted closure call, including supply iterations',
            'physical_acceptance': 'Original assembled current equation and face-current continuity, followed by physical field/work recovery',
            'scope': 'Solver assistance only. Domain-box acceptance does not establish training-family membership, physical accuracy, denoising, or flow prediction.',
            'spatial_discretization_changed': False,
        }
