"""Admissible learned closure for the compatible-corner residual stabilization (opt-in, v8).

The compatible scheme adds a mimetic stabilization current on the unresolved
face-force residual u = R w, with R = (I - M) on active faces (zero for fields
the corner gradient resolves):

    I_s = diag(1/d) R^T  W  u,     default W = diag(A d kappa)

This closure replaces W by  diag(v) + H  with

    v_f = A_f d_f kappa_f exp(s_f),  s_f = S_MAX tanh(theta . phi_f / S_MAX)   (v > 0, bounded)
    H   = sum_k omega_k (diag(G) X_k diag(G) - transpose),  G_f = sqrt(A_f d_f exp(s_f))

X_k couples faces of axes (a, b) that share corners through 1/4 sum of the corner
Hall entries skew(sigma_A)_c[a, b] (k is the third axis).  H is exactly skew, so

    work = u^T diag(v) u + u^T H u = u^T diag(v) u >= 0,

the audited compatible work identity still closes, and the term still vanishes
where u = 0 (consistency and asymptotic order unchanged).  Physical sigma, nu,
B, n, T are never modified.
"""
import json
from pathlib import Path

import numpy as np
from scipy import sparse

FEATURE_NAMES = ('bias', 'log1p_beta', 'b_normal_sq', 'log1p_beta*b_normal_sq', 'wall',
                 'wall*log1p_beta', 'terminal', 'terminal*log1p_beta', 'axis_theta', 'axis_z')
S_MAX = 5.
AXIS_PAIRS = ((1, 2, 0), (0, 2, 1), (0, 1, 2))   # (a, b, k): k is the third axis


class StabilizationClosure:
    def __init__(self, theta=None, omega=None, *, name='custom'):
        self.theta = np.zeros(len(FEATURE_NAMES)) if theta is None else np.asarray(theta, dtype=float).copy()
        self.omega = np.zeros(3) if omega is None else np.asarray(omega, dtype=float).copy()
        if self.theta.shape != (len(FEATURE_NAMES),) or self.omega.shape != (3,):
            raise ValueError('closure needs %d feature weights and 3 Hall weights' % len(FEATURE_NAMES))
        if not (np.all(np.isfinite(self.theta)) and np.all(np.isfinite(self.omega))):
            raise ValueError('closure weights must be finite')
        self.name = str(name)

    # -------------------------------------------------------------- serialization
    def to_dict(self):
        return {'format': 'hallcyl.stabilization_closure.v1', 'name': self.name,
                'features': list(FEATURE_NAMES), 'theta': self.theta.tolist(), 'omega_r_theta_z': self.omega.tolist(),
                's_max': S_MAX}

    @classmethod
    def from_any(cls, value):
        if value is None or isinstance(value, cls):
            return value
        if isinstance(value, (str, Path)):
            value = json.loads(Path(value).read_text())
        if isinstance(value, dict):
            if value.get('format') not in (None, 'hallcyl.stabilization_closure.v1'):
                raise ValueError('unknown closure format')
            if 'features' in value and (not isinstance(value['features'], list) or tuple(value['features']) != FEATURE_NAMES):
                raise ValueError('closure feature list does not match this code version')
            unknown = sorted(set(value) - {'format', 'name', 'features', 'theta', 'omega_r_theta_z', 's_max'})
            if unknown:
                raise ValueError('unknown closure keys: '+', '.join(unknown))
            if value.get('theta') is None:
                raise ValueError('closure requires theta (feature weights)')
            if 's_max' in value and value['s_max'] != S_MAX:
                raise ValueError(f'closure s_max {value["s_max"]} does not match this code version ({S_MAX})')
            def weights(key):
                raw = value.get(key)
                if raw is None:
                    return None
                if not isinstance(raw, list) or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in raw):
                    raise ValueError(f'closure {key} must be a list of numbers')
                try:
                    values = [float(x) for x in raw]
                except OverflowError:
                    raise ValueError(f'closure {key} has a value too large for float64') from None
                # Weights enter exp(theta.phi); |theta| beyond 1e3 can only overflow or saturate.
                if not all(np.isfinite(values)) or any(abs(x) > 1e3 for x in values):
                    raise ValueError(f'closure {key} must be finite with magnitude <= 1e3')
                return values
            return cls(weights('theta'), weights('omega_r_theta_z'), name=value.get('name', 'custom'))
        raise TypeError('stabilization_closure must be a StabilizationClosure, dict or JSON path')

    # -------------------------------------------------------------- inputs
    @staticmethod
    def inputs(recon, sigma_A, beta, active):
        """State-dependent features and Hall coupling blocks (independent of the weights)."""
        f = recon.faces; fc = recon.face_corners
        sym = .5*(sigma_A+sigma_A.transpose(0, 2, 1))
        skew = .5*(sigma_A-sigma_A.transpose(0, 2, 1))
        trace = np.trace(sym, axis1=1, axis2=2)
        diag = np.stack([sym[:, a, a] for a in range(3)], axis=1)
        bsq = np.where(trace[:, None] > 0, np.clip(diag, 0., None)/np.where(trace > 0, trace, 1.)[:, None], 0.)
        lb = np.log1p(np.maximum(beta, 0.))[fc].mean(axis=1)
        bn = bsq[fc, f.axis[:, None]].mean(axis=1)
        wall = recon.radial_wall[fc].any(axis=1).astype(float)
        term = recon.terminal[fc].any(axis=1).astype(float)
        phi = np.stack([np.ones(f.nfaces), lb, bn, lb*bn, wall, wall*lb, term, term*lb,
                        (f.axis == 1).astype(float), (f.axis == 2).astype(float)], axis=1)
        phi[~active] = 0.
        blocks = []
        for a, b, k in AXIS_PAIRS:
            def incidence(axis):
                sel = np.flatnonzero((f.axis == axis) & active)
                return sparse.coo_matrix((np.ones(4*len(sel)), (np.repeat(sel, 4), fc[sel].ravel())),
                                         shape=(f.nfaces, recon.ncorners)).tocsr()
            X = (incidence(a) @ sparse.diags(.25*skew[:, a, b]) @ incidence(b).T).tocsr()
            blocks.append((k, X))
        return {'phi': phi, 'blocks': blocks, 'geometry': f.area*f.distance, 'active': active}

    # -------------------------------------------------------------- operator
    def log_scale(self, inputs):
        return S_MAX*np.tanh(inputs['phi']@self.theta/S_MAX)

    def face_matrix(self, inputs, base_weight):
        """Return W = diag(v) + H (sparse, nfaces x nfaces) and diagnostics."""
        s = self.log_scale(inputs)
        v = base_weight*np.exp(s)
        G = np.sqrt(inputs['geometry']*np.exp(s))*inputs['active']
        H = sparse.csr_matrix((len(v), len(v)))
        for k, X in inputs['blocks']:
            if self.omega[k] != 0.:
                B = sparse.diags(G) @ X @ sparse.diags(G)
                H = H+self.omega[k]*(B-B.T)
        return (sparse.diags(v)+H).tocsr(), {'v': v, 'H': H.tocsr(), 's': s}
