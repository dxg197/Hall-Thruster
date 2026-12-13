"""Work-compatible (mimetic) corner-flux Hall-current discretization, v8.

Why this exists
---------------
The v7 audit found that cell constitutive electron work and paired face work
disagree by 22-32% on the finest frozen device grid.  A decomposition of the
face work (``docs/COMPATIBLE_CURRENT_V8.md``) shows that the Hall (skew) part
contributes < 1 W.  The disagreement is a cancellation between two ~9 kW
symmetric terms: the face-normal part ``sigma_aa g_a^2`` evaluated with the
compact two-point gradient and the off-diagonal part ``sigma_ab g_a <g_b>``
evaluated with an averaged transverse gradient.  With a strongly tilted,
nearly field-aligned equipotential structure, ``sigma_par (b.grad phi)^2`` is
small, so a small inconsistency between those two gradient reconstructions
becomes a large relative work error (and spurious cross-field transport).

Scheme
------
Every cell-corner (vertex) c of the annular mesh receives one discrete
gradient ``g_c`` assembled from the compact normal gradients of the faces
that touch it::

    g_a(c) = sum_{f touches c, axis(f)=a} w_cf * D_f phi ,   sum_f w_cf = 1.

The anisotropic part of the conductivity, ``sigma_A = sigma - sigma_perp I``
(parallel excess plus the full Hall tensor), acts at corners.  The isotropic
perpendicular part ``sigma_perp`` uses the compact two-point face flux, which
keeps the operator coercive and suppresses the cell-centred checkerboard mode
of a pure corner scheme.  The conservative face current is the adjoint::

    I_f = (1/d_f) sum_{c on f} w_cf W_c q_a(c) + A_f sigma_perp,f F_n,f + I_ion,f

with ``W_c`` the exact cylindrical dual (corner) volume.  This gives an exact
discrete identity between paired face work and a local constitutive work
density::

    sum_f I_e,f * (-D_f phi d_f)
        = sum_c W_c E_c . sigma_A,c (E_c + P_c)  +  sum_f compact work_f
          - (radial wall-corner term)

so local heating, the force field and the face-current ledger come from one
discrete gradient.  The Hall contribution ``E.sigma_H.E`` vanishes exactly at
every corner.  Radial (current-specified) walls eliminate the unknown radial
corner derivative from the full-tensor total-current condition, as in v7.

This is a support-operator / symmetric (Gunter-type) scheme for the
anisotropic part.  It is not proven monotone; positivity of the discrete
symmetric form is checked numerically in the tests.
"""
import numpy as np
from scipy import sparse

from .constants import QE, ME


COMPATIBLE_CURRENT_OPERATOR_VERSION = 'cylindrical_hall_current_v8_compatible_corner_v2'


def _rotation_weights(delta):
    """Native-component transfer between cell, corner and face bases (a <- b).

    Physical cylindrical components are interpolated as smooth functions of
    theta.  This is exact for axisymmetric fields (e.g. coil fields).  Rigid
    Cartesian rotation of the cell vectors (the v5-v7 face rule) instead
    shrinks |B_r|, |B_theta| by cos(dtheta/2) when two neighbours are averaged
    at a corner: 7.6% at ntheta=8, which the strongly anisotropic tensor
    amplifies into a large current error.  ``delta`` is kept in the signature
    to document the basis offset that is deliberately not applied.
    """
    one = np.ones_like(delta)
    return {(0, 0): one, (1, 1): one, (2, 2): one}


class CompatibleCornerReconstruction:
    """Corner-gradient topology and operators on an ``OpenCylindricalFaces``."""

    def __init__(self, faces, boundary_reconstruction, *, stabilization=1.0,
                 terminal_tangential='adjacent', wall_extrapolation=False, stabilization_closure=None):
        if terminal_tangential not in ('zero', 'adjacent'):
            raise ValueError("terminal_tangential must be 'zero' or 'adjacent'")
        self.terminal_tangential = terminal_tangential
        if isinstance(stabilization, bool) or not isinstance(stabilization, (int, float, np.integer, np.floating)):
            raise ValueError('stabilization must be a real number')
        if not isinstance(wall_extrapolation, (bool, np.bool_)):
            raise ValueError('wall_extrapolation must be a boolean')
        if not np.isfinite(stabilization) or stabilization < 0:
            raise ValueError('stabilization must be finite and nonnegative')
        self.stabilization = float(stabilization)
        from .stabilization_closure import StabilizationClosure
        self.stabilization_closure = StabilizationClosure.from_any(stabilization_closure)
        if self.stabilization_closure is not None and self.stabilization <= 0:
            raise ValueError('stabilization_closure needs stabilization > 0')
        f = faces; m = f.mesh
        self.faces = f
        self.boundary = boundary_reconstruction  # supplies free-scalar derivatives
        nr, nt, nz = m.shape
        self.corner_shape = (nr + 1, nt, nz + 1)
        self.ncorners = int(np.prod(self.corner_shape))
        cid = np.arange(self.ncorners).reshape(self.corner_shape)
        self.corner_index = cid
        # --- corners of every face (existing face ordering) ---------------
        face_corners = np.zeros((f.nfaces, 4), dtype=int)
        for a, name in enumerate(('r', 'theta', 'z')):
            sl = f.slices[name]
            i, j, k = np.indices(f.shapes[name]).reshape(3, -1)
            jp = (j + 1) % nt
            if a == 0:
                corners = [cid[i, j, k], cid[i, jp, k], cid[i, j, k + 1], cid[i, jp, k + 1]]
            elif a == 1:
                corners = [cid[i, jp, k], cid[i + 1, jp, k], cid[i, jp, k + 1], cid[i + 1, jp, k + 1]]
            else:
                corners = [cid[i, j, k], cid[i + 1, j, k], cid[i, jp, k], cid[i + 1, jp, k]]
            face_corners[sl] = np.stack(corners, axis=1)
        self.face_corners = face_corners
        # --- exact cylindrical dual volumes --------------------------------
        r = m.r_edges_m; dr = m.dr_m
        wr = r * dr
        wr[0] = .5 * dr * (r[0] + .25 * dr)
        wr[-1] = .5 * dr * (r[-1] - .25 * dr)
        wz = np.full(nz + 1, m.dz_m); wz[[0, -1]] *= .5
        self.dual_volume = (wr[:, None, None] * m.dtheta_rad * wz[None, None, :]
                            * np.ones((1, nt, 1))).ravel()
        corner_i, corner_j, corner_k = np.indices(self.corner_shape).reshape(3, -1)
        self.radial_wall = (corner_i == 0) | (corner_i == nr)
        self.terminal = (corner_k == 0) | (corner_k == nz)
        self.corner_theta = m.theta_edges_rad[corner_j]
        self.corner_r = r[corner_i]
        # --- gradient assembly weights (potential and free scalars) --------
        self.assemble_pot = [self._assembly(a, exclude_wall=True) for a in range(3)]
        self.assemble_free = [self._assembly(a, exclude_wall=False) for a in range(3)]
        # Terminal-corner tangential gradient.  'adjacent' (default) uses the
        # same weights for gradient and flux, so the Hall tensor is exactly
        # skew and the symmetric operator part is positive definite in the
        # assembled matrix (tested).  'zero' imposes the exact zero
        # tangential derivative of a constant-potential plane; it was
        # slightly more accurate in some manufactured cases but makes the
        # symmetric part indefinite at high Hall parameter, so it is opt-in.
        # Either way the gradient/flux difference is in the audited
        # boundary work term.
        tangential_keep = sparse.diags((~self.terminal if terminal_tangential == 'zero'
                                        else np.ones(self.ncorners, bool)).astype(float))
        self.gradient_pot = [(tangential_keep @ self.assemble_pot[a]).tocsr() if a < 2
                             else self.assemble_pot[a] for a in range(3)]
        # Radial-wall corners: the adjacent theta/z faces sit half a cell
        # inside the wall.  Linear extrapolation to the wall from the corner
        # layers at dr/2 (one-sided) and dr (two-sided), g_w = 2 g_0 - g_1,
        # makes the tangential gradient used in the wall elimination second
        # order.  Flux weights are unchanged, so current consistency holds and
        # the gradient/flux difference appears in the audited boundary term.
        self.wall_extrapolation = bool(wall_extrapolation)
        if self.wall_extrapolation and nr >= 2:
            neighbour = np.arange(self.ncorners).reshape(self.corner_shape)
            inner = neighbour[0].ravel(); inner_next = neighbour[1].ravel()
            outer = neighbour[-1].ravel(); outer_next = neighbour[-2].ravel()
            for a in (1, 2):
                A = self.gradient_pot[a].tolil()
                base = self.gradient_pot[a]
                for wall_rows, next_rows in ((inner, inner_next), (outer, outer_next)):
                    extrap = (2. * base[wall_rows] - base[next_rows]).tolil()
                    for row, new in zip(wall_rows, extrap.rows):
                        pass
                    A[wall_rows] = extrap
                self.gradient_pot[a] = A.tocsr()
        # --- corner state averaging from adjacent cells --------------------
        rows = []; cols = []; deltas = []
        ids = np.arange(f.ncells).reshape(m.shape)
        for di in (-1, 0):
            for dj in (-1, 0):
                for dk in (-1, 0):
                    ci = corner_i + di; cj = (corner_j + dj) % nt; ck = corner_k + dk
                    ok = (ci >= 0) & (ci < nr) & (ck >= 0) & (ck < nz)
                    rows.append(np.flatnonzero(ok))
                    cols.append(ids[ci[ok], cj[ok], ck[ok]])
        rows = np.concatenate(rows); cols = np.concatenate(cols)
        count = np.bincount(rows, minlength=self.ncorners).astype(float)
        weight = 1. / count[rows]
        self.corner_average = sparse.coo_matrix((weight, (rows, cols)),
                                                shape=(self.ncorners, f.ncells)).tocsr()
        ctheta = m.centers_rtheta_z[..., 1].ravel()
        delta = self.corner_theta[rows] - ctheta[cols]
        rot = _rotation_weights(delta)
        self.corner_vector = {key: sparse.coo_matrix((weight * val, (rows, cols)),
                              shape=(self.ncorners, f.ncells)).tocsr() for key, val in rot.items()}
        # cell <- its corners (8 corners each, equal weights), rotated.
        cell_weight = np.full(len(rows), 1. / 8.)
        rot_back = _rotation_weights(-delta)
        self.cell_from_corner = {key: sparse.coo_matrix((cell_weight * val, (cols, rows)),
                                 shape=(f.ncells, self.ncorners)).tocsr() for key, val in rot_back.items()}
        # face <- its 4 corners, rotated into the face basis.
        frows = np.repeat(np.arange(f.nfaces), 4); fcols = face_corners.ravel()
        fdelta = f.theta[frows] - self.corner_theta[fcols]
        frot = _rotation_weights(fdelta)
        self.face_from_corner = {key: sparse.coo_matrix((.25 * val, (frows, fcols)),
                                 shape=(f.nfaces, self.ncorners)).tocsr() for key, val in frot.items()}
        # face current <- corner flux: (1/d_f) w_cf W_c, axis by axis.
        # Same-axis face <- corner <- face averaging M (consistency projector).
        rows = []
        for a in range(3):
            sel = np.flatnonzero((f.axis == a) & ~f.radial_boundary)
            avg = sparse.coo_matrix((np.full(4 * len(sel), .25), (np.repeat(sel, 4), face_corners[sel].ravel())),
                                    shape=(f.nfaces, self.ncorners)).tocsr()
            rows.append(avg @ self.assemble_pot[a])
        self.same_axis_average = sum(rows[1:], rows[0]).tocsr()
        self.flux_from_corner = [
            (sparse.diags(1. / f.distance) @ self.assemble_pot[a].T @ sparse.diags(self.dual_volume)).tocsr()
            for a in range(3)]

    def _assembly(self, axis, *, exclude_wall):
        """Return (ncorners x nfaces) gradient weights w_cf for one axis."""
        f = self.faces
        faces = np.flatnonzero(f.axis == axis)
        if exclude_wall:
            faces = faces[~f.radial_boundary[faces]]
        rows = self.face_corners[faces].ravel(); cols = np.repeat(faces, 4)
        count = np.bincount(rows, minlength=self.ncorners).astype(float)
        weight = 1. / count[rows]
        if axis != 0:
            # v2: theta and z faces at an interior radial corner are weighted by their cylindrical
            # sub-volume, (1 +/- dr/(4 r_c)) for the cell outside/inside the corner radius.  The weights
            # still sum to one, so uniform gradients stay exact, and wall-cell face currents no longer
            # carry the first-order +/- dr/(8 r) error of equal weights (2026-12-13 review).
            m = f.mesh
            corner_i = np.unravel_index(rows, self.corner_shape)[0]
            name = 'theta' if axis == 1 else 'z'
            cell_i = np.unravel_index(cols - f.slices[name].start, f.shapes[name])[0]
            interior = (corner_i > 0) & (corner_i < m.nr)
            sign = np.where(cell_i == corner_i, 1., -1.)
            weight = weight * np.where(interior, 1. + sign * m.dr_m / (4. * m.r_edges_m[corner_i]), 1.)
        return sparse.coo_matrix((weight, (rows, cols)), shape=(self.ncorners, f.nfaces)).tocsr()

    # ------------------------------------------------------------------ state
    def corner_scalar(self, values, *, positive=False):
        x = np.asarray(values, dtype=float).ravel()
        if positive:
            return np.exp(self.corner_average @ np.log(x))
        return self.corner_average @ x

    def corner_vectors(self, values):
        x = np.asarray(values, dtype=float).reshape(self.faces.ncells, 3)
        return self._apply(self.corner_vector, x)

    def cell_vectors(self, corner_values):
        return self._apply(self.cell_from_corner, np.asarray(corner_values).reshape(self.ncorners, 3))

    def face_vectors(self, corner_values):
        return self._apply(self.face_from_corner, np.asarray(corner_values).reshape(self.ncorners, 3))

    @staticmethod
    def _apply(ops, x):
        out = []
        for a in range(3):
            total = 0.
            for b in range(3):
                op = ops.get((a, b))
                if op is not None:
                    total = total + op @ x[:, b]
            out.append(total)
        return np.stack(out, axis=1)

    def free_gradient(self, values):
        """Corner gradient of a free scalar (ln n or Te), one-sided at boundaries."""
        d = self.boundary.free_normal @ np.asarray(values, dtype=float).ravel()
        return np.stack([op @ d for op in self.assemble_free], axis=1)

    def pressure_force(self, n, T):
        Tc = self.corner_scalar(np.maximum(np.asarray(T, dtype=float), 0.))
        return self.free_gradient(np.log(n)) * Tc[:, None] + self.free_gradient(T)

    # ------------------------------------------------------------- assembly
    def assemble(self, n, T, nu, B, ion_face, radial, anode_V, cathode_V, imposed, conductivity):
        """Return flux operator, constants and corner data for the current law."""
        f = self.faces
        nc = self.corner_scalar(n, positive=True)
        nuc = self.corner_scalar(nu, positive=True)
        Bc = self.corner_vectors(B)
        sigma = conductivity(nc, nuc, Bc)
        mag = np.linalg.norm(Bc, axis=-1)
        beta = QE * mag / (ME * nuc)
        sigma0 = nc * QE**2 / (ME * nuc)
        perp = sigma0 / (1. + beta**2)
        sigma_A = sigma - perp[:, None, None] * np.eye(3)
        P = self.pressure_force(n, T)
        Eind = np.zeros((self.ncorners, 3)) if imposed is None else self.corner_vectors(imposed)
        bg = f.boundary_gradient(anode_V, cathode_V)
        # corner potential gradients: g = G phi + g0
        G = [(self.gradient_pot[a] @ f.D).tocsr() for a in range(3)]
        g0 = [self.gradient_pot[a] @ bg for a in range(3)]
        # wall elimination with the full tensor and the prescribed electron
        # normal current density (total wall current minus ion current).
        wall_faces = np.flatnonzero(f.radial_boundary)
        je_face = np.zeros(f.nfaces)
        je_face[wall_faces] = (radial[wall_faces] - ion_face[wall_faces]) / f.area[wall_faces]
        wall_avg = self.assemble_free[0]
        je_corner = wall_avg @ je_face
        w = self.radial_wall
        srr = sigma[:, 0, 0]
        L1 = np.where(w, -sigma[:, 0, 1] / srr, 0.)
        L2 = np.where(w, -sigma[:, 0, 2] / srr, 0.)
        const = np.where(w, (np.einsum('ij,ij->i', sigma[:, 0, :], P + Eind) - je_corner) / srr, 0.)
        keep = sparse.diags((~w).astype(float))
        G[0] = (keep @ G[0] + sparse.diags(L1) @ G[1] + sparse.diags(L2) @ G[2]).tocsr()
        g0[0] = np.where(w, L1 * g0[1] + L2 * g0[2] + const, g0[0])
        # corner anisotropic flux q_A = sigma_A (-g + P + Eind)
        force_const = [-g0[b] + P[:, b] + Eind[:, b] for b in range(3)]
        flux_op = sparse.csr_matrix((f.nfaces, f.ncells))
        flux_const = np.zeros(f.nfaces)
        for a in range(3):
            Qa = sum((sparse.diags(-sigma_A[:, a, b]) @ G[b] for b in range(3)),
                     sparse.csr_matrix((self.ncorners, f.ncells)))
            qa0 = sum(sigma_A[:, a, b] * force_const[b] for b in range(3))
            flux_op = flux_op + self.flux_from_corner[a] @ Qa
            flux_const = flux_const + self.flux_from_corner[a] @ qa0
        # compact isotropic perpendicular part on faces
        bnd = self.boundary
        nf = bnd.scalar_faces(n, positive=True); nuf = bnd.scalar_faces(nu, positive=True)
        Bf = bnd.vector_faces(B)
        face_sigma = conductivity(nf, nuf, Bf)
        betaf = QE * np.linalg.norm(Bf, axis=-1) / (ME * nuf)
        perp_f = nf * QE**2 / (ME * nuf) / (1. + betaf**2)
        Tf = bnd.scalar_faces(T, nonnegative=True)
        Pn = Tf * (bnd.free_normal @ np.log(np.asarray(n).ravel())) + bnd.free_normal @ np.asarray(T).ravel()
        if imposed is None:
            En = np.zeros(f.nfaces)
        else:
            En = bnd.vector_faces(imposed)[np.arange(f.nfaces), f.axis]
        active = ~f.radial_boundary
        cf = np.where(active, f.area * perp_f, 0.)
        flux_op = flux_op - sparse.diags(cf) @ f.D
        flux_const = flux_const + cf * (-bg + Pn + En)
        # Mimetic stability term: penalize only the part of the compact face
        # force that the corner gradient cannot see, r = (I - M) w.  It is
        # O(h^2) for smooth fields, removes the multi-direction alternating
        # (hourglass) kernel of the corner gradient, and its work
        # r^T V kappa r >= 0 enters the audited identity explicitly.
        K = None; w_const = None; closure = None
        if self.stabilization > 0:
            sym_A = .5 * (sigma_A + sigma_A.transpose(0, 2, 1))
            corner_nn = [np.clip(sym_A[:, a, a], 0., None) for a in range(3)]
            kappa = np.zeros(f.nfaces)
            for a in range(3):
                sel = f.axis == a
                kappa[sel] = corner_nn[a][self.face_corners[sel]].mean(axis=1)
            kappa = self.stabilization * np.where(active, kappa, 0.)
            act = sparse.diags(active.astype(float))
            R = (act @ (sparse.identity(f.nfaces, format='csr') - self.same_axis_average) @ act).tocsr()
            closure = None
            if self.stabilization_closure is None:
                K = (sparse.diags(1. / f.distance) @ R.T @ sparse.diags(f.area * f.distance * kappa) @ R).tocsr()
            else:
                inputs = self.stabilization_closure.inputs(self, sigma_A, beta, active)
                W, closure = self.stabilization_closure.face_matrix(inputs, f.area * f.distance * kappa)
                closure['R'] = R
                K = (sparse.diags(1. / f.distance) @ R.T @ W @ R).tocsr()
            w_const = np.where(active, -bg + Pn + En, 0.)
            flux_op = flux_op - K @ (act @ f.D)
            flux_const = flux_const + K @ w_const
        flux_op = sparse.diags(active.astype(float)) @ flux_op
        total_constant = np.where(active, flux_const + ion_face, radial)
        # Express in the v5-v7 convention I = -flux_operator @ phi + constant.
        data = dict(sigma=sigma, sigma_A=sigma_A, perp_corner=perp, P=P, Eind=Eind,
                    G=G, g0=g0, perp_face=perp_f, Pn=Pn, En=En, bg=bg,
                    face_sigma=face_sigma, beta=beta, K=K, w_const=w_const, closure=closure)
        return (-flux_op).tocsr(), total_constant, data

    def face_gradient_operators(self, data):
        """Face-basis gradient diagnostic: compact normal, corner-mean transverse."""
        f = self.faces; G = data['G']; g0 = data['g0']
        ops = []; consts = []
        cg = [None] * 3
        for a in range(3):
            op = sparse.csr_matrix((f.nfaces, f.ncells)); c = np.zeros(f.nfaces)
            for b in range(3):
                rot = self.face_from_corner.get((a, b))
                if rot is not None:
                    op = op + rot @ G[b]; c = c + rot @ g0[b]
            cg[a] = (op, c)
        for a in range(3):
            op, c = cg[a]
            normal = (f.axis == a) & ~f.radial_boundary
            op = sparse.diags((~normal).astype(float)) @ op + sparse.diags(normal.astype(float)) @ f.D
            c = np.where(normal, data['bg'], c)
            ops.append(op.tocsr()); consts.append(c)
        return ops, np.stack(consts, axis=1)

    def corner_fields(self, data, phi):
        g = np.stack([data['G'][a] @ phi + data['g0'][a] for a in range(3)], axis=1)
        return -g + data['Eind'], data['P']

    def work_audit(self, data, phi, electron_face, emf):
        """Exact compatible-work identity and conventional cell diagnostic terms.

        Electrostatic identity (no rescaling, exact up to roundoff)::

            sum_c W_c (-g_c).q_A,c + compact = paired_electrostatic + boundary
            boundary = sum_c W_c q_A,c . (-g_c + sum_f w_cf D_f phi)

        The boundary term is nonzero only at radial-wall corners (eliminated
        radial derivative) and terminal corners (zero tangential derivative).
        """
        f = self.faces
        E, P = self.corner_fields(data, phi)
        qA = np.einsum('nij,nj->ni', data['sigma_A'], E + P)
        corner_work = float(np.sum(self.dual_volume * np.einsum('ni,ni->n', E, qA)))
        active = ~f.radial_boundary
        Dn = f.D @ phi + data['bg']
        compact_force = -Dn + data['Pn'] + data['En']
        compact = float(np.sum(np.where(active, f.area * f.distance * data['perp_face']
                                        * (-Dn + data['En']) * compact_force, 0.)))
        g = np.stack([data['G'][a] @ phi + data['g0'][a] for a in range(3)], axis=1)
        gflux = np.stack([self.assemble_pot[a] @ Dn for a in range(3)], axis=1)
        diff = self.dual_volume[:, None] * qA * (gflux - g)
        wall = self.radial_wall
        # Radial wall corners: radial component plus the tangential (theta, z) parts that
        # wall_extrapolation introduces at non-terminal wall corners.
        wall_term = (float(np.sum(diff[wall, 0])) + float(np.sum(diff[wall & ~self.terminal, 1:]))
                     + float(np.sum(diff[wall & self.terminal, 2])))
        terminal_term = float(np.sum(diff[self.terminal & ~wall, :2])) + float(np.sum(diff[self.terminal & wall, 1]))
        boundary = float(np.sum(diff))
        es_corner = float(np.sum(self.dual_volume * np.einsum('ni,ni->n', -g, qA)))
        es_compact = float(np.sum(np.where(active, f.area * f.distance * data['perp_face'] * (-Dn) * compact_force, 0.)))
        paired_es = float(np.sum(np.where(active, electron_face * (-Dn * f.distance), 0.)))
        paired = float(np.sum(np.where(active, electron_face * emf, 0.)))
        stab = 0.; stab_es = 0.
        if data['K'] is not None:
            Is = data['K'] @ (-np.where(active, f.D @ phi, 0.) + data['w_const'])
            stab = float(np.sum(np.where(active, Is * emf, 0.)))
            stab_es = float(np.sum(np.where(active, Is * (-Dn * f.distance), 0.)))
        hall = .5 * (data['sigma'] - data['sigma'].transpose(0, 2, 1))
        sym = .5 * (data['sigma'] + data['sigma'].transpose(0, 2, 1))
        closure_terms = {}
        if data.get('closure') is not None:
            c = data['closure']
            u = c['R'] @ (-np.where(active, f.D @ phi, 0.) + data['w_const'])
            # Electrical-ledger split of stabilization_work_W = sum(I_s*emf): the
            # emf excludes pressure, so the skew (Hall) part does nonzero electrical
            # work where the pressure force is unresolved, exactly like the physical
            # Hall tensor.  The *_force_W terms are u^T v u and u^T H u in the total
            # (E+P) force inner product, where H does zero work by construction.
            inv_d = 1. / f.distance
            I_diss = inv_d * (c['R'].T @ (c['v'] * u)); I_hall = inv_d * (c['R'].T @ (c['H'] @ u))
            closure_terms = {'closure_dissipation_force_W': float(np.sum(c['v'] * u * u)),
                             'closure_hall_force_W': float(u @ (c['H'] @ u)),
                             'closure_dissipation_electrical_W': float(np.sum(np.where(active, I_diss * emf, 0.))),
                             'closure_hall_electrical_W': float(np.sum(np.where(active, I_hall * emf, 0.))),
                             'closure_log_scale_min': float(np.min(c['s'][active])),
                             'closure_log_scale_max': float(np.max(c['s'][active]))}
        return {**closure_terms,'compatible_corner_work_W': corner_work, 'compatible_compact_face_work_W': compact,
                'stabilization_work_W': stab,
                'compatible_constitutive_work_W': corner_work + compact + stab,
                'radial_wall_corner_work_W': wall_term,
                'terminal_corner_tangential_work_W': terminal_term,
                'boundary_corner_work_W': boundary,
                'other_corner_work_W': boundary - wall_term - terminal_term,
                'paired_active_face_electron_work_W': paired,
                'compatible_identity_residual_W': es_corner + es_compact + stab_es - paired_es - boundary,
                'corner_hall_EE_work_W': float(np.sum(self.dual_volume * np.einsum('ni,nij,nj->n', E, hall, E))),
                'corner_min_EsymE_W_m3': float(np.min(np.einsum('ni,nij,nj->n', E + P, sym, E + P)))}
