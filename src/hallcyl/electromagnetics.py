"""Compatible native cylindrical electromagnetic reference operators.

Primal edge voltages and magnetic face fluxes evolve full Maxwell equations
with physical epsilon_0 and mu_0. Integer incidence operators satisfy curl
grad = 0 and div curl = 0. Metric/material data appear only in positive
diagonal Hodge operators. Radial walls are PEC; theta and z are periodic.
These diagonal Hodge operators are a specified lumped cylindrical metric;
their quadratic energy is a discrete energy, not the exact continuum energy
integral of the piecewise reconstructed Whitney fields. In particular the
axial magnetic-face metric uses the midpoint annular face area.

This is a numerical annular cavity reference, not free-space magnetic
boundaries, a ferromagnetic circuit, or a validated thruster discharge.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized
from .mesh import CylindricalMesh
from .constants import EPS0

C_LIGHT = 299792458.0
MU0 = 1.0/(EPS0*C_LIGHT**2)


class CylindricalDEC:
    """Full-annulus primal/dual topology and cylindrical diagonal metrics.

    G maps nodal potentials to oriented edge differences; C maps edges to
    face circulations; D maps face fluxes to oriented cell flux sums.
    Charge Gauss law is Q=-G.T @ (electric_hodge_F * edge_voltage).
    A transferred edge charge obeys Q_new-Q_old=G.T @ transferred_charge.
    """
    def __init__(self, mesh: CylindricalMesh):
        self.mesh = mesh
        nr, nt, nz = mesh.shape
        self.node_shape = (nr+1, nt, nz)
        self.node_index = np.arange(np.prod(self.node_shape)).reshape(self.node_shape)
        self.n_nodes = self.node_index.size
        self.edge_index, self.face_index = {}, {}
        offset = 0
        for name, shape in [("r", (nr, nt, nz)), ("theta", self.node_shape), ("z", self.node_shape)]:
            count = int(np.prod(shape))
            self.edge_index[name] = np.arange(offset, offset+count).reshape(shape)
            offset += count
        self.n_edges = offset
        offset = 0
        for name, shape in [("r", self.node_shape), ("theta", (nr, nt, nz)), ("z", (nr, nt, nz))]:
            count = int(np.prod(shape))
            self.face_index[name] = np.arange(offset, offset+count).reshape(shape)
            offset += count
        self.n_faces = offset
        self.n_cells = int(np.prod(mesh.shape))

        def incidence(shape, terms):
            row, col, values = [], [], []
            for target, source, sign in terms:
                row.append(np.asarray(target).ravel())
                col.append(np.asarray(source).ravel())
                values.append(np.full(np.asarray(target).size, sign, dtype=np.int8))
            result = sparse.coo_matrix((np.concatenate(values), (np.concatenate(row), np.concatenate(col))),
                                       shape=shape, dtype=np.int64).tocsr()
            result.sum_duplicates(); result.eliminate_zeros()
            return result

        node = self.node_index
        er, et, ez = [self.edge_index[a] for a in ["r", "theta", "z"]]
        fr, ft, fz = [self.face_index[a] for a in ["r", "theta", "z"]]
        self.G = incidence((self.n_edges, self.n_nodes), [
            (er, node[1:], 1), (er, node[:-1], -1),
            (et, np.roll(node, -1, axis=1), 1), (et, node, -1),
            (ez, np.roll(node, -1, axis=2), 1), (ez, node, -1)])
        self.C = incidence((self.n_faces, self.n_edges), [
            (fr, et, 1), (fr, np.roll(ez, -1, axis=1), 1),
            (fr, np.roll(et, -1, axis=2), -1), (fr, ez, -1),
            (ft, ez[:-1], 1), (ft, np.roll(er, -1, axis=2), 1),
            (ft, ez[1:], -1), (ft, er, -1),
            (fz, er, 1), (fz, et[1:], 1),
            (fz, np.roll(er, -1, axis=1), -1), (fz, et[:-1], -1)])
        cells = np.arange(self.n_cells).reshape(mesh.shape)
        self.D = incidence((self.n_cells, self.n_faces), [
            (cells, fr[1:], 1), (cells, fr[:-1], -1),
            (cells, np.roll(ft, -1, axis=1), 1), (cells, ft, -1),
            (cells, np.roll(fz, -1, axis=2), 1), (cells, fz, -1)])

        radius = mesh.r_edges_m
        dual_lo = np.maximum(mesh.r_inner_m, radius-mesh.dr_m/2)
        dual_hi = np.minimum(mesh.r_outer_m, radius+mesh.dr_m/2)
        dual_sector = 0.5*(dual_hi**2-dual_lo**2)*mesh.dtheta_rad
        self.node_volumes_m3 = np.broadcast_to((dual_sector*mesh.dz_m)[:, None, None], self.node_shape).copy().ravel()
        h1r = mesh.r_centers_m*mesh.dtheta_rad*mesh.dz_m/mesh.dr_m
        h1t = mesh.dz_m*np.log(dual_hi/dual_lo)/mesh.dtheta_rad
        h1z = dual_sector/mesh.dz_m
        h2r = np.log(dual_hi/dual_lo)/(mesh.dtheta_rad*mesh.dz_m)
        h2t = mesh.r_centers_m*mesh.dtheta_rad/(mesh.dr_m*mesh.dz_m)
        h2z = mesh.dz_m/mesh.axial_face_areas_m2

        def radial_broadcast(array, shape):
            return np.broadcast_to(array[:, None, None], shape).copy().ravel()

        self.electric_hodge_F = EPS0*np.concatenate([
            radial_broadcast(h1r, er.shape), radial_broadcast(h1t, et.shape), radial_broadcast(h1z, ez.shape)])
        self.magnetic_hodge_inv_H = np.concatenate([
            radial_broadcast(h2r, fr.shape), radial_broadcast(h2t, ft.shape), radial_broadcast(h2z, fz.shape)])/MU0
        self.edge_lengths_m = np.concatenate([
            np.full(er.size, mesh.dr_m), radial_broadcast(radius*mesh.dtheta_rad, et.shape), np.full(ez.size, mesh.dz_m)])
        self.face_areas_m2 = np.concatenate([
            radial_broadcast(radius*mesh.dtheta_rad*mesh.dz_m, fr.shape),
            np.full(ft.size, mesh.dr_m*mesh.dz_m), radial_broadcast(mesh.axial_face_areas_m2, fz.shape)])

        constrained = np.zeros(self.n_edges, dtype=bool)
        constrained[et[[0, -1]].ravel()] = True
        constrained[ez[[0, -1]].ravel()] = True
        self.constrained_edge_indices = np.flatnonzero(constrained)
        self.active_edge_indices = np.flatnonzero(~constrained)
        self.boundary_node_indices = node[[0, -1]].ravel()
        self.interior_node_indices = node[1:-1].ravel()
        self._electrostatic_factorization = None

    def charge_from_electric(self, electric_edge_V):
        electric = _vector(electric_edge_V, self.n_edges, "electric_edge_V")
        return np.asarray(-self.G.T@(self.electric_hodge_F*electric)).ravel()

    def field_energy_J(self, electric_edge_V, magnetic_face_Wb):
        electric = _vector(electric_edge_V, self.n_edges, "electric_edge_V")
        magnetic = _vector(magnetic_face_Wb, self.n_faces, "magnetic_face_Wb")
        return float(0.5*np.dot(self.electric_hodge_F, electric**2)
                     + 0.5*np.dot(self.magnetic_hodge_inv_H, magnetic**2))

    def electrostatic_initialize(self, node_charge_C):
        """Grounded initialization; returns E and induced conductor charge.

        Interior Gauss law matches the supplied nodal charge. Grounded wall
        nodes receive the induced conductor charge required by Gauss law.
        No physical volume charge or mean is removed.
        """
        charge = _vector(node_charge_C, self.n_nodes, "node_charge_C")
        interior = self.interior_node_indices
        if self._electrostatic_factorization is None:
            stiffness = (self.G.T@sparse.diags(self.electric_hodge_F)@self.G).tocsc()
            self._electrostatic_factorization = factorized(stiffness[interior][:, interior].tocsc())
        potential = np.zeros(self.n_nodes)
        potential[interior] = self._electrostatic_factorization(charge[interior])
        electric = np.asarray(-self.G@potential).ravel()
        gauss_charge = self.charge_from_electric(electric)
        conductor_charge = np.zeros(self.n_nodes)
        boundary = self.boundary_node_indices
        conductor_charge[boundary] = gauss_charge[boundary]-charge[boundary]
        return electric, conductor_charge

    def magnetic_from_vector_potential(self, edge_vector_potential_Wb):
        potential = _vector(edge_vector_potential_Wb, self.n_edges, "edge_vector_potential_Wb")
        return np.asarray(self.C@potential).ravel()


def _vector(values, count, name):
    array = np.asarray(values, dtype=float)
    if array.shape != (count,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite vector of length {count}")
    return array


@dataclass
class MaxwellStep:
    electric_edge_V: np.ndarray
    magnetic_face_Wb: np.ndarray
    electric_midpoint_V: np.ndarray
    magnetic_midpoint_Wb: np.ndarray
    conductor_transferred_charge_C: np.ndarray
    conductor_charge_change_C: np.ndarray
    initial_field_energy_J: float
    final_field_energy_J: float
    current_work_J: float
    energy_balance_residual_J: float
    max_magnetic_divergence_T_m: float
    dt_over_vacuum_cfl: float
    active_ampere_residual_C: np.ndarray


class MaxwellMidpoint:
    """Implicit-midpoint full-Maxwell step on PEC-compatible edge unknowns.

    Pass transferred edge charge (current integrated over this dt), not
    current density. The dt/vacuum-CFL ratio is reported even though midpoint
    has no explicit-wave stability CFL restriction. Accurate electromagnetic
    transients still require temporal resolution and a refinement study.
    """
    def __init__(self, dec: CylindricalDEC, dt_s):
        if not np.isfinite(dt_s) or dt_s <= 0:
            raise ValueError("dt_s must be finite and positive")
        self.dec, self.dt_s = dec, float(dt_s)
        self.active_edge_indices = dec.active_edge_indices
        active = self.active_edge_indices
        curl = dec.C[:, active].tocsc()
        self.curl_active = curl
        stiffness = (curl.T@sparse.diags(dec.magnetic_hodge_inv_H)@curl).tocsc()
        self.operator = (sparse.diags(dec.electric_hodge_F[active]) + dt_s**2/4*stiffness).tocsc()
        self._factorized = factorized(self.operator)
        row_bound = np.asarray(abs(stiffness).sum(axis=1)).ravel()/dec.electric_hodge_F[active]
        self.vacuum_cfl_s = float(2/np.sqrt(np.max(row_bound)))

    def solve_active(self, right_hand_side):
        rhs = np.asarray(right_hand_side, dtype=float)
        if rhs.ndim not in [1, 2] or rhs.shape[0] != len(self.active_edge_indices) or not np.all(np.isfinite(rhs)):
            raise ValueError("RHS must be a finite active-edge vector or matrix of columns")
        return self._factorized(rhs)

    def _check_electric(self, electric):
        electric = _vector(electric, self.dec.n_edges, "electric_edge_V")
        if np.max(np.abs(electric[self.dec.constrained_edge_indices])) > 1e-12*max(1, np.max(np.abs(electric))):
            raise ValueError("PEC tangential edge voltages must be zero on radial walls")
        return electric

    def unforced_rhs(self, electric_old_V, magnetic_old_Wb):
        electric = self._check_electric(electric_old_V)
        magnetic = _vector(magnetic_old_Wb, self.dec.n_faces, "magnetic_old_Wb")
        rhs = self.dec.electric_hodge_F*electric + self.dt_s/2*(self.dec.C.T@(self.dec.magnetic_hodge_inv_H*magnetic))
        return np.asarray(rhs)[self.active_edge_indices]

    def step(self, electric_old_V, magnetic_old_Wb, transferred_charge_C):
        transferred = _vector(transferred_charge_C, self.dec.n_edges, "transferred_charge_C")
        electric_mid = np.zeros(self.dec.n_edges)
        rhs = self.unforced_rhs(electric_old_V, magnetic_old_Wb)-0.5*transferred[self.active_edge_indices]
        electric_mid[self.active_edge_indices] = self.solve_active(rhs)
        return self.finish(electric_old_V, magnetic_old_Wb, electric_mid, transferred)

    def finish(self, electric_old_V, magnetic_old_Wb, electric_midpoint_V, transferred_charge_C):
        """Finalize an externally coupled field/coil midpoint solution."""
        dec, dt = self.dec, self.dt_s
        old_e = self._check_electric(electric_old_V)
        old_b = _vector(magnetic_old_Wb, dec.n_faces, "magnetic_old_Wb")
        midpoint_e = self._check_electric(electric_midpoint_V)
        transferred = _vector(transferred_charge_C, dec.n_edges, "transferred_charge_C")
        new_e = 2*midpoint_e-old_e
        new_b = old_b-dt*(dec.C@midpoint_e)
        midpoint_b = 0.5*(old_b+new_b)
        ampere_difference = dt*(dec.C.T@(dec.magnetic_hodge_inv_H*midpoint_b))-dec.electric_hodge_F*(new_e-old_e)-transferred
        reaction = np.zeros(dec.n_edges)
        reaction[dec.constrained_edge_indices] = ampere_difference[dec.constrained_edge_indices]
        active_residual = np.asarray(ampere_difference)[dec.active_edge_indices]
        conductor_delta = np.asarray(dec.G.T@reaction).ravel()
        initial_energy = dec.field_energy_J(old_e, old_b)
        final_energy = dec.field_energy_J(new_e, new_b)
        work = float(np.dot(midpoint_e, transferred))
        divergence = np.asarray(dec.D@new_b).ravel()/dec.mesh.volumes_m3.ravel()
        return MaxwellStep(new_e, np.asarray(new_b), midpoint_e.copy(), midpoint_b,
                           np.asarray(reaction), conductor_delta, initial_energy, final_energy,
                           work, final_energy-initial_energy+work,
                           float(np.max(np.abs(divergence))), dt/self.vacuum_cfl_s, active_residual)


def _positions(dec, positions):
    result = np.asarray(positions, dtype=float)
    if result.ndim != 2 or result.shape[1] != 3 or not np.all(np.isfinite(result)):
        raise ValueError("Particle positions must be a finite (N,3) r-theta-z array")
    if np.any(result[:, 0] < dec.mesh.r_inner_m) or np.any(result[:, 0] > dec.mesh.r_outer_m):
        raise ValueError("Radial trajectory endpoints must lie inside the cavity; wall crossings are not implemented")
    return result


def _computational_positions(dec, positions):
    mesh = dec.mesh
    return np.column_stack([(positions[:, 0]-mesh.r_inner_m)/mesh.dr_m,
                             positions[:, 1]/mesh.dtheta_rad, positions[:, 2]/mesh.dz_m])


def deposit_nodal_charge(dec: CylindricalDEC, positions_rtheta_z, charges_C):
    positions = _positions(dec, positions_rtheta_z)
    charge = np.broadcast_to(np.asarray(charges_C, dtype=float), (len(positions),))
    if not np.all(np.isfinite(charge)):
        raise ValueError("Particle charges must be finite")
    coordinate = _computational_positions(dec, positions)
    base = np.floor(coordinate).astype(np.int64)
    base[:, 0] = np.minimum(base[:, 0], dec.mesh.nr-1)
    fraction = coordinate-base
    deposited = np.zeros(dec.n_nodes)
    for bits in range(8):
        offset = np.array([(bits >> d)&1 for d in range(3)])
        indices = base+offset
        flat = (indices[:, 0]*dec.mesh.ntheta+indices[:, 1]%dec.mesh.ntheta)*dec.mesh.nz+indices[:, 2]%dec.mesh.nz
        weights = np.prod(np.where(offset, fraction, 1-fraction), axis=1)
        deposited += np.bincount(flat, weights=charge*weights, minlength=dec.n_nodes)
    return deposited


@dataclass
class OrbitCoupling:
    gather_matrix: sparse.csr_matrix
    transferred_charge_C: np.ndarray
    node_charge_start_C: np.ndarray
    node_charge_end_C: np.ndarray
    physical_displacement_m: np.ndarray
    positions_end_unwrapped: np.ndarray
    charges_C: np.ndarray
    continuity_residual_C: np.ndarray

    def gather_electric(self, electric_edge_V):
        electric = _vector(electric_edge_V, self.gather_matrix.shape[1], "electric_edge_V")
        return np.asarray(self.gather_matrix@electric).reshape(-1, 3)

    def particle_work_J(self, electric_edge_V):
        electric = self.gather_electric(electric_edge_V)
        return float(np.sum(self.charges_C[:, None]*self.physical_displacement_m*electric))


def build_trajectory_coupling(dec: CylindricalDEC, positions_start, positions_end,
                              charges_C, *, periodic_path="shortest"):
    """Exact Whitney trajectory current and its work-conjugate electric gather.

    Trajectories are straight in computational r/theta/z coordinates and are
    split at each grid face. Two-point Gauss integration exactly integrates
    transverse bilinear edge shapes on each segment. Endpoint charge is nodal
    CIC. The transferred current obeys discrete continuity to roundoff.

    'shortest' selects periodic displacements below half a theta/z period;
    it cannot represent multiple windings. Use 'unwrapped' when endpoints
    explicitly encode the continuous trajectory, including winding counts.
    No radial wall crossing/reflection or relativistic particle model is
    supplied by this coupling operator.
    """
    start = _positions(dec, positions_start)
    end = _positions(dec, positions_end).copy()
    if start.shape != end.shape:
        raise ValueError("Trajectory endpoint arrays must have matching shape")
    charges = np.broadcast_to(np.asarray(charges_C, dtype=float), (len(start),)).copy()
    if not np.all(np.isfinite(charges)):
        raise ValueError("Particle charges must be finite")
    if periodic_path not in ["shortest", "unwrapped"]:
        raise ValueError("periodic_path must be 'shortest' or 'unwrapped'")
    if periodic_path == "shortest":
        for axis, period in [(1, 2*np.pi), (2, dec.mesh.length_m)]:
            end[:, axis] = start[:, axis]+((end[:, axis]-start[:, axis]+period/2)%period-period/2)
    middle_radius = 0.5*(start[:, 0]+end[:, 0])
    physical_delta = end-start
    physical_delta[:, 1] *= middle_radius
    u0 = _computational_positions(dec, start)
    u1 = _computational_positions(dec, end)
    rows, columns, data = [], [], []
    mesh = dec.mesh
    for particle in range(len(start)):
        delta = u1[particle]-u0[particle]
        fractions = [0.0, 1.0]
        for axis in range(3):
            if delta[axis] == 0:
                continue
            low, high = sorted([u0[particle, axis], u1[particle, axis]])
            count = int(np.ceil(high)-np.floor(low)-1)
            if count > 10000:
                raise ValueError("Trajectory crosses more than 10000 cells; split the timestep")
            planes = np.arange(np.floor(low)+1, np.ceil(high))
            fractions.extend(((planes-u0[particle, axis])/delta[axis]).tolist())
        fractions = np.unique(np.clip(fractions, 0, 1))
        for a, b in zip(fractions[:-1], fractions[1:]):
            if b <= a:
                continue
            center = 0.5*(a+b)
            half = 0.5*(b-a)
            nodes = np.array([center-half/np.sqrt(3), center+half/np.sqrt(3)])
            base = np.floor(u0[particle]+center*delta).astype(np.int64)
            base[0] = min(base[0], mesh.nr-1)
            local = u0[particle][None, :]+nodes[:, None]*delta[None, :]-base[None, :]
            for axis, component in enumerate(["r", "theta", "z"]):
                other = [d for d in range(3) if d != axis]
                scale = [mesh.dr_m, middle_radius[particle]*mesh.dtheta_rad, mesh.dz_m][axis]
                for bits in range(4):
                    indices = base.copy()
                    values = np.ones(2)
                    for bit, transverse in enumerate(other):
                        high = (bits >> bit)&1
                        indices[transverse] += high
                        values *= local[:, transverse] if high else 1-local[:, transverse]
                    indices[1] %= mesh.ntheta
                    indices[2] %= mesh.nz
                    edge = dec.edge_index[component][tuple(indices)]
                    weight = half*float(np.sum(values))/scale
                    rows.append(3*particle+axis); columns.append(edge); data.append(weight)
    gather = sparse.coo_matrix((data, (rows, columns)), shape=(3*len(start), dec.n_edges)).tocsr()
    gather.sum_duplicates()
    transferred = np.asarray(gather.T@(charges[:, None]*physical_delta).ravel()).ravel()
    old_charge = deposit_nodal_charge(dec, start, charges)
    new_charge = deposit_nodal_charge(dec, end, charges)
    continuity = new_charge-old_charge-np.asarray(dec.G.T@transferred).ravel()
    return OrbitCoupling(gather, transferred, old_charge, new_charge, physical_delta,
                         end, charges, continuity)


deposit_trajectory_current = build_trajectory_coupling


def gather_magnetic_field(dec: CylindricalDEC, magnetic_face_Wb, positions_rtheta_z):
    """Lowest-order mapped Whitney-face physical B at native particle positions.

    B_r and B_theta divide face flux by the exact face measure at the particle
    radius (r dtheta dz and dr dz), so B_r = c/r is exact.  B_z divides by the
    cell's annular z-face area r_c dr dtheta, the measure the flux was formed
    with; dividing by the particle radius (v0.7) gave a +-dr/(2r) sawtooth for a
    uniform B_z off the cell centre.  Cell-centre gathers are unchanged.
    """
    magnetic = _vector(magnetic_face_Wb, dec.n_faces, "magnetic_face_Wb")
    positions = _positions(dec, positions_rtheta_z)
    coordinate = _computational_positions(dec, positions)
    base = np.floor(coordinate).astype(np.int64)
    base[:, 0] = np.minimum(base[:, 0], dec.mesh.nr-1)
    fraction = coordinate-base
    result = np.zeros_like(positions)
    mesh = dec.mesh
    for axis, component in enumerate(["r", "theta", "z"]):
        for offset in [0, 1]:
            indices = base.copy()
            indices[:, axis] += offset
            indices[:, 1] %= mesh.ntheta
            indices[:, 2] %= mesh.nz
            face = dec.face_index[component][tuple(indices.T)]
            result[:, axis] += magnetic[face]*(fraction[:, axis] if offset else 1-fraction[:, axis])
    result[:, 0] /= positions[:, 0]*mesh.dtheta_rad*mesh.dz_m
    result[:, 1] /= mesh.dr_m*mesh.dz_m
    result[:, 2] /= mesh.r_centers_m[base[:, 0]]*mesh.dr_m*mesh.dtheta_rad
    return result
