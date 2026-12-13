"""Kinetic Xe/Xe+ components for the native cylindrical hybrid branch.

Heavy particles are kinetic; electrons are an external current/energy fluid.
Arrays store r, theta, z and physical vr, vtheta, vz, never Cartesian states.
Cell moments use nearest-cell deposition with physical cylindrical volumes.
The component does not assert that this finite sampling resolves a discharge.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
import json
import numpy as np

from .constants import QE, ME
from .particles import XENON_MASS_KG, BOLTZMANN_J_K, _wall_times

IONIZATION_ENERGY_EV = 12.1298437
BOUNDARY_NAMES = ("inner_wall", "outer_wall", "anode", "exhaust")


def cell_indices(mesh, position_rtheta_z):
    """Flat nearest-cell indices; theta periodic, r/z genuinely bounded."""
    pos = np.asarray(position_rtheta_z, dtype=float)
    if pos.ndim != 2 or pos.shape[1] != 3 or not np.all(np.isfinite(pos)):
        raise ValueError("Positions must be finite (N,3) native vectors")
    tol = 16*np.finfo(float).eps*max(mesh.r_outer_m, mesh.length_m)
    if (np.any(pos[:, 0] < mesh.r_inner_m-tol) or np.any(pos[:, 0] > mesh.r_outer_m+tol)
            or np.any(pos[:, 2] < -tol) or np.any(pos[:, 2] > mesh.length_m+tol)):
        raise ValueError("Particles lie outside open r/z domain")
    # floor(x/dx) can disagree by one ulp with the face values the trajectory crossings use (r_edges,
    # k*dtheta, k*dz), which aborted pushes for particles on or one ulp from a face. Reconcile against those
    # same face values, so a particle on a face belongs to the upper cell in both places.
    def reconcile(x, k, face, count):
        k = np.clip(k, 0, count-1)
        k = np.where((k > 0) & (x < face(k)), k-1, k)
        return np.where((k < count-1) & (x >= face(k+1)), k+1, k)
    r = pos[:, 0]; z = pos[:, 2]; theta = np.mod(pos[:, 1], 2*np.pi)
    ir = reconcile(r, np.floor((r-mesh.r_inner_m)/mesh.dr_m).astype(int), lambda k: mesh.r_edges_m[k], mesh.nr)
    it = reconcile(theta, np.floor(theta/mesh.dtheta_rad).astype(int), lambda k: k*mesh.dtheta_rad, mesh.ntheta)
    iz = reconcile(z, np.floor(z/mesh.dz_m).astype(int), lambda k: k*mesh.dz_m, mesh.nz)
    return np.ravel_multi_index((ir, it, iz), mesh.shape)


def _rotate_basis(vectors, angle_from, angle_to):
    """Change a physical vector's orthonormal cylindrical basis, not position."""
    vectors = np.asarray(vectors, dtype=float)
    delta = np.asarray(angle_to)-np.asarray(angle_from)
    c, s = np.cos(delta), np.sin(delta)
    return np.stack((vectors[..., 0]*c+vectors[..., 1]*s,
                     -vectors[..., 0]*s+vectors[..., 1]*c,
                     vectors[..., 2]), axis=-1)


FIELD_BASES = ('cylindrical', 'cartesian_v7')


def _check_basis(basis):
    if basis not in FIELD_BASES:
        raise ValueError(f"field basis must be one of {FIELD_BASES}")


def gather_cell_vector(mesh, field_rtheta_z, positions, basis='cylindrical'):
    """Nearest-cell physical vector at particle positions.

    'cylindrical' (default) holds the cell's (r, theta, z) components constant across the cell, so an
    axisymmetric field is gathered exactly and conserves angular momentum. 'cartesian_v7' (v0.7) holds
    the Cartesian vector constant and rotates it to the particle basis; a purely radial field then
    acquires E_theta = -E_r sin(theta_p - theta_c), up to sin(pi/ntheta) of E_r.
    """
    _check_basis(basis)
    field = np.asarray(field_rtheta_z, dtype=float)
    if field.shape != mesh.shape+(3,) or not np.all(np.isfinite(field)):
        raise ValueError("Cell field must be finite with shape mesh.shape+(3,)")
    ind = cell_indices(mesh, positions)
    if basis == 'cylindrical':
        return field.reshape(-1, 3)[ind]
    center_theta = mesh.centers_rtheta_z.reshape(-1, 3)[ind, 1]
    return _rotate_basis(field.reshape(-1, 3)[ind], center_theta, positions[:, 1])


@dataclass
class XenonParticles:
    position_rtheta_z: np.ndarray
    velocity_rtheta_z_m_s: np.ndarray
    weights_atoms: np.ndarray
    charge_state: np.ndarray

    def __post_init__(self):
        self.position_rtheta_z = np.asarray(self.position_rtheta_z, dtype=float)
        self.velocity_rtheta_z_m_s = np.asarray(self.velocity_rtheta_z_m_s, dtype=float)
        self.weights_atoms = np.asarray(self.weights_atoms, dtype=float)
        charge = np.asarray(self.charge_state)
        n = len(self.weights_atoms)
        if self.position_rtheta_z.shape != (n, 3) or self.velocity_rtheta_z_m_s.shape != (n, 3) or charge.shape != (n,):
            raise ValueError("Expected (N,3) positions/velocities and (N,) weights/charge")
        if (not np.all(np.isfinite(self.position_rtheta_z)) or not np.all(np.isfinite(self.velocity_rtheta_z_m_s))
                or not np.all(np.isfinite(self.weights_atoms)) or np.any(self.weights_atoms <= 0)
                or np.any(self.position_rtheta_z[:, 0] <= 0)):
            raise ValueError("Require finite states, positive radii and positive macro weights")
        if not np.all((charge == 0)|(charge == 1)):
            raise ValueError("This branch supports Xe and Xe+ only")
        self.charge_state = charge.astype(np.int8)

    def __len__(self):
        return len(self.weights_atoms)

    @classmethod
    def empty(cls):
        return cls(np.empty((0,3)), np.empty((0,3)), np.empty(0), np.empty(0,dtype=np.int8))

    def copy(self):
        return XenonParticles(self.position_rtheta_z.copy(), self.velocity_rtheta_z_m_s.copy(),
                              self.weights_atoms.copy(), self.charge_state.copy())

    def subset(self, selection):
        return XenonParticles(self.position_rtheta_z[selection].reshape(-1,3).copy(),
                              self.velocity_rtheta_z_m_s[selection].reshape(-1,3).copy(),
                              self.weights_atoms[selection].reshape(-1).copy(),
                              self.charge_state[selection].reshape(-1).copy())

    @classmethod
    def concatenate(cls, *batches):
        if not batches:
            return cls.empty()
        return cls(*(np.concatenate([getattr(batch,name) for batch in batches], axis=0)
                     for name in ('position_rtheta_z','velocity_rtheta_z_m_s','weights_atoms','charge_state')))

    @classmethod
    def from_injection(cls, batch):
        return cls(batch.position_rtheta_z.copy(), batch.velocity_rtheta_z_m_s.copy(),
                   batch.weights_atoms.copy(), np.zeros(len(batch.weights_atoms),dtype=np.int8))

    @property
    def atoms(self):
        return float(np.sum(self.weights_atoms))

    @property
    def heavy_mass_kg(self):
        return XENON_MASS_KG*self.atoms

    @property
    def charge_C(self):
        return QE*float(np.dot(self.weights_atoms,self.charge_state))

    @property
    def kinetic_energy_J(self):
        return float(.5*XENON_MASS_KG*np.sum(self.weights_atoms[:,None]*self.velocity_rtheta_z_m_s**2))

    @property
    def ionization_energy_J(self):
        return IONIZATION_ENERGY_EV*self.charge_C

    @property
    def momentum_reference_basis_kg_m_s(self):
        """Total physical momentum expressed in the fixed theta=0 vector basis."""
        v = _rotate_basis(self.velocity_rtheta_z_m_s,self.position_rtheta_z[:,1],0.)
        return XENON_MASS_KG*np.sum(self.weights_atoms[:,None]*v,axis=0)

    def moments(self, mesh, basis='cylindrical'):
        """Cell moments. The current deposit uses the same vector basis as gather_cell_vector, so the
        deposited J.E equals the gathered particle q v.E (adjoint-consistent)."""
        _check_basis(basis)
        ncell = int(np.prod(mesh.shape)); ind = cell_indices(mesh,self.position_rtheta_z)
        def deposit(value):
            return np.bincount(ind,weights=value,minlength=ncell).reshape(mesh.shape)
        ions = self.charge_state == 1
        number_i = deposit(self.weights_atoms*ions); number_n = deposit(self.weights_atoms*~ions)
        energy = .5*XENON_MASS_KG*self.weights_atoms*np.sum(self.velocity_rtheta_z_m_s**2,axis=1)
        if basis == 'cylindrical':
            v = self.velocity_rtheta_z_m_s
        else:
            theta_center = mesh.centers_rtheta_z.reshape(-1,3)[ind,1]
            v = _rotate_basis(self.velocity_rtheta_z_m_s,self.position_rtheta_z[:,1],theta_center)
        current = np.stack([deposit(QE*self.weights_atoms*ions*v[:,d])/mesh.volumes_m3 for d in range(3)],axis=-1)
        return {'n_neutral_m3':number_n/mesh.volumes_m3,'n_ion_m3':number_i/mesh.volumes_m3,
                'neutral_atoms_cells':number_n,'ion_atoms_cells':number_i,
                'ion_current_A_m2':current,'kinetic_energy_J_cells':deposit(energy),
                'neutral_kinetic_energy_J_cells':deposit(energy*~ions),
                'ion_kinetic_energy_J_cells':deposit(energy*ions),
                'ionization_energy_J_cells':number_i*QE*IONIZATION_ENERGY_EV}


def _boris(velocity,E,B,qm,dt):
    half = (.5*np.asarray(qm)*np.asarray(dt))[...,None]
    minus = velocity+half*E
    t=half*B; s=2*t/(1+np.sum(t*t,axis=1,keepdims=True))
    prime=minus+np.cross(minus,t)
    return minus+np.cross(prime,s)+half*E


def _drift_many(position,velocity,dt):
    dt=np.broadcast_to(np.asarray(dt),position.shape[:1]); radius=position[:,0]
    u=radius+velocity[:,0]*dt; w=velocity[:,1]*dt; r=np.hypot(u,w)
    if np.any(r<=0):
        raise RuntimeError("Native trajectory reached coordinate axis")
    pos=np.column_stack((r,np.mod(position[:,1]+np.arctan2(w,u),2*np.pi),position[:,2]+velocity[:,2]*dt))
    vel=np.column_stack(((u*velocity[:,0]+w*velocity[:,1])/r,radius*velocity[:,1]/r,velocity[:,2]))
    return pos,vel


def _exit_times(mesh,position,velocity):
    time,side=_wall_times(position,velocity,mesh.r_inner_m,mesh.r_outer_m)
    vz=velocity[:,2]; z=position[:,2]
    before=np.full(len(z),np.inf); after=before.copy()
    np.divide(-z,vz,out=before,where=vz<0)
    np.divide(mesh.length_m-z,vz,out=after,where=vz>0)
    use=before<time; time=np.where(use,before,time); side=np.where(use,2,side)
    use=after<time; time=np.where(use,after,time); side=np.where(use,3,side)
    return time,side


def trajectory_charge_transfers(mesh,positions,drift_velocities,durations,charges_C,
                               end_positions,hit_mask,boundary_codes):
    """Exact nearest-cell charge flux for the accepted native ballistic drifts.

    Arrays are oriented +r, +theta, +z. The angular entry j is the interface
    from cell j to j+1 (periodic). Exterior r/z entries record absorbed charge.
    Simultaneous corner crossings use deterministic r/theta/z order; their
    zero-duration intermediate cell changes cancel in local continuity.
    """
    qr=np.zeros((mesh.nr+1,mesh.ntheta,mesh.nz))
    qt=np.zeros(mesh.shape)
    qz=np.zeros((mesh.nr,mesh.ntheta,mesh.nz+1))
    starts=np.array(np.unravel_index(cell_indices(mesh,positions),mesh.shape)).T
    ends=np.array(np.unravel_index(cell_indices(mesh,end_positions),mesh.shape)).T
    for number in np.flatnonzero(charges_C):
        p=positions[number];v=drift_velocities[number];T=float(durations[number]);q=float(charges_C[number])
        current=starts[number].copy();desired=ends[number]
        tolerance=64*np.finfo(float).eps*max(T,np.finfo(float).tiny)
        events=[];aa=float(v[0]**2+v[1]**2);bb=float(p[0]*v[0])
        if aa>0:
            for k,rface in enumerate(mesh.r_edges_m[1:-1],1):
                disc=bb*bb-aa*(p[0]**2-rface**2)
                if disc<=0:
                    continue
                for numerator in (-bb-np.sqrt(disc),-bb+np.sqrt(disc)):
                    t=numerator/aa
                    if -tolerance<=t<=T+tolerance:
                        sign=1 if bb+aa*t>0 else -1
                        events.append((float(np.clip(t,0,T)),0,k,sign))
        delta=np.arctan2(v[1]*T,p[0]+v[0]*T)
        theta_end=p[1]+delta
        if v[1]!=0:
            low=int(np.floor(min(p[1],theta_end)/mesh.dtheta_rad))-1
            high=int(np.ceil(max(p[1],theta_end)/mesh.dtheta_rad))+1
            for k in range(low,high+1):
                angle=k*mesh.dtheta_rad-p[1]
                if not min(0.,delta)-1e-13<=angle<=max(0.,delta)+1e-13:
                    continue
                denominator=v[1]*np.cos(angle)-v[0]*np.sin(angle)
                if denominator==0:
                    continue
                t=p[0]*np.sin(angle)/denominator
                if -tolerance<=t<=T+tolerance:
                    events.append((float(np.clip(t,0,T)),1,k,1 if v[1]>0 else -1))
        if v[2]!=0:
            for k in range(1,mesh.nz):
                t=(k*mesh.dz_m-p[2])/v[2]
                if -tolerance<=t<=T+tolerance:
                    events.append((float(np.clip(t,0,T)),2,k,1 if v[2]>0 else -1))
        events.sort()
        last_on_axis={axis:index for index,(t,axis,k,sign) in enumerate(events)}
        for index,(t,axis,k,sign) in enumerate(events):
            # A face-start moving off the face by less than one ulp ends where it began: the
            # t=0 crossing is not real unless a later crossing on this axis returns it.
            if t<=tolerance and last_on_axis[axis]==index and desired[axis]==current[axis]:
                continue
            origin=k-1 if sign>0 else k
            destination=k if sign>0 else k-1
            if axis==1:
                origin%=mesh.ntheta;destination%=mesh.ntheta
            # A face-start belongs to the cell selected by floor(), and a
            # face-end remains in that same convention. No spurious t=0/T flow.
            if current[axis]!=origin:
                if t<=tolerance:
                    continue
                raise RuntimeError("NGP trajectory crossing order inconsistent with starting cell")
            if T-t<=tolerance and desired[axis]!=destination:
                continue
            ir,it,iz=current
            if axis==0:
                qr[k,it,iz]+=sign*q
            elif axis==1:
                qt[ir,(k-1)%mesh.ntheta,iz]+=sign*q
            else:
                qz[ir,it,k]+=sign*q
            current[axis]=destination
        if not np.array_equal(current,desired):
            # The analytic crossing roots and the drifted endpoint can disagree by roundoff when the endpoint
            # lies on a face: apply that one crossing (at t=T) if the endpoint is on the shared face.
            end=end_positions[number]
            for axis in range(3):
                if current[axis]==desired[axis]:
                    continue
                count=(mesh.nr,mesh.ntheta,mesh.nz)[axis]
                step=(desired[axis]-current[axis])%count if axis==1 else desired[axis]-current[axis]
                step=-1 if axis==1 and step==count-1 else step
                if step not in (1,-1):
                    raise RuntimeError("NGP trajectory face flux did not reach the accepted final cell")
                k=current[axis]+1 if step>0 else current[axis]
                if axis==0:
                    gap=abs(end[0]-mesh.r_edges_m[k]);size=mesh.dr_m
                elif axis==1:
                    angle=np.mod(end[1],2*np.pi);face=k*mesh.dtheta_rad
                    gap=min(abs(angle-face),abs(angle-face+2*np.pi),abs(angle-face-2*np.pi));size=mesh.dtheta_rad
                else:
                    gap=abs(end[2]-k*mesh.dz_m);size=mesh.dz_m
                if gap>1e-9*size:
                    raise RuntimeError("NGP trajectory face flux did not reach the accepted final cell")
                ir,it,iz=current
                if axis==0:qr[k,it,iz]+=step*q
                elif axis==1:qt[ir,(k-1)%mesh.ntheta,iz]+=step*q
                else:qz[ir,it,k]+=step*q
                current[axis]=desired[axis]
        if hit_mask[number]:
            ir,it,iz=current;side=boundary_codes[number]
            if side==0:qr[0,it,iz]-=q
            elif side==1:qr[-1,it,iz]+=q
            elif side==2:qz[ir,it,0]-=q
            elif side==3:qz[ir,it,-1]+=q
            else:raise RuntimeError("Unknown absorbed particle boundary")
    return qr,qt,qz


@dataclass
class BoundaryEvents:
    particle_indices: np.ndarray
    boundary_code: np.ndarray
    time_s: np.ndarray
    position_rtheta_z: np.ndarray
    velocity_rtheta_z_m_s: np.ndarray
    weights_atoms: np.ndarray
    charge_state: np.ndarray
    kinetic_energy_J: np.ndarray
    ionization_energy_J: np.ndarray
    incidence_cosine: np.ndarray

    def __len__(self):
        return len(self.weights_atoms)

    def summary(self):
        result={}
        for code,name in enumerate(BOUNDARY_NAMES):
            take=self.boundary_code==code
            result[name]={'macro_particles':int(np.count_nonzero(take)),
                'atoms':float(np.sum(self.weights_atoms[take])),
                'ion_atoms':float(np.sum(self.weights_atoms[take]*self.charge_state[take])),
                'mass_kg':XENON_MASS_KG*float(np.sum(self.weights_atoms[take])),
                'charge_C':QE*float(np.sum(self.weights_atoms[take]*self.charge_state[take])),
                'kinetic_energy_J':float(np.sum(self.kinetic_energy_J[take])),
                'ionization_energy_J':float(np.sum(self.ionization_energy_J[take])),
                'axial_momentum_kg_m_s':XENON_MASS_KG*float(np.sum(self.weights_atoms[take]*self.velocity_rtheta_z_m_s[take,2]))}
        return result


def push_open(particles,mesh,electric_rtheta_z_V_m,magnetic_rtheta_z_T,dt_s,*,max_cell_crossing=.5,field_basis='cylindrical'):
    """Boris half-kick/native drift/half-kick with absorbing first-hit events.

    No z wrapping or radial reflection occurs. Boundary time is found for the
    split orbit by bisection, reducing the force impulse to its time in-domain.
    Radial crossings include central-hole chords, not merely invalid endpoints.
    A nearest-cell field is sampled at each end; this spatial approximation
    requires refinement. Work is measured from actual kinetic-energy changes.
    """
    if not np.isfinite(dt_s) or dt_s<=0:
        raise ValueError("dt_s must be finite and positive")
    if not np.isfinite(max_cell_crossing) or not 0<max_cell_crossing<=1:
        raise ValueError("max_cell_crossing must lie in (0,1]")
    pos=particles.position_rtheta_z; vel=particles.velocity_rtheta_z_m_s
    cell_indices(mesh,pos)
    E=gather_cell_vector(mesh,electric_rtheta_z_V_m,pos,field_basis)
    B=gather_cell_vector(mesh,magnetic_rtheta_z_T,pos,field_basis)
    qm=particles.charge_state*QE/XENON_MASS_KG
    half=_boris(vel,E,B,qm,dt_s/2)
    transit=np.maximum.reduce((np.abs(half[:,0])*dt_s/mesh.dr_m,
        np.abs(half[:,1])*dt_s/(pos[:,0]*mesh.dtheta_rad),np.abs(half[:,2])*dt_s/mesh.dz_m)) if len(particles) else np.empty(0)
    if len(transit) and np.max(transit)>max_cell_crossing:
        raise ValueError("Heavy-particle transit exceeds max_cell_crossing; reduce dt")
    hit_time,side=_exit_times(mesh,pos,half)
    initial_exit,initial_side=_exit_times(mesh,pos,vel)
    immediate=initial_exit==0.
    hit=(hit_time<=dt_s)|immediate
    duration=np.full(len(particles),dt_s)
    side[immediate]=initial_side[immediate]
    duration[immediate]=0.;half[immediate]=vel[immediate]
    if np.any(hit&~immediate):
        idx=np.flatnonzero(hit&~immediate); low=np.zeros(len(idx)); high=np.full(len(idx),dt_s)
        for _ in range(52):
            mid=.5*(low+high)
            vh=_boris(vel[idx],E[idx],B[idx],qm[idx],mid/2)
            t,_=_exit_times(mesh,pos[idx],vh)
            crossed=t<=mid
            high=np.where(crossed,mid,high);low=np.where(crossed,low,mid)
        duration[idx]=high
        half[idx]=_boris(vel[idx],E[idx],B[idx],qm[idx],high/2)
        _,side[idx]=_exit_times(mesh,pos[idx],half[idx])
    end_pos,end_vel=_drift_many(pos,half,duration)
    # Snap only known boundary events to their exact surface, after root solve.
    end_pos[hit&(side==0),0]=mesh.r_inner_m
    end_pos[hit&(side==1),0]=mesh.r_outer_m
    end_pos[hit&(side==2),2]=0.
    end_pos[hit&(side==3),2]=mesh.length_m
    E_end=gather_cell_vector(mesh,electric_rtheta_z_V_m,end_pos,field_basis)
    B_end=gather_cell_vector(mesh,magnetic_rtheta_z_T,end_pos,field_basis)
    final_vel=_boris(end_vel,E_end,B_end,qm,duration/2)
    kinetic_before=.5*XENON_MASS_KG*particles.weights_atoms*np.sum(vel**2,axis=1)
    kinetic_after=.5*XENON_MASS_KG*particles.weights_atoms*np.sum(final_vel**2,axis=1)
    # Field work is defined as dKE, so kinetic_balance_residual_J checks only the particle/event
    # bookkeeping, not the push; tests_device/test_sweep2_gui_closure.py checks the work independently.
    work=kinetic_after-kinetic_before
    idx=np.flatnonzero(hit); normals=np.zeros((len(idx),3))
    for code,component,sign in [(0,0,-1),(1,0,1),(2,2,-1),(3,2,1)]:
        normals[side[idx]==code,component]=sign
    speed=np.linalg.norm(final_vel[idx],axis=1)
    cosine=np.divide(np.sum(final_vel[idx]*normals,axis=1),speed,out=np.zeros_like(speed),where=speed>0)
    events=BoundaryEvents(idx,side[idx],duration[idx],end_pos[idx].copy(),final_vel[idx].copy(),
        particles.weights_atoms[idx].copy(),particles.charge_state[idx].copy(),kinetic_after[idx],
        particles.weights_atoms[idx]*particles.charge_state[idx]*QE*IONIZATION_ENERGY_EV,np.clip(cosine,0,1))
    survivors=XenonParticles(end_pos[~hit],final_vel[~hit],particles.weights_atoms[~hit].copy(),particles.charge_state[~hit].copy())
    start_cells=cell_indices(mesh,pos)
    work_cells=np.bincount(start_cells,weights=work,minlength=int(np.prod(mesh.shape))).reshape(mesh.shape)
    stats={'field_work_J':float(np.sum(work)),'field_work_J_cells':work_cells,
        'max_cell_crossing':float(np.max(transit)) if len(transit) else 0.,
        'particle_number_residual':survivors.atoms+float(np.sum(events.weights_atoms))-particles.atoms,
        'kinetic_balance_residual_J':survivors.kinetic_energy_J+float(np.sum(events.kinetic_energy_J))-particles.kinetic_energy_J-float(np.sum(work)),
        'boundary_summary':events.summary()}
    qr,qt,qz=trajectory_charge_transfers(mesh,pos,half,duration,
        particles.weights_atoms*particles.charge_state*QE,end_pos,hit,side)
    initial_charge=np.bincount(start_cells,weights=particles.weights_atoms*particles.charge_state*QE,
                              minlength=int(np.prod(mesh.shape))).reshape(mesh.shape)
    final_charge=survivors.moments(mesh)['ion_atoms_cells']*QE
    divergence=qr[1:]-qr[:-1]+qt-np.roll(qt,1,axis=1)+qz[:,:,1:]-qz[:,:,:-1]
    continuity=final_charge-initial_charge+divergence
    stats.update(charge_transfer_r_C=qr,charge_transfer_theta_C=qt,charge_transfer_z_C=qz,
                 continuity_residual_C_cells=continuity,
                 max_continuity_residual_C=float(np.max(np.abs(continuity))))
    return survivors,events,stats


class XenonRates:
    """Pinned upstream Maxwellian rate tables; input is Te, not mean energy."""
    def __init__(self,path=None):
        self.metadata=json.loads(files('hallcyl').joinpath('data/xenon_rates.json').read_text()
                                 if path is None else __import__('pathlib').Path(path).read_text())
        self.tables={}
        for name,table in self.metadata['tables'].items():
            x=np.asarray(table['mean_energy_eV']);y=np.asarray(table['rate_coefficient_m3_s'])
            if len(x)<2 or np.any(np.diff(x)<=0) or np.any(y<0) or not np.all(np.isfinite(x+y)):
                raise ValueError("Invalid reaction table")
            if x[0]>0:
                x=np.r_[0.,x];y=np.r_[0.,y]
            self.tables[name]=(x,y)

    def rate(self,name,temperature_eV):
        Te=np.asarray(temperature_eV,dtype=float)
        if np.any(~np.isfinite(Te)) or np.any(Te<0):
            raise ValueError("Electron temperature must be nonnegative and finite")
        energy=1.5*Te
        x,y=self.tables[name]
        if np.any(energy>x[-1]):
            raise ValueError(f"{name} table ends at mean energy {x[-1]} eV (Te={x[-1]/1.5:g} eV); extrapolation is disabled")
        result=np.interp(energy,x,y)
        return float(result) if result.ndim==0 else result

    def evaluate(self,temperature_eV):
        return {'ionization_m3_s':self.rate('ionization',temperature_eV),
                'electron_neutral_m3_s':self.rate('elastic',temperature_eV),
                'excitation_m3_s':self.rate('excitation',temperature_eV),
                'ionization_energy_eV':IONIZATION_ENERGY_EV,'excitation_energy_eV':8.32}


def ionize(particles,mesh,electron_density_m3,temperature_eV,dt_s,rng,
           available_electron_energy_J_cells,*,rates=None,max_probability=.2,
           target_ion_weight_atoms=None):
    """Stochastic Xe -> Xe+ with affordable, paired electron source.

    The electron-fluid caller must subtract the returned energy and add the
    returned electron count (or enforce the same quasineutral ion count).
    Threshold loss becomes heavy ionization/internal energy, not vanished heat.
    An event's weight is capped at the cell's affordable atoms (with its probability raised by the same
    factor); events still exceeding the remaining local budget are rejected and reported.
    The energy budget must exclude any protected electron-energy floor.

    Optional scalar/cell target weight limits a newly converted ion to w<=W.
    Its event probability is (W/w)*P_physical, so E[ionized atoms]=W*P_physical
    before energy-budget rejection. An accepted partial event retains W-w as
    neutral and adds the ion w at the same position/velocity. One event per
    original neutral per substep is allowed; oversized probability raises.
    """
    if not np.isfinite(dt_s) or dt_s<=0 or not 0<max_probability<=1:
        raise ValueError("Positive dt and probability limit in (0,1] required")
    ne=np.asarray(electron_density_m3,dtype=float);Te=np.asarray(temperature_eV,dtype=float)
    available=np.asarray(available_electron_energy_J_cells,dtype=float)
    if any(a.shape!=mesh.shape for a in (ne,Te,available)) or any(np.any(~np.isfinite(a)) or np.any(a<0) for a in (ne,Te,available)):
        raise ValueError("Finite nonnegative electron cell density, Te and energy arrays required")
    rates=XenonRates() if rates is None else rates
    k=rates.rate('ionization',Te);prob=-np.expm1(-ne*k*dt_s)
    if np.max(prob)>max_probability:
        raise ValueError("Ionization probability exceeds resolution limit; reduce dt")
    result=particles.copy();cells=cell_indices(mesh,particles.position_rtheta_z)
    neutrals=np.flatnonzero(particles.charge_state==0)
    neutral_weights=particles.weights_atoms[neutrals]
    event_weights=neutral_weights.copy()
    target_policy='full_neutral_macro'
    if target_ion_weight_atoms is not None:
        target=np.asarray(target_ion_weight_atoms,dtype=float)
        if target.shape not in ((),mesh.shape) or np.any(~np.isfinite(target)) or np.any(target<=0):
            raise ValueError('Target ion weight must be a positive finite scalar or cell array')
        target_policy='scalar_target' if target.shape==() else 'cell_target'
        targets=np.broadcast_to(target,mesh.shape).ravel()[cells[neutrals]]
        event_weights=np.minimum(event_weights,targets)
        if np.any((event_weights<neutral_weights)&(neutral_weights-event_weights==neutral_weights)):
            raise ValueError('Target ion weight is too small to represent a neutral-weight decrement')
    # Energy-affordable event weight: an event costing more than the whole cell budget was always rejected,
    # which switched ionization off below n_e*Te ~ 1.8e16 eV/m^3 at the default weight. Shrink the event to
    # the budget (probability rises by the same factor, so E[ionized atoms] is unchanged), but never below
    # w_neutral*P/max_probability (keeps the scaled probability <= max_probability): past that the cell is truly energy-limited and the budget check rejects events.
    physical=prob.ravel()[cells[neutrals]]
    budget_atoms=available.ravel()[cells[neutrals]]/(QE*IONIZATION_ENERGY_EV)
    affordable=np.maximum(np.minimum(event_weights,budget_atoms),np.minimum(event_weights,neutral_weights*physical/max_probability))
    budget_capped=int(np.sum(affordable<event_weights))
    # A cap too small to decrement the neutral weight cannot be represented: such neutrals do not ionize.
    representable=(affordable>0)&((affordable==event_weights)|(neutral_weights-affordable<neutral_weights))
    event_weights=np.where(representable,affordable,event_weights)
    weight_ratio=neutral_weights/np.where(representable,event_weights,1.)
    event_probability=physical*weight_ratio*representable
    max_event_probability=float(np.max(event_probability)) if len(neutrals) else 0.
    if max_event_probability>max_probability:
        raise ValueError('Ionization event probability scaled for target ion weight exceeds resolution limit; reduce dt or increase target weight')
    proposed=neutrals[rng.random(len(neutrals))<event_probability]
    proposed=rng.permutation(proposed)
    converted_weight=np.zeros(len(particles));converted_weight[neutrals]=event_weights
    remaining=available.ravel().copy();created=np.zeros(int(np.prod(mesh.shape)));rejected=0
    accepted=0;partial=0;new_ions=[]
    for index in proposed:
        cell=cells[index];number=converted_weight[index]
        cost=number*QE*IONIZATION_ENERGY_EV
        if cost<=remaining[cell]*(1+4*np.finfo(float).eps):     # a budget-capped event costs the budget exactly
            cost=min(cost,remaining[cell])
            remaining[cell]-=cost;created[cell]+=number;accepted+=1
            if number==particles.weights_atoms[index]:
                result.charge_state[index]=1
            else:
                ion=particles.subset([index]);ion.weights_atoms[0]=number;ion.charge_state[0]=1
                new_ions.append(ion);result.weights_atoms[index]-=number;partial+=1
        else:
            rejected+=1
    if new_ions:
        result=XenonParticles.concatenate(result,*new_ions)
    counts=created.reshape(mesh.shape);loss=counts*QE*IONIZATION_ENERGY_EV
    ledger={'electron_source_atoms_cells':counts,'ion_source_atoms_cells':counts.copy(),
            'electron_energy_loss_J_cells':loss,'ionization_energy_gain_J_cells':loss.copy(),
            'ionized_atoms':float(np.sum(counts)),'accepted_macro_events':accepted,
            'partial_weight_macro_events':partial,'target_ion_weight_policy':target_policy,
            'proposed_macro_events':len(proposed),'energy_rejected_macro_events':rejected,'budget_capped_neutrals':budget_capped,
            'max_physical_probability':float(np.max(prob)),
            'max_event_probability':max_event_probability,
            'max_probability':max(float(np.max(prob)),max_event_probability),
            'max_neutral_to_event_weight_ratio':float(np.max(weight_ratio)) if len(neutrals) else 0.,
            'net_created_charge_C':result.charge_C-particles.charge_C-QE*float(np.sum(counts)),
            'atom_residual':result.atoms-particles.atoms,
            'heavy_kinetic_change_J':result.kinetic_energy_J-particles.kinetic_energy_J}
    return result,ledger


def charge_exchange_cross_section(relative_speed_m_s,*,outside='error'):
    """Miller fit as used by Allis et al.; E is neutral-rest LAB energy.

    sigma=(87.3-13.6 log10(0.5*m_Xe*g^2/e))*1e-20 m^2. Stated validity
    interval is 1..300 eV. outside='endpoint' is an explicit sensitivity model,
    not measured extrapolation. Zero relative speed gives zero collision rate.
    Returns sigma and a boolean out-of-range mask so callers can count it.
    """
    speed=np.asarray(relative_speed_m_s,dtype=float)
    if np.any(~np.isfinite(speed)) or np.any(speed<0) or outside not in ('error','endpoint'):
        raise ValueError("Require nonnegative finite speed and explicit range policy")
    energy=.5*XENON_MASS_KG*speed**2/QE
    outside_mask=(speed>0)&((energy<1)|(energy>300))
    if outside=='error' and np.any(outside_mask):
        raise ValueError("Xe charge-exchange fit requires LAB energy in [1,300] eV; select an explicit extension only for sensitivity")
    sigma=(87.3-13.6*np.log10(np.clip(energy,1,300)))*1e-20
    sigma=np.where(speed>0,sigma,0.)
    return sigma,outside_mask


def exchange_pair(particles,first,second,limit=None):
    """Resonant zero-angle CEX, splitting unequal macro weights exactly.

    Swapping charge labels preserves the particles' physical momenta and energy.
    Only equally weighted portions exchange charge. Remaining weight retains its
    original charge, position and velocity. Pairing must be spatially local.
    """
    if first==second or particles.charge_state[first]==particles.charge_state[second]:
        raise ValueError("CEX needs distinct neutral and singly charged partners")
    result=particles.copy();w=min(result.weights_atoms[first],result.weights_atoms[second]);extra=[]
    if limit is not None:w=min(w,float(limit))      # exchange at most this many atoms
    for index in (first,second):
        if result.weights_atoms[index]>w:
            portion=result.subset([index]);portion.weights_atoms[0]=w;portion.charge_state[0]=1-portion.charge_state[0]
            result.weights_atoms[index]-=w;extra.append(portion)
        else:
            result.charge_state[index]=1-result.charge_state[index]
    return XenonParticles.concatenate(result,*extra),w


def charge_exchange(particles,mesh,dt_s,rng,*,outside='endpoint',max_probability=.2):
    """Low-probability local MCC CEX with explicit unequal-weight splitting.

    One weighted neutral partner is sampled for each original ion. Collision
    optical depth is scaled by ion_weight/collided_weight; a partner's exchanged portion
    becomes an ion and its unexchanged remainder stays available. The resulting rare-event scheme is first-order
    in dt and must be refined; this is not a full no-time-counter DSMC solver.
    All particle collisions conserve weighted atoms, charge and kinetic energy.
    """
    if not np.isfinite(dt_s) or dt_s<=0 or not 0<max_probability<=1:
        raise ValueError("Positive dt and probability limit in (0,1] required")
    result=particles.copy();cells=cell_indices(mesh,particles.position_rtheta_z)
    ion_ids=rng.permutation(np.flatnonzero(particles.charge_state==1));neutral_ids=np.flatnonzero(particles.charge_state==0)
    groups={int(c):neutral_ids[cells[neutral_ids]==c] for c in np.unique(cells[neutral_ids])}
    events=0;atoms=0.;range_queries=0;max_p=0.;neutral_limited=0;portions_total=0
    for ion in ion_ids:
        cell=int(cells[ion]);partners=groups.get(cell)
        if partners is None or len(partners)==0:
            continue
        # Physical neutral density at the start of the substep (rates are explicit in dt).
        nn=float(np.sum(particles.weights_atoms[partners]))/mesh.volumes_m3.ravel()[cell]
        # The ion meets partner-sized portions: each portion of w atoms exchanges with the physical probability,
        # so E[exchanged] = w_ion*(1-exp(-tau)) for any weight ratio. (One partner per ion under-sampled heavy
        # ions: 0.92 of expected at w_ion/w_n = 10.) Partners keep their unexchanged remainder (exchange_pair
        # splits off only the exchanged part); after 256 portions the rest is one scaled event.
        left=float(particles.weights_atoms[ion]);portion=0
        while left>0:
            remaining=np.where(result.charge_state[partners]==0,result.weights_atoms[partners],0.)
            if not np.any(remaining>0):
                break
            neutral=int(rng.choice(partners,p=remaining/remaining.sum()))
            vn=_rotate_basis(particles.velocity_rtheta_z_m_s[neutral],particles.position_rtheta_z[neutral,1],particles.position_rtheta_z[ion,1])
            speed=float(np.linalg.norm(particles.velocity_rtheta_z_m_s[ion]-vn))
            sigma,outside_mask=charge_exchange_cross_section(speed,outside=outside)
            range_queries+=int(outside_mask)
            w=min(left,float(result.weights_atoms[neutral]))
            depth=nn*float(sigma)*speed*dt_s
            base=float(-np.expm1(-depth))
            if base>max_probability:
                raise ValueError("CEX probability exceeds resolution limit; reduce dt or macro-weight ratio")
            portion+=1
            if portion>=256 and left>w:
                # Remaining ion weight in one event exchanging w atoms with probability base*left/w, which keeps
                # E[exchanged] = base*left. Probabilities above 1 are clipped (counted as neutral_limited).
                p=base*left/w;covered=left
                if p>1:p=1.;neutral_limited+=1
            else:
                p=base;covered=w
            max_p=max(max_p,p)
            if rng.random()<p:
                result,number=exchange_pair(result,int(ion),neutral,limit=w)
                events+=1;atoms+=number
            left-=covered
        portions_total+=portion
    return result,{'macro_events':events,'exchanged_atoms':atoms,'range_extension_queries':range_queries,
        'range_policy':outside,'max_probability':max_p,'neutral_limited_events':neutral_limited,'portions':portions_total,
        'atom_residual':result.atoms-particles.atoms,'charge_residual_C':result.charge_C-particles.charge_C,
        'kinetic_residual_J':result.kinetic_energy_J-particles.kinetic_energy_J,
        'momentum_residual_reference_basis_kg_m_s':(result.momentum_reference_basis_kg_m_s-particles.momentum_reference_basis_kg_m_s).tolist()}


def elastic_scatter_pair(particles,first,second,unit_relative_direction):
    """Conservative equal-mass elastic collision primitive, equal weights only.

    The new relative direction is expressed in first particle's local basis.
    No unverified xenon differential cross section is assumed by this primitive.
    A caller must supply the collision selection/angular model explicitly.
    """
    if first==second or particles.weights_atoms[first]!=particles.weights_atoms[second]:
        raise ValueError("Elastic primitive requires distinct equal-weight particles")
    n=np.asarray(unit_relative_direction,dtype=float)
    if n.shape!=(3,) or not np.all(np.isfinite(n)) or not np.isclose(np.linalg.norm(n),1.,rtol=1e-12,atol=1e-12):
        raise ValueError("Scattering direction must be a unit vector")
    p=particles;out=p.copy()
    v1=p.velocity_rtheta_z_m_s[first]
    v2=_rotate_basis(p.velocity_rtheta_z_m_s[second],p.position_rtheta_z[second,1],p.position_rtheta_z[first,1])
    center=.5*(v1+v2);g=np.linalg.norm(v1-v2)
    out.velocity_rtheta_z_m_s[first]=center+.5*g*n
    out.velocity_rtheta_z_m_s[second]=_rotate_basis(center-.5*g*n,p.position_rtheta_z[first,1],p.position_rtheta_z[second,1])
    return out
