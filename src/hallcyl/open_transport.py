"""Full-angle cylindrical hybrid electron current and energy operators.

Only theta is periodic. Radial faces have specified total electrical current;
the axial anode/cathode potentials are Dirichlet. This is an inertialess,
quasineutral electron-fluid closure, not the full-Maxwell kinetic reference.
Physical cylindrical components, exact cell volumes and oriented face areas
are used throughout. The transport tensor includes the Hall (skew) part.
"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, gmres, spilu, spsolve
from .constants import QE, ME
from .mesh import CylindricalMesh


THETA_BASES = ('componentwise','rotated_v7')


class OpenCylindricalFaces:
    """Oriented +r/+theta/+z face topology and scalar derivative operators.

    ``theta_basis`` selects how cell vectors are carried to faces:
    'componentwise' (default since 2026-12-13) interpolates native cylindrical
    components; 'rotated_v7' reproduces the v0.5-v0.7 rigid rotation, kept only
    to reproduce archived results.
    """
    def __init__(self, mesh, *, theta_basis='componentwise'):
        if theta_basis not in THETA_BASES:
            raise ValueError('theta_basis must be one of '+', '.join(THETA_BASES))
        self.mesh = mesh
        self.theta_basis = theta_basis
        self.ncells = int(np.prod(mesh.shape))
        ids = np.arange(self.ncells).reshape(mesh.shape)
        left=[]; right=[]; axis=[]; area=[]; distance=[]; angles=[]; positions=[]
        self.slices={}; self.shapes={}
        for a, name in enumerate(('r','theta','z')):
            shape = ((mesh.nr+1,mesh.ntheta,mesh.nz) if a==0 else
                     mesh.shape if a==1 else (mesh.nr,mesh.ntheta,mesh.nz+1))
            start=len(left)
            for ijk in np.ndindex(shape):
                i,j,k=ijk
                if a==0:
                    l=-1 if i==0 else ids[i-1,j,k]
                    r=-1 if i==mesh.nr else ids[i,j,k]
                    ar=mesh.radial_face_areas_m2[i]
                    d=mesh.dr_m*(.5 if i in (0,mesh.nr) else 1)
                    th=mesh.theta_centers_rad[j]
                elif a==1:
                    l=ids[i,j,k];r=ids[i,(j+1)%mesh.ntheta,k]
                    ar=mesh.theta_face_area_m2
                    d=ar/mesh.theta_conductances_m[i]
                    th=mesh.theta_edges_rad[j+1]
                else:
                    l=-1 if k==0 else ids[i,j,k-1]
                    r=-1 if k==mesh.nz else ids[i,j,k]
                    ar=mesh.axial_face_areas_m2[i]
                    d=mesh.dz_m*(.5 if k in (0,mesh.nz) else 1)
                    th=mesh.theta_centers_rad[j]
                left.append(l);right.append(r);axis.append(a)
                area.append(ar);distance.append(d);angles.append(th)
                positions.append([mesh.r_edges_m[i] if a==0 else mesh.r_centers_m[i], th,
                                  mesh.z_edges_m[k] if a==2 else mesh.z_centers_m[k]])
            self.slices[name]=slice(start,len(left));self.shapes[name]=shape
        self.left=np.array(left);self.right=np.array(right);self.axis=np.array(axis)
        self.area=np.array(area);self.distance=np.array(distance);self.theta=np.array(angles)
        self.positions_rtheta_z=np.asarray(positions)
        self.nfaces=len(left)
        self.interior=(self.left>=0)&(self.right>=0)
        self.radial_boundary=(~self.interior)&(self.axis==0)
        self.anode=(self.axis==2)&(self.left<0)
        self.cathode=(self.axis==2)&(self.right<0)
        face=np.arange(self.nfaces)
        lvalid=self.left>=0;rvalid=self.right>=0
        self.incidence=sparse.coo_matrix((np.r_[np.ones(lvalid.sum()),-np.ones(rvalid.sum())],
            (np.r_[self.left[lvalid],self.right[rvalid]],np.r_[face[lvalid],face[rvalid]])),
            shape=(self.ncells,self.nfaces)).tocsr()
        # D phi + b gives physical normal gradients at faces. Radial boundary
        # electric derivatives are not prescribed: those are current boundaries.
        lv=lvalid&~self.radial_boundary;rv=rvalid&~self.radial_boundary
        self.D=sparse.coo_matrix((np.r_[-1/self.distance[lv],1/self.distance[rv]],
            (np.r_[face[lv],face[rv]],np.r_[self.left[lv],self.right[rv]])),
            shape=(self.nfaces,self.ncells)).tocsr()
        self.cell_average=[]
        for a in range(3):
            select=(self.axis==a)&~self.radial_boundary
            rows=np.r_[self.left[select&lvalid],self.right[select&rvalid]]
            cols=np.r_[face[select&lvalid],face[select&rvalid]]
            av=sparse.coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(self.ncells,self.nfaces)).tocsr()
            count=np.asarray(av.sum(axis=1)).ravel()
            self.cell_average.append(sparse.diags(1/np.maximum(count,1))@av)
        # Interpolate cell vectors in each face's own cylindrical basis.
        ctheta=mesh.centers_rtheta_z[...,1].ravel()
        self.P=[[None]*3 for _ in range(3)]
        for a in range(3):
            for b in range(3):
                rr=[];cc=[];vv=[]
                for side,valid in [(self.left,lvalid),(self.right,rvalid)]:
                    f=face[valid];c=side[valid]
                    delta=self.theta[f]-ctheta[c]
                    # Native cylindrical components are interpolated as smooth
                    # functions of theta (exact for axisymmetric fields).  The v7
                    # rigid rotation by delta shrank B_r, B_theta on theta faces by
                    # cos(dtheta/2) (8% at ntheta=8).  delta is the unused offset.
                    if self.theta_basis=='rotated_v7':
                        if a==b==2: v=np.ones(len(f))
                        elif a==b: v=np.cos(delta)
                        elif a==0 and b==1: v=np.sin(delta)
                        elif a==1 and b==0: v=-np.sin(delta)
                        else: continue
                    elif a==b: v=np.ones(len(f))
                    else: continue
                    v=v*np.where(self.interior[f],.5,1.)
                    rr.extend(f);cc.extend(c);vv.extend(v)
                self.P[a][b]=sparse.coo_matrix((vv,(rr,cc)),shape=(self.nfaces,self.ncells)).tocsr()
        self.reconstruct=[];self.grad_face=[]
        for a in range(3):
            op=sum((self.P[a][b]@self.cell_average[b] for b in range(3)),
                   sparse.csr_matrix((self.nfaces,self.nfaces)))
            transverse=sparse.diags((self.axis!=a).astype(float))
            normal=sparse.diags((self.axis==a).astype(float))
            op=transverse@op+normal
            self.reconstruct.append(op.tocsr())
            # A constant-potential terminal plane has zero tangential
            # potential derivative, including when the conductivity is tilted.
            mask=~((self.anode|self.cathode)&(a!=2))
            self.grad_face.append((sparse.diags(mask.astype(float))@op@self.D).tocsr())

    def flatten(self, arrays):
        if isinstance(arrays,dict):
            return np.concatenate([np.asarray(arrays[n]).reshape(-1) for n in ('r','theta','z')])
        a=np.asarray(arrays,dtype=float)
        if a.shape!=(self.nfaces,):raise ValueError('Face array shape mismatch')
        return a

    def split(self, values):
        a=np.asarray(values)
        return {n:a[s].reshape(self.shapes[n]) for n,s in self.slices.items()}

    def boundary_gradient(self, anode, cathode):
        b=np.zeros(self.nfaces)
        b[self.anode]=-anode/self.distance[self.anode]
        b[self.cathode]=cathode/self.distance[self.cathode]
        return b

    def scalar_faces(self, values):
        x=np.asarray(values).reshape(-1)
        out=np.zeros(self.nfaces)
        for index in (self.left,self.right):
            mask=index>=0
            out[mask]+=x[index[mask]]*np.where(self.interior[mask],.5,1.)
        return out

    def vector_faces(self, values):
        x=np.asarray(values).reshape(self.ncells,3)
        return np.stack([sum((self.P[a][b]@x[:,b] for b in range(3)),
                            np.zeros(self.nfaces)) for a in range(3)],axis=1)

    def cell_gradient(self, scalar, anode=None, cathode=None):
        # For pressure/temperature reconstruction use zero normal boundary slope
        # unless actual Dirichlet values are supplied.
        d=self.D@np.asarray(scalar).ravel()
        if anode is None:
            d[self.anode|self.cathode]=0
        else:d+=self.boundary_gradient(anode,cathode)
        return np.stack([op@d for op in self.cell_average],axis=1).reshape(self.mesh.shape+(3,))

    def tensor_faces(self, tensors):
        x=np.asarray(tensors).reshape(self.ncells,3,3)
        out=np.zeros((self.nfaces,3,3))
        ctheta=self.mesh.centers_rtheta_z[...,1].ravel()
        for indices in (self.left,self.right):
            valid=indices>=0; f=np.flatnonzero(valid);c=indices[valid]
            d=self.theta[f]-ctheta[c]
            R=np.zeros((len(f),3,3));R[:,0,0]=R[:,1,1]=np.cos(d)
            R[:,0,1]=np.sin(d);R[:,1,0]=-np.sin(d);R[:,2,2]=1
            rotated=R@x[c]@R.transpose(0,2,1)
            out[f]+=rotated*np.where(self.interior[f],.5,1.)[:,None,None]
        return out


class BoundaryConstrainedReconstruction:
    """Second-order constitutive gradients on the open cylindrical mesh.

    The topology's two-point ``D`` remains the incidence-compatible potential
    drop used by the electrical work ledger.  This class supplies a separate
    physical-gradient reconstruction.  In particular, an insulating radial
    face does not imply a zero radial electric field when the Hall tensor is
    tilted or pressure/ion current is present.
    """
    def __init__(self, faces):
        f=faces;m=f.mesh;self.faces=f
        ids=np.arange(f.ncells).reshape(m.shape)
        face=np.arange(f.nfaces)
        self.cell_average=[]
        for a in range(3):
            sel=f.axis==a
            rows=np.r_[f.left[sel&(f.left>=0)],f.right[sel&(f.right>=0)]]
            cols=np.r_[face[sel&(f.left>=0)],face[sel&(f.right>=0)]]
            av=sparse.coo_matrix((np.ones(len(rows)),(rows,cols)),
                shape=(f.ncells,f.nfaces)).tocsr()
            self.cell_average.append(sparse.diags(1/np.asarray(av.sum(axis=1)).ravel())@av)
        # Boundary state and transverse gradients are extrapolated to the
        # actual face from the first two centers, rather than sampled at the
        # adjacent center (which is only first order at an open boundary).
        rows=[];cols=[];vals=[]
        for side in (f.left,f.right):
            valid=(side>=0)&f.interior
            rows.extend(face[valid]);cols.extend(side[valid]);vals.extend(np.full(valid.sum(),.5))
        self.boundary_cells={}
        for fid in np.flatnonzero(~f.interior):
            a=int(f.axis[fid]);c=int(max(f.left[fid],f.right[fid]))
            ijk=list(np.unravel_index(c,m.shape));step=1 if f.left[fid]<0 else -1
            ijk[a]+=step;c2=int(ids[tuple(ijk)])
            self.boundary_cells[int(fid)]=(c,c2,step)
            rows.extend((fid,fid));cols.extend((c,c2));vals.extend((1.5,-.5))
        self.interpolate=sparse.coo_matrix((vals,(rows,cols)),shape=(f.nfaces,f.ncells)).tocsr()
        ctheta=m.centers_rtheta_z[...,1].ravel();self.P=[[None]*3 for _ in range(3)]
        entries=self.interpolate.tocoo();delta=f.theta[entries.row]-ctheta[entries.col]
        for a in range(3):
            for b in range(3):
                # Component-wise interpolation, as in the legacy builder above.
                if f.theta_basis=='rotated_v7':
                    if a==b==2:v=np.ones(len(delta))
                    elif a==b:v=np.cos(delta)
                    elif a==0 and b==1:v=np.sin(delta)
                    elif a==1 and b==0:v=-np.sin(delta)
                    else:v=np.zeros(len(delta))
                else:
                    v=np.ones(len(delta)) if a==b else np.zeros(len(delta))
                self.P[a][b]=sparse.coo_matrix((v*entries.data,(entries.row,entries.col)),
                    shape=entries.shape).tocsr()
        # Free scalar derivatives (ln n and Te have no imposed boundary values)
        # use one-sided quadratic polynomials; nr=2 degrades to a linear fit.
        free=f.D.tolil();potential=f.D.tolil()
        self.potential_boundary_coeff=np.zeros((f.nfaces,2))
        for fid,(c,c2,step) in self.boundary_cells.items():
            a=int(f.axis[fid]);h=m.dr_m if a==0 else m.dz_m
            count=m.shape[a]
            if count>=3:
                ijk=list(np.unravel_index(c,m.shape));ijk[a]+=2*step
                free.rows[fid]=[c,c2,int(ids[tuple(ijk)])]
                free.data[fid]=list(step*np.array([-2.,3.,-1.])/h)
            else:
                free.rows[fid]=[c,c2];free.data[fid]=list(step*np.array([-1.,1.])/h)
            if a==2:
                potential.rows[fid]=[c,c2]
                potential.data[fid]=list(step*np.array([3.,-1./3.])/h)
                self.potential_boundary_coeff[fid,0 if step==1 else 1]=-step*8./(3.*h)
        self.free_normal=free.tocsr();self.potential_normal=potential.tocsr()
        self.free_gradients,_=self.face_gradients(self.free_normal,np.zeros(f.nfaces))

    def scalar_faces(self, values, *, positive=False, nonnegative=False):
        f=self.faces;x=np.asarray(values,dtype=float).ravel()
        out=np.asarray(self.interpolate@x)
        boundary=~f.interior
        if positive:
            # Log extrapolation preserves positivity and remains second order
            # for a smooth positive field, without an arbitrary density floor.
            out[boundary]=np.exp((self.interpolate@np.log(x))[boundary])
        if nonnegative:
            invalid=boundary&(out<0.)
            if np.any(invalid):out[invalid]=f.scalar_faces(x)[invalid]
        return out

    def vector_faces(self, values):
        x=np.asarray(values).reshape(self.faces.ncells,3)
        return np.stack([sum((self.P[a][b]@x[:,b] for b in range(3)),
            np.zeros(self.faces.nfaces)) for a in range(3)],axis=1)

    def face_gradients(self, normal, offset, *, constant_electrodes=False):
        f=self.faces
        cell=[av@normal for av in self.cell_average]
        cell_offset=[av@offset for av in self.cell_average]
        operators=[];constants=[]
        for a in range(3):
            transverse=(f.axis!=a).astype(float)
            normal_mask=1.-transverse
            op=sum((self.P[a][b]@cell[b] for b in range(3)),
                sparse.csr_matrix((f.nfaces,f.ncells)))
            c=sum((self.P[a][b]@cell_offset[b] for b in range(3)),np.zeros(f.nfaces))
            op=sparse.diags(transverse)@op+sparse.diags(normal_mask)@normal
            c=transverse*c+normal_mask*offset
            if constant_electrodes and a!=2:
                keep=~(f.anode|f.cathode)
                op=sparse.diags(keep.astype(float))@op;c=c*keep
            operators.append(op.tocsr());constants.append(c)
        return operators,np.stack(constants,axis=1)

    def pressure_force(self, n, T):
        ln=np.log(np.asarray(n).ravel());temp=np.asarray(T).ravel()
        tf=self.scalar_faces(temp,nonnegative=True)
        return np.stack([op@ln for op in self.free_gradients],axis=1)*tf[:,None]+np.stack(
            [op@temp for op in self.free_gradients],axis=1)

    def constrained_potential(self, coeff, pressure, inductive, ion_face, radial, anode, cathode):
        """Eliminate radial normal derivatives using the *total* current BC.

        sigma_rr*d_r(phi) = sigma_r.(pressure + E_ind) + (Ji-Iwall)/A
                            - sigma_rtheta*d_theta(phi) - sigma_rz*d_z(phi).
        Tangential derivatives on the radial face are extrapolated from cell
        gradients.  They are independent of d_r(phi), so elimination is local.
        """
        f=self.faces;wall=f.radial_boundary
        base=self.potential_normal;offset=self.potential_boundary_coeff@np.array([anode,cathode])
        gradients,constant=self.face_gradients(base,offset,constant_electrodes=True)
        inv=np.zeros(f.nfaces);inv[wall]=1./coeff[wall,0]
        correction=-sum((sparse.diags(inv*coeff[:,a])@gradients[a] for a in (1,2)),
            sparse.csr_matrix(base.shape))
        normal=(base+correction).tocsr()
        rhs=np.einsum('ij,ij->i',coeff,pressure+inductive)+(ion_face-radial)/f.area
        offset=offset+inv*(rhs-coeff[:,1]*constant[:,1]-coeff[:,2]*constant[:,2])
        gradients,constant=self.face_gradients(normal,offset,constant_electrodes=True)
        return gradients,constant,normal,offset

    def cell_gradient(self, normal, offset, values):
        d=normal@np.asarray(values).ravel()+offset
        return np.stack([av@d for av in self.cell_average],axis=1).reshape(self.faces.mesh.shape+(3,))

    def wall_potential(self, potential, face_gradient):
        """Quadratic wall trace from two centers and the constrained derivative."""
        f=self.faces;phi=np.asarray(potential).ravel();out=np.zeros(f.nfaces)
        for fid,(c,c2,step) in self.boundary_cells.items():
            if f.radial_boundary[fid]:
                out[fid]=1.125*phi[c]-.125*phi[c2]-step*.375*f.mesh.dr_m*face_gradient[fid,0]
        return out


def electron_conductivity(ne_m3, collision_frequency_s_1, magnetic_rtheta_z_T):
    """Electron-current tensor, including + beta (b cross F) Hall response."""
    n=np.asarray(ne_m3,dtype=float);nu=np.asarray(collision_frequency_s_1,dtype=float)
    B=np.asarray(magnetic_rtheta_z_T,dtype=float)
    if B.shape!=n.shape+(3,) or np.any(n<=0) or np.any(nu<=0) or not np.all(np.isfinite(B)):
        raise ValueError('Positive electron closure density/frequency and finite B required')
    mag=np.linalg.norm(B,axis=-1);beta=QE*mag/(ME*nu)
    b=np.divide(B,mag[...,None],out=np.zeros_like(B),where=mag[...,None]>0)
    eye=np.broadcast_to(np.eye(3),n.shape+(3,3))
    par=b[..., :,None]*b[...,None,:]
    K=np.zeros_like(eye).copy()
    K[...,0,1]=-b[...,2];K[...,0,2]=b[...,1]
    K[...,1,0]=b[...,2];K[...,1,2]=-b[...,0]
    K[...,2,0]=-b[...,1];K[...,2,1]=b[...,0]
    tensor=par+(eye-par+beta[...,None,None]*K)/(1+beta[...,None,None]**2)
    return (n*QE**2/(ME*nu))[...,None,None]*tensor


@dataclass
class ElectronCurrentResult:
    potential_V: np.ndarray
    electric_rtheta_z_V_m: np.ndarray
    electron_current_rtheta_z_A_m2: np.ndarray
    total_face_current_A: dict
    electron_face_current_A: dict
    conductivity_S_m: np.ndarray
    face_conductivity_S_m: np.ndarray
    cell_electron_power_W: np.ndarray
    cell_ion_face_power_W: np.ndarray
    terminal_power_W: float
    anode_current_A: float
    cathode_current_A: float
    max_current_residual_A: float
    relative_current_residual: float
    metadata: dict


ELECTRON_CURRENT_OPERATOR_VERSION = 'cylindrical_hall_current_v5_discretization_v2_componentwise_theta'
BOUNDARY_CURRENT_OPERATOR_VERSION = 'cylindrical_hall_current_v7_boundary_constrained_v2_componentwise_theta'
CURRENT_RECONSTRUCTIONS = ('legacy','boundary_constrained','compatible_corner')
AZIMUTHAL_HALL_LIMIT = 2.5
LEGACY_OPERATOR_VERSIONS_V7 = {'legacy':'cylindrical_hall_current_v5_discretization_v1',
                               'boundary_constrained':'cylindrical_hall_current_v7_boundary_constrained_v1'}


@dataclass
class ElectronCurrentSystem:
    """Public assembled electrical problem and matching physical recovery data.

    ``matrix @ phi = rhs`` is the actual non-symmetric Hall-current system.
    Cell potentials are flattened in C order over ``(r, theta, z)``. The
    potential-to-current method is diagnostic: it does not accept a proposal.
    Arrays are snapshots copied by ``assemble``; do not mutate a system while
    solving or comparing starting guesses.
    """
    mesh: CylindricalMesh
    faces: OpenCylindricalFaces
    matrix: sparse.csc_matrix
    rhs: np.ndarray
    flux_operator: sparse.csr_matrix
    total_constant_A: np.ndarray
    ion_face_current_A: np.ndarray
    radial_total_current_A: np.ndarray
    ne_m3: np.ndarray
    temperature_eV: np.ndarray
    collision_frequency_s_1: np.ndarray
    B_T: np.ndarray
    ion_current_rtheta_z_A_m2: np.ndarray
    anode_V: float
    cathode_V: float
    conductivity_S_m: np.ndarray
    face_conductivity_S_m: np.ndarray
    boundary_gradient_V_m: np.ndarray
    inductive_face_V_m: np.ndarray
    imposed_inductive_E_V_m: object
    assembly_seconds: float
    operator_version: str = ELECTRON_CURRENT_OPERATOR_VERSION
    reconstruction: str = 'legacy'
    potential_gradient_operators: object = None
    potential_gradient_offset_V_m: object = None
    pressure_force_V_m: object = None
    normal_potential_operator: object = None
    normal_potential_offset_V_m: object = None
    reconstruction_diagnostics: object = None
    corner_data: object = None

    def _potential(self, potential_V):
        phi=np.asarray(potential_V,dtype=float)
        if phi.shape not in (self.mesh.shape,(self.faces.ncells,)):
            raise ValueError('Potential shape does not match assembled current system')
        if not np.all(np.isfinite(phi)):
            raise ValueError('Potential proposal must be finite')
        return phi.reshape(-1)

    def face_currents_from_potential(self, potential_V):
        """Return unaccepted diagnostic oriented total face currents, in A."""
        phi=self._potential(potential_V)
        return np.asarray(-self.flux_operator@phi+self.total_constant_A)

    def residual(self, potential_V):
        """Return the true, unpreconditioned residual of this discrete system."""
        phi=self._potential(potential_V)
        return np.asarray(self.matrix@phi-self.rhs)

    def face_potential_gradient(self, potential_V):
        """Actual constitutive gradient, including state-dependent wall BCs.

        ``faces.D`` is the potential-drop/work topology and is deliberately
        not substituted for this higher-order physical gradient diagnostic.
        """
        phi=self._potential(potential_V)
        return np.stack([op@phi for op in self.potential_gradient_operators],axis=1)+self.potential_gradient_offset_V_m


class HybridElectronCurrent:
    def __init__(self, mesh, *, reconstruction='legacy', compatible_options=None, theta_basis='componentwise'):
        if reconstruction not in CURRENT_RECONSTRUCTIONS:
            raise ValueError('reconstruction must be one of '+', '.join(CURRENT_RECONSTRUCTIONS))
        if theta_basis!='componentwise' and reconstruction=='compatible_corner':
            raise ValueError("compatible_corner always uses componentwise theta interpolation")
        self.mesh=mesh;self.faces=OpenCylindricalFaces(mesh,theta_basis=theta_basis);self.reconstruction=reconstruction
        self.boundary_reconstruction=(BoundaryConstrainedReconstruction(self.faces)
            if reconstruction=='boundary_constrained' else None)
        self.corner_reconstruction=None
        # Explicit, opt-in ILU factor cache for preconditioner='ilu_reuse'.
        self._ilu_cache=None
        if reconstruction=='compatible_corner':
            from .compatible_current import CompatibleCornerReconstruction
            self.corner_reconstruction=CompatibleCornerReconstruction(
                self.faces,BoundaryConstrainedReconstruction(self.faces),**dict(compatible_options or {}))
        elif compatible_options:
            raise ValueError('compatible_options apply only to the compatible_corner reconstruction')

    def assemble(self, ne_m3, temperature_eV, collision_frequency_s_1, B_T,
                 ion_current_rtheta_z_A_m2, anode_V, cathode_V=0., *,
                 ion_face_current_A=None, radial_total_current_A=None,
                 imposed_inductive_E_V_m=None):
        """Assemble the selected conservative full-Hall current discretization.

        Every starting-guess strategy sees this same physical operator. No
        reference potential or boundary current is supplied by a learned model.
        """
        started=perf_counter();f=self.faces
        n=np.array(ne_m3,dtype=float,copy=True)
        T=np.array(temperature_eV,dtype=float,copy=True)
        if n.shape!=self.mesh.shape or T.shape!=n.shape or np.any(T<0):
            raise ValueError('Invalid fluid cell arrays')
        nu=np.array(np.broadcast_to(collision_frequency_s_1,n.shape),dtype=float,copy=True)
        B=np.array(B_T,dtype=float,copy=True)
        Ji=np.array(ion_current_rtheta_z_A_m2,dtype=float,copy=True)
        if B.shape!=n.shape+(3,) or Ji.shape!=B.shape:
            raise ValueError('Current and magnetic vectors must use native cell shape')
        if not all(np.all(np.isfinite(x)) for x in (n,T,nu,B,Ji)):
            raise ValueError('Current-closure state must be finite')
        if not np.isfinite(anode_V) or not np.isfinite(cathode_V):
            raise ValueError('Electrode potentials must be finite')
        imposed=None
        if imposed_inductive_E_V_m is not None:
            imposed=np.array(imposed_inductive_E_V_m,dtype=float,copy=True)
            if imposed.shape!=B.shape or not np.all(np.isfinite(imposed)):
                raise ValueError('Imposed inductive field must be a finite native cell vector')
        sigma=electron_conductivity(n,nu,B)
        # Construct the tensor from physical state at the face. Averaging
        # already-built tensors retains artificial parallel leakage at reversal.
        bg=f.boundary_gradient(anode_V,cathode_V)
        reconstruction=self.boundary_reconstruction
        corner=self.corner_reconstruction
        state_faces=(f if reconstruction is None and corner is None else
                     reconstruction if corner is None else corner.boundary)
        ji=(state_faces.vector_faces(Ji)[np.arange(f.nfaces),f.axis]*f.area
            if ion_face_current_A is None else np.array(f.flatten(ion_face_current_A),dtype=float,copy=True))
        radial=np.zeros(f.nfaces) if radial_total_current_A is None else np.array(f.flatten(radial_total_current_A),dtype=float,copy=True)
        if ji.shape!=(f.nfaces,) or radial.shape!=(f.nfaces,) or not np.all(np.isfinite(ji)) or not np.all(np.isfinite(radial)):
            raise ValueError('Specified face currents must be finite and match the face topology')
        reconstruction_diagnostics={}
        if corner is None:
            # legacy / boundary_constrained produce accepted but unphysical fields (potential far outside the
            # electrode range, negative anode current) once the azimuthal Hall parameter couples r and z strongly:
            # onset beta_theta ~3 (boundary_constrained) and ~3.5 (legacy) in the 2026-12-13 review reproduction.
            beta_theta=float(np.max(QE*np.abs(B[...,1])/(ME*nu))) if B.size else 0.
            reconstruction_diagnostics['azimuthal_hall_parameter_max']=beta_theta
            if beta_theta>AZIMUTHAL_HALL_LIMIT:
                raise ValueError(f'Azimuthal Hall parameter {beta_theta:.3g} exceeds {AZIMUTHAL_HALL_LIMIT} for the '
                                 f'{self.reconstruction} reconstruction; use compatible_corner')
        if corner is not None:
            from .compatible_current import COMPATIBLE_CURRENT_OPERATOR_VERSION
            flux_operator,total_constant,data=corner.assemble(n,T,nu,B,ji,radial,anode_V,cathode_V,
                imposed,electron_conductivity)
            matrix=-(f.incidence@flux_operator).tocsc()
            rhs=np.asarray(-(f.incidence@total_constant)).reshape(-1)
            if not np.all(np.isfinite(matrix.data)) or not np.all(np.isfinite(rhs)):
                raise ValueError('Assembled electrical operator is nonfinite')
            gradients,gradient_bc=corner.face_gradient_operators(data)
            pressure=corner.face_vectors(data['P'])
            inductive=np.zeros((f.nfaces,3)) if imposed is None else corner.boundary.vector_faces(imposed)
            reconstruction_diagnostics['corner_count']=int(corner.ncorners)
            reconstruction_diagnostics['corner_hall_parameter_max']=float(np.max(data['beta']))
            return ElectronCurrentSystem(self.mesh,f,matrix,rhs,flux_operator,total_constant,ji,radial,
                n,T,nu,B,Ji,float(anode_V),float(cathode_V),sigma,data['face_sigma'],bg,inductive,imposed,
                perf_counter()-started,COMPATIBLE_CURRENT_OPERATOR_VERSION,self.reconstruction,gradients,
                gradient_bc,pressure,f.D,bg,reconstruction_diagnostics,data)
        if reconstruction is None:
            sf=electron_conductivity(f.scalar_faces(n),f.scalar_faces(nu),f.vector_faces(B))
            coeff=sf[np.arange(f.nfaces),f.axis,:]
            gradients=f.grad_face
            gradient_bc=np.stack([op@bg for op in f.reconstruct],axis=1)
            gradient_bc[f.anode|f.cathode,:2]=0.
            # Legacy pressure closure: zero terminal normal-pressure slope.
            ln_grad=f.D@np.log(n.ravel());T_grad=f.D@T.ravel()
            ln_grad[f.anode|f.cathode]=0;T_grad[f.anode|f.cathode]=0
            pressure=np.stack([op@ln_grad for op in f.reconstruct],axis=1)*f.scalar_faces(T)[:,None]
            pressure+=np.stack([op@T_grad for op in f.reconstruct],axis=1)
            inductive=np.zeros((f.nfaces,3)) if imposed is None else f.vector_faces(imposed)
            normal=f.D;normal_offset=bg
            version=(LEGACY_OPERATOR_VERSIONS_V7['legacy'] if f.theta_basis=='rotated_v7'
                     else ELECTRON_CURRENT_OPERATOR_VERSION)
        else:
            sf=electron_conductivity(reconstruction.scalar_faces(n,positive=True),
                reconstruction.scalar_faces(nu,positive=True),reconstruction.vector_faces(B))
            coeff=sf[np.arange(f.nfaces),f.axis,:]
            pressure=reconstruction.pressure_force(n,T)
            reconstruction_diagnostics['temperature_boundary_extrapolation_fallback_faces']=int(
                np.count_nonzero((reconstruction.interpolate@T.ravel()<0.)&~f.interior))
            inductive=np.zeros((f.nfaces,3)) if imposed is None else reconstruction.vector_faces(imposed)
            gradients,gradient_bc,normal,normal_offset=reconstruction.constrained_potential(
                coeff,pressure,inductive,ji,radial,anode_V,cathode_V)
            version=(LEGACY_OPERATOR_VERSIONS_V7['boundary_constrained'] if f.theta_basis=='rotated_v7'
                     else BOUNDARY_CURRENT_OPERATOR_VERSION)
        S=sum((sparse.diags(coeff[:,a])@gradients[a] for a in range(3)),
              sparse.csr_matrix((f.nfaces,f.ncells)))
        constant=np.einsum('ij,ij->i',coeff,pressure+inductive-gradient_bc)
        total_constant=constant*f.area+ji
        total_constant[f.radial_boundary]=radial[f.radial_boundary]
        active=(~f.radial_boundary).astype(float)
        flux_operator=(sparse.diags(f.area*active)@S).tocsr()
        matrix=-(f.incidence@flux_operator).tocsc()
        rhs=np.asarray(-(f.incidence@total_constant)).reshape(-1)
        if not np.all(np.isfinite(matrix.data)) or not np.all(np.isfinite(rhs)):
            raise ValueError('Assembled electrical operator is nonfinite')
        return ElectronCurrentSystem(self.mesh,f,matrix,rhs,flux_operator,total_constant,ji,radial,
            n,T,nu,B,Ji,float(anode_V),float(cathode_V),sigma,sf,bg,inductive,imposed,
            perf_counter()-started,version,self.reconstruction,gradients,gradient_bc,pressure,
            normal,normal_offset,reconstruction_diagnostics)

    def _validate_system(self, system):
        if (not isinstance(system,ElectronCurrentSystem) or system.mesh!=self.mesh or
                system.reconstruction!=self.reconstruction):
            raise ValueError('Assembled system does not belong to this cylindrical geometry')

    @staticmethod
    def _tolerances(rtol,atol):
        if not np.isfinite(rtol) or not np.isfinite(atol) or rtol<=0 or atol<0:
            raise ValueError('Require finite rtol>0 and atol>=0')

    def assess_candidate(self, system, potential_V, *, rtol=1e-10, atol=1e-14):
        """Assess an unaccepted field against the true residual and continuity.

        This verifies the discrete equations, not spatial accuracy or hardware
        calibration. It never uses a reference solution or oracle boundary flux.
        """
        self._validate_system(system);self._tolerances(rtol,atol)
        phi=system._potential(potential_V)
        residual=np.asarray(system.matrix@phi-system.rhs)
        total=system.face_currents_from_potential(phi)
        defect=np.asarray(system.faces.incidence@total)
        if not all(np.all(np.isfinite(x)) for x in (residual,total,defect)):
            raise ValueError('Candidate residual or current is nonfinite')
        abs_l2=float(np.linalg.norm(residual));rhs_l2=float(np.linalg.norm(system.rhs))
        # Normwise backward error: a backward-stable direct solve meets rtol*(|A||phi|+|b|) at any
        # conditioning; rtol*|b| alone became unattainable at high Hall parameter (cond(A)*eps > rtol).
        matrix_norm=float(np.sqrt(np.sum(np.abs(system.matrix.data)**2))) if system.matrix.nnz else 0.
        threshold=max(float(atol),float(rtol)*(matrix_norm*float(np.linalg.norm(phi))+rhs_l2))
        max_current=float(np.max(np.abs(defect)))
        # Roundoff floor (max conductance x max |electrode potential|): currents are differences of potentials of
        # this size, so an equipotential state at V=(100,100) has roundoff currents ~eps*scale even though the
        # physical current is zero. The floor is a roundoff allowance, not a physical current scale; the unfloored
        # terminal imbalance is reported alongside (terminal_imbalance_A, relative_terminal_imbalance_unfloored).
        op=system.flux_operator
        scale=(float(np.max(np.abs(op.data))) if op.nnz else 0.)*max(abs(system.anode_V),abs(system.cathode_V),1.)
        # 1e-6: above roundoff of equipotential states (~1e-15*scale) yet below physical currents, so
        # it does not dilute the gate relative to the current graph's max|I| normalization.
        current_reference=max(float(np.max(np.abs(total))),1e-6*scale,1e-30)
        relative_current=max_current/current_reference
        # Terminal balance: the summed cell defect is exactly the anode-cathode(-wall) imbalance that the
        # current graph and power ledgers rely on, so accept only what those consumers can accept.
        f=system.faces
        ia=float(np.sum(total[f.anode]));ic=float(np.sum(total[f.cathode]))
        # The summed defect adds the solve residual of every cell coherently, so it keeps the 1e-4
        # physical floor (v8c); only the local criterion uses the tighter floor matching the graph.
        terminal=abs(float(np.sum(defect)))/max(current_reference,1e-4*scale,abs(ia),abs(ic))
        return {'true_absolute_residual_l2':abs_l2,
                'true_relative_residual_l2':abs_l2/max(rhs_l2,1e-30),
                'relative_residual':abs_l2/max(rhs_l2,1e-30),
                'rhs_norm_l2':rhs_l2,'absolute_residual_acceptance':threshold,
                'max_current_residual_A':max_current,
                'relative_current_residual':relative_current,
                'relative_current_acceptance':1e-8,
                'relative_terminal_imbalance':terminal,
                'terminal_imbalance_A':abs(float(np.sum(defect))),
                'relative_terminal_imbalance_unfloored':abs(float(np.sum(defect)))/max(abs(ia),abs(ic),1e-300),
                'roundoff_current_floor_A':1e-4*scale,
                'accepted':bool(abs_l2<=threshold and relative_current<=1e-8 and terminal<=1e-8)}

    def recover_result(self, system, potential_V, *, linear_metadata=None,
                       rtol=1e-10, atol=1e-14):
        """Recover currents, fields and paired work only from an accepted field."""
        started=perf_counter();check=self.assess_candidate(system,potential_V,rtol=rtol,atol=atol)
        if not check['accepted']:
            raise RuntimeError('Electron potential failed true-residual or local-current acceptance')
        phi=system._potential(potential_V);f=system.faces
        n=system.ne_m3;T=system.temperature_eV
        sigma=system.conductivity_S_m;sf=system.face_conductivity_S_m
        ji=system.ion_face_current_A;bg=system.boundary_gradient_V_m
        inductive=system.inductive_face_V_m
        total=system.face_currents_from_potential(phi)
        electron=total-ji
        reconstruction=self.boundary_reconstruction
        corner=self.corner_reconstruction
        if corner is not None:
            Ec,Pc=corner.corner_fields(system.corner_data,phi)
            # Cell field = mean of the cell's corner fields; imposed induction
            # is already included in the corner field.
            E=corner.cell_vectors(Ec).reshape(self.mesh.shape+(3,))
            pc=corner.cell_vectors(Pc).reshape(self.mesh.shape+(3,))
        elif reconstruction is None:
            E=-f.cell_gradient(phi,system.anode_V,system.cathode_V)
            pc=f.cell_gradient(np.log(n))*T[...,None]+f.cell_gradient(T)
        else:
            E=-reconstruction.cell_gradient(system.normal_potential_operator,
                system.normal_potential_offset_V_m,phi)
            zero=np.zeros(f.nfaces)
            pc=reconstruction.cell_gradient(reconstruction.free_normal,zero,np.log(n))*T[...,None]
            pc+=reconstruction.cell_gradient(reconstruction.free_normal,zero,T)
        if system.imposed_inductive_E_V_m is not None and corner is None:E+=system.imposed_inductive_E_V_m
        je=np.einsum('...ij,...j->...i',sigma,E+pc)
        # Same accepted face currents, divergence and electrode potential drops.
        electrostatic_emf=-(f.D@phi+bg)*f.distance
        physical_gradient=system.face_potential_gradient(phi)
        radial_power=0.
        if reconstruction is not None:
            wall_potential=reconstruction.wall_potential(phi,physical_gradient)
            for indices,sign in ((f.right,1.),(f.left,-1.)):
                wall=f.radial_boundary&(indices>=0)
                electrostatic_emf[wall]=sign*(wall_potential[wall]-phi[indices[wall]])
                radial_power+=float(np.sum(sign*total[wall]*wall_potential[wall]))
        inductive_emf=inductive[np.arange(f.nfaces),f.axis]*f.distance
        emf=electrostatic_emf+inductive_emf
        power_e=electron*emf;power_i=ji*emf
        def cell_power(power):
            result=np.zeros(f.ncells)
            for index in (f.left,f.right):
                valid=index>=0
                np.add.at(result,index[valid],power[valid]*np.where(f.interior[valid],.5,1.))
            return result.reshape(self.mesh.shape)
        ia=float(np.sum(total[f.anode]));ic=float(np.sum(total[f.cathode]))
        terminal=system.anode_V*ia-system.cathode_V*ic
        linear={} if linear_metadata is None else dict(linear_metadata)
        linear.update(check)
        linear['recovery_seconds']=perf_counter()-started
        metadata={'model':'inertialess quasineutral electron fluid; full local magnetized conductivity tensor',
             'radial_electrical_bc':'specified total current', 'axial_bc':'anode/cathode potential',
             'theta':'full 2pi periodic', 'pressure':'isotropic Maxwellian; Te grad log n plus grad Te',
             'face_conductivity':'constitutive evaluation from interpolated density, collision frequency and rotated magnetic field',
             'face_electrical_work_W':float(np.sum(power_e+power_i)),
             'terminal_minus_face_work_W':terminal-float(np.sum(power_e+power_i)),
             'imposed_induction_work_W':float(np.dot(total,inductive_emf)),
             'terminal_plus_induction_minus_face_work_W':terminal+float(np.dot(total,inductive_emf))-float(np.sum(power_e+power_i)),
             'radial_port_electrical_power_W':radial_power,
             'terminal_plus_radial_plus_induction_minus_face_work_W':terminal+radial_power+float(np.dot(total,inductive_emf))-float(np.sum(power_e+power_i)),
             'radial_potential_work_omitted':bool(reconstruction is None and np.any(system.radial_total_current_A[f.radial_boundary]!=0)),
             'inductive_field_prescribed':system.imposed_inductive_E_V_m is not None,
             'operator_version':system.operator_version,'reconstruction':system.reconstruction,
             'pressure_boundary':('legacy zero terminal normal slopes' if reconstruction is None and corner is None else
                 'one-sided quadratic n/Te extrapolation; no resolved kinetic sheath'),
             'boundary_state':('adjacent cell state' if reconstruction is None and corner is None else
                 'mean of adjacent cells at corners (log mean for n and nu); one-sided face extrapolation for the compact part'
                 if corner is not None else
                 'linear physical-state extrapolation; logarithmic extrapolation for positive n and nu'),
             'force_and_work':('cell field from constitutive gradients; face work uses incidence-compatible potential drops; '
                 'particle gather/deposit work equivalence is a separate convergence requirement'),
             'reconstruction_diagnostics':dict(system.reconstruction_diagnostics or {}),
             'linear_solver':linear}
        coeff=sf[np.arange(f.nfaces),f.axis,:]
        constitutive=f.area*np.einsum('ij,ij->i',coeff,
            -physical_gradient+system.pressure_force_V_m+inductive)+ji
        if corner is None:
            metadata['max_radial_constitutive_current_defect_A']=float(np.max(np.abs(
                (constitutive-system.radial_total_current_A)[f.radial_boundary])))
            metadata['max_active_face_constitutive_current_defect_A']=float(np.max(np.abs(
                (constitutive-total)[~f.radial_boundary])))
        else:
            # The corner-flux current is not sigma_face . (face gradient), so
            # the face-local constitutive comparison does not apply; the
            # exact corner work identity is reported instead.
            metadata['max_radial_constitutive_current_defect_A']=None
            metadata['max_active_face_constitutive_current_defect_A']=None
        metadata['cell_constitutive_minus_face_electron_work_W']=float(
            np.sum(np.einsum('...i,...i->...',je,E)*self.mesh.volumes_m3)-np.sum(power_e))
        if corner is not None:
            metadata['compatible_work_audit']=corner.work_audit(system.corner_data,phi,electron,emf)
            metadata['force_and_work']=('corner gradient shared by anisotropic flux, force and local work; '
                'compact two-point isotropic perpendicular flux; cell field is the mean of its 8 corner fields')
        return ElectronCurrentResult(phi.reshape(n.shape),E,je,f.split(total),f.split(electron),sigma,sf,
            cell_power(power_e),cell_power(power_i),terminal,ia,ic,check['max_current_residual_A'],
            check['relative_current_residual'],metadata)

    def solve_assembled(self, system, initial_guess=None, *, linear_solver='direct',
                        rtol=1e-10, atol=1e-14, maxiter=200, restart=40,
                        preconditioner='jacobi', fallback_direct=True,
                        ilu_drop_tol=1e-4, ilu_fill_factor=10.,
                        ilu_reuse_max_age=50, ilu_reuse_iteration_ratio=2.):
        """Solve the actual Hall matrix, check it, then recover physical outputs.

        GMRES is used because the Hall operator is generally non-symmetric.
        ``maxiter`` counts restart cycles; ``iterations`` counts inner callbacks.
        Bad guesses, preconditioner/iteration exceptions and failed acceptance
        trigger a direct solve when enabled. A failed direct solve always raises.
        All reported timings exclude assembly (reported separately).

        ``preconditioner='ilu_reuse'`` (opt-in, v8) keeps the ILU factor of an
        earlier matrix on this solver object and uses it as the preconditioner
        for later, slowly changing matrices. Reuse is never silent: every solve
        records whether the factor was fresh or reused, its age, and why it was
        refreshed. Only the preconditioner is stale; the Krylov solve and the
        true-residual/current acceptance always use the current matrix, so a
        stale factor can cost iterations but cannot change the accepted answer.
        The factor is refreshed when the mesh/operator/ILU settings change,
        after ``ilu_reuse_max_age`` reuses, when GMRES with the stale factor
        fails (then the solve is retried with a fresh factor before any direct
        fallback), or for the next call when iterations exceed
        ``ilu_reuse_iteration_ratio`` times those of the last fresh factor.
        """
        self._validate_system(system);self._tolerances(rtol,atol)
        if linear_solver not in ('direct','gmres'):
            raise ValueError('linear_solver must be direct or gmres')
        if preconditioner not in ('none','jacobi','ilu','ilu_reuse'):
            raise ValueError('Unknown electrical preconditioner')
        if isinstance(ilu_reuse_max_age,(bool,np.bool_)) or not isinstance(ilu_reuse_max_age,(int,np.integer)) or ilu_reuse_max_age<0:
            raise ValueError('ilu_reuse_max_age must be a nonnegative integer')
        if not np.isfinite(ilu_reuse_iteration_ratio) or ilu_reuse_iteration_ratio<1:
            raise ValueError('ilu_reuse_iteration_ratio must be finite and >= 1')
        for name,value in [('maxiter',maxiter),('restart',restart)]:
            if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<1:
                raise ValueError(name+' must be a positive integer')
        if not np.isfinite(ilu_drop_tol) or ilu_drop_tol<0 or not np.isfinite(ilu_fill_factor) or ilu_fill_factor<1:
            raise ValueError('Invalid ILU settings')
        started=perf_counter();A=system.matrix;b=system.rhs
        record={'requested_solver':linear_solver,'accepted_solver':linear_solver,
            'preconditioner':preconditioner if linear_solver=='gmres' else 'none',
            'iterations':0,'matvec_count':0,'setup_seconds':0.,'solve_seconds':0.,
            'fallback_seconds':0.,'used_fallback':False,'fallback_reason':None,
            'initial_guess_supplied':initial_guess is not None,
            'initial_guess_used':False,'initial_guess_valid':None,
            'rtol':float(rtol),'atol':float(atol),'max_restart_cycles':int(maxiter),
            'restart_length':int(restart),'assembly_seconds':system.assembly_seconds,
            'operator_version':system.operator_version,'gmres_info':None,'ilu_reuse':None}
        def direct():
            tick=perf_counter()
            answer=spsolve(A,b)
            elapsed=perf_counter()-tick
            check=self.assess_candidate(system,answer,rtol=rtol,atol=atol)
            if not check['accepted']:
                raise RuntimeError('Direct electrical solve failed true-residual or current acceptance')
            return answer,elapsed
        if linear_solver=='direct':
            phi,record['solve_seconds']=direct()
        else:
            try:
                x0=None
                if initial_guess is not None:
                    try:x0=system._potential(initial_guess).copy()
                    except (TypeError,ValueError):
                        record['initial_guess_valid']=False
                        raise ValueError('Invalid initial potential proposal')
                    record['initial_guess_valid']=True;record['initial_guess_used']=True
                tick=perf_counter()
                def factor_ilu():
                    return spilu(A,drop_tol=ilu_drop_tol,fill_factor=ilu_fill_factor)
                def run_gmres(M,start=None,tol=None):
                    def matvec(x):
                        record['matvec_count']+=1
                        return A@x
                    counted=LinearOperator(A.shape,matvec=matvec,dtype=float)
                    count=[0]
                    def iteration(_):
                        count[0]+=1;record['iterations']+=1
                    tick=perf_counter()
                    # Restart cycles in chunks (a fresh gmres call from the current iterate is the next restart
                    # cycle), testing the true acceptance gate between chunks: the gate can pass long before the
                    # preconditioned l2 tolerance, which used to burn the whole budget and fall back to direct.
                    phi=x0 if start is None else start;cycles=0;info=1;best=np.inf;stalled=0;last_l2=np.inf
                    try:
                        while cycles<maxiter:
                            chunk=min(5,maxiter-cycles)
                            phi,info=gmres(counted,b,x0=phi,rtol=rtol if tol is None else tol,atol=atol,
                                maxiter=chunk,restart=restart,M=M,callback=iteration,callback_type='pr_norm')
                            cycles+=chunk;info=int(info)
                            if info<0 or info==0:break
                            check=self.assess_candidate(system,phi,rtol=rtol,atol=atol)
                            # Accept early only once the requested l2 tolerance has stopped being approached (true
                            # residual fell <10x over the chunk): a reachable rtol is still honoured.
                            l2=check['true_relative_residual_l2'];slow=l2>.1*last_l2;last_l2=l2
                            if check['accepted'] and slow:
                                info=0;record['gmres_accepted_before_tolerance']=True;break
                            # Stop once the gate's current residual stops improving (two chunks without halving).
                            progress=max(check['relative_current_residual'],check['relative_terminal_imbalance'])
                            stalled=0 if progress<.5*best else stalled+1;best=min(best,progress)
                            if stalled>=2:
                                record['gmres_stagnated']=True;break
                        if info>0:info=cycles
                    finally:record['solve_seconds']+=perf_counter()-tick
                    return phi,int(info),count[0]
                M=None;reuse=None
                tick=perf_counter()
                try:
                    if preconditioner=='jacobi':
                        diagonal=A.diagonal()
                        if np.any(diagonal==0) or not np.all(np.isfinite(diagonal)):
                            raise RuntimeError('Jacobi diagonal is zero or nonfinite')
                        inv_diagonal=1./diagonal
                        M=LinearOperator(A.shape,matvec=lambda x:inv_diagonal*x,dtype=float)
                    elif preconditioner=='ilu':
                        factor=factor_ilu()
                        M=LinearOperator(A.shape,matvec=factor.solve,dtype=float)
                    elif preconditioner=='ilu_reuse':
                        # No nnz: compatible-corner matrices prune exact-zero cancellations state by state, and a
                        # stale factor of any same-shape matrix is still a valid preconditioner.
                        key=(A.shape,system.operator_version,float(ilu_drop_tol),float(ilu_fill_factor))
                        cache=self._ilu_cache
                        reason=None
                        if cache is None:reason='no cached factor'
                        elif cache['key']!=key:reason='matrix shape/operator/ILU settings changed'
                        elif cache['age']>=ilu_reuse_max_age:reason='maximum reuse age reached'
                        elif cache['refresh_next']:reason=cache.get('refresh_reason','previous reuse exceeded the iteration ratio')
                        if reason is not None:
                            cache=self._ilu_cache={'key':key,'factor':factor_ilu(),'age':0,
                                'fresh_iterations':None,'refresh_next':False}
                        else:cache['age']+=1
                        reuse=record['ilu_reuse']={'factor':'fresh' if reason else 'reused',
                            'refresh_reason':reason,'age':cache['age'],
                            'fresh_reference_iterations':cache['fresh_iterations'],
                            'retried_with_fresh_factor':False}
                        M=LinearOperator(A.shape,matvec=cache['factor'].solve,dtype=float)
                finally:record['setup_seconds']=perf_counter()-tick
                def solve_checked(M):
                    phi,info,used=run_gmres(M);check=self.assess_candidate(system,phi,rtol=rtol,atol=atol)
                    tol=rtol
                    # GMRES met its l2 tolerance but not the local/terminal current gate (fixed at 1e-8,
                    # independent of rtol): continue from this iterate, tightening up to three times.
                    for _ in range(3):
                        if info!=0 or check['accepted'] or tol<=1e-15:break
                        tol=max(tol*1e-3,1e-15)
                        phi,info,more=run_gmres(M,start=phi,tol=tol);used+=more
                        check=self.assess_candidate(system,phi,rtol=rtol,atol=atol)
                        record['gmres_tightened_continuation']=True
                    return phi,info,used,check
                phi,info,used,check=solve_checked(M)
                if reuse is not None:
                    cache=self._ilu_cache
                    if reuse['factor']=='reused' and (info!=0 or not check['accepted']):
                        # Stale factor failed: refactor this matrix and retry before any direct fallback.
                        tick=perf_counter()
                        cache.update(factor=factor_ilu(),age=0,refresh_next=False)
                        record['setup_seconds']+=perf_counter()-tick
                        reuse.update(retried_with_fresh_factor=True,factor='fresh_after_stale_failure',age=0,
                                     stale_failure='gmres info='+str(info) if info!=0 else 'acceptance failed')
                        M=LinearOperator(A.shape,matvec=cache['factor'].solve,dtype=float)
                        phi,info,used,check=solve_checked(M)
                        cache['fresh_iterations']=used if info==0 and check['accepted'] else None
                        if cache['fresh_iterations'] is None:
                            cache.update(refresh_next=True,refresh_reason='fresh factor after stale failure did not converge')
                    elif reuse['factor']=='fresh':
                        if info==0 and check['accepted']:cache['fresh_iterations']=used
                        else:cache.update(refresh_next=True,refresh_reason='previous fresh factor did not converge')
                    elif cache['fresh_iterations'] is not None and used>ilu_reuse_iteration_ratio*max(cache['fresh_iterations'],1):
                        cache.update(refresh_next=True,refresh_reason='previous reuse exceeded the iteration ratio')
                    reuse['iterations']=used
                    reuse['refresh_scheduled']=bool(cache['refresh_next'])
                record['gmres_info']=int(info)
                if info!=0 or not check['accepted']:
                    raise RuntimeError('GMRES failed status or true-residual/current acceptance: info='+str(info))
            except Exception as error:
                if not fallback_direct:raise
                record['used_fallback']=True
                record['fallback_reason']=type(error).__name__+': '+str(error)
                record['accepted_solver']='direct'
                phi,record['fallback_seconds']=direct()
        result=self.recover_result(system,phi,linear_metadata=record,rtol=rtol,atol=atol)
        diagnostics=result.metadata['linear_solver']
        diagnostics['total_seconds']=perf_counter()-started
        diagnostics['elapsed_seconds']=diagnostics['total_seconds']
        diagnostics['fallback_used']=diagnostics['used_fallback']
        return result

    def clear_ilu_cache(self):
        """Drop any cached ILU factor (the next ilu_reuse solve factorizes afresh)."""
        self._ilu_cache=None

    def solve(self, ne_m3, temperature_eV, collision_frequency_s_1, B_T,
              ion_current_rtheta_z_A_m2, anode_V, cathode_V=0., *,
              ion_face_current_A=None, radial_total_current_A=None,
              imposed_inductive_E_V_m=None, initial_guess=None,
              linear_solver='direct',rtol=1e-10,atol=1e-14,maxiter=200,restart=40,
              preconditioner='jacobi',fallback_direct=True,
              ilu_drop_tol=1e-4,ilu_fill_factor=10.):
        """Backward-compatible physical solve; direct remains the default."""
        system=self.assemble(ne_m3,temperature_eV,collision_frequency_s_1,B_T,
            ion_current_rtheta_z_A_m2,anode_V,cathode_V,
            ion_face_current_A=ion_face_current_A,
            radial_total_current_A=radial_total_current_A,
            imposed_inductive_E_V_m=imposed_inductive_E_V_m)
        return self.solve_assembled(system,initial_guess,linear_solver=linear_solver,
            rtol=rtol,atol=atol,maxiter=maxiter,restart=restart,
            preconditioner=preconditioner,fallback_direct=fallback_direct,
            ilu_drop_tol=ilu_drop_tol,ilu_fill_factor=ilu_fill_factor)


@dataclass
class ElectronEnergyResult:
    energy_J_cells: np.ndarray
    temperature_eV: np.ndarray
    boundary_energy_J: dict
    source_energy_J: float
    reaction_loss_J: float
    residual_J: float
    metadata: dict


def advance_electron_energy(faces, energy_J_cells, ne_m3, old_temperature_eV,
                            current, dt_s, *, reaction_loss_J_cells=None,
                            boundary_temperature_eV=None, conduction_scale=1.,
                            electron_boundaries=None,
                            radial_energy_coefficient_W_eV=None,
                            radial_energy_constant_W=None):
    """Implicit upwind enthalpy + diagonal magnetized heat conduction.

    Source is the electron electric work from the compatible face ledger.
    Reaction energy is supplied explicitly by the actual reaction events.
    No temperature floor or clipping silently adds/removes thermal energy.

    ``electron_boundaries`` explicitly configures the two axial reservoirs.
    Omitting both boundary options retains the historical fixed 2 eV ends.
    The scalar ``boundary_temperature_eV`` is a legacy convenience; passing
    it together with an explicit policy is an error. A zero-conduction
    boundary still transports incoming/outgoing electron enthalpy.
    """
    from .electron_boundaries import (ElectronEnergyBoundaries,
        bind_electron_energy_boundaries,terminal_energy_ledger)
    f=faces;mesh=f.mesh;U=np.asarray(energy_J_cells).ravel();n=np.asarray(ne_m3).ravel()
    T0=np.asarray(old_temperature_eV).ravel()
    if (any(x.shape!=(f.ncells,) or not np.all(np.isfinite(x)) for x in (U,n,T0))
            or not np.isfinite(dt_s) or dt_s<=0 or np.any(n<=0) or np.any(U<0)
            or np.any(T0<0) or not np.isfinite(conduction_scale) or conduction_scale<0):
        raise ValueError('Invalid electron energy inputs')
    if electron_boundaries is not None and boundary_temperature_eV is not None:
        raise ValueError('Specify electron_boundaries or legacy boundary_temperature_eV, not both')
    legacy_temperature=None
    if electron_boundaries is None:
        legacy_temperature=2. if boundary_temperature_eV is None else boundary_temperature_eV
        electron_boundaries=ElectronEnergyBoundaries.legacy_fixed_temperature(legacy_temperature)
    bound=bind_electron_energy_boundaries(f,electron_boundaries)
    capacity=1.5*QE*n*mesh.volumes_m3.ravel()
    ie=f.flatten(current.electron_face_current_A)
    if not np.all(np.isfinite(ie)):
        raise ValueError('Electron face currents must be finite')
    if radial_energy_constant_W is not None and radial_energy_coefficient_W_eV is None:
        raise ValueError('A radial energy constant requires its wall energy coefficient')
    wall_coefficient=(None if radial_energy_coefficient_W_eV is None
                      else f.flatten(radial_energy_coefficient_W_eV))
    wall_constant=(np.zeros(f.nfaces) if radial_energy_constant_W is None
                   else f.flatten(radial_energy_constant_W))
    if (wall_coefficient is not None and (not np.all(np.isfinite(wall_coefficient))
            or np.any(wall_coefficient[f.radial_boundary]<0))
            or not np.all(np.isfinite(wall_constant))):
        raise ValueError('Invalid radial wall energy coefficients')
    # Positive flow coefficient transports thermal enthalpy toward +axis.
    flow=-2.5*ie
    rows=[];cols=[];vals=[];advective_boundary=np.zeros(f.nfaces)
    for face in range(f.nfaces):
        if f.radial_boundary[face] and wall_coefficient is not None:
            cell=max(f.left[face],f.right[face])
            sign=1. if f.right[face]<0 else -1.
            rows.append(face);cols.append(cell);vals.append(sign*wall_coefficient[face])
            advective_boundary[face]=sign*wall_constant[face]
            continue
        if flow[face]==0:continue
        up=f.left[face] if flow[face]>=0 else f.right[face]
        if up>=0:rows.append(face);cols.append(up);vals.append(flow[face])
        elif f.anode[face] or f.cathode[face]:
            advective_boundary[face]=flow[face]*bound.inflow_temperature_eV[face]
        elif legacy_temperature is not None:
            advective_boundary[face]=flow[face]*legacy_temperature
        else:
            raise ValueError('Radial electron inflow requires an explicit wall energy closure')
    adv=sparse.coo_matrix((vals,(rows,cols)),shape=(f.nfaces,f.ncells)).tocsr()
    # Diagonal normal conductivity gives a monotone diffusion operator. The
    # neglected off-diagonal thermal terms are an explicit model approximation.
    sigface=current.face_conductivity_S_m
    diag=sigface[np.arange(f.nfaces),f.axis,f.axis]
    kappa=conduction_scale*2.5*diag*f.scalar_faces(T0)*bound.conduction_multiplier
    diffusion=-sparse.diags(kappa*f.area)@f.D
    conductive_boundary=-kappa*f.area*bound.temperature_gradient_offset_eV_m
    boundary=advective_boundary+conductive_boundary
    flux_op=adv+diffusion
    loss=np.zeros(f.ncells) if reaction_loss_J_cells is None else np.asarray(reaction_loss_J_cells).ravel()
    if loss.shape!=(f.ncells,) or not np.all(np.isfinite(loss)) or np.any(loss<0):
        raise ValueError('Reaction losses must be finite nonnegative cell energies')
    source=current.cell_electron_power_W.ravel()*dt_s
    rhs=U+source-loss-dt_s*(f.incidence@boundary)
    matrix=(sparse.diags(capacity)+dt_s*f.incidence@flux_op).tocsc()
    T=spsolve(matrix,rhs)
    if not np.all(np.isfinite(T)) or np.min(T)<-1e-9:
        bad=int(np.nanargmin(np.where(np.isfinite(T),T,-np.inf)))
        ir,it,iz=np.unravel_index(bad,(f.mesh.nr,f.mesh.ntheta,f.mesh.nz)) if hasattr(f,'mesh') else (bad,0,0)
        # Explicit sources (Joule power, reaction losses) are not limited by the implicit transport; at the
        # density-conditioning floor the cell capacity is tiny, so one step of loss can exceed the stored energy.
        raise RuntimeError(f'Electron energy would be negative in cell (r,theta,z)=({ir},{it},{iz}): '
            f'T={T[bad]:.3g} eV, stored {U[bad]:.3g} J, Joule source {source[bad]:.3g} J, reaction loss {loss[bad]:.3g} J, '
            f'capacity {capacity[bad]:.3g} J/eV. Common cause: a cell at the electron density floor with explicit '
            'losses larger than its energy; reduce dt_s or raise the conditioning floor (a semi-implicit loss is not implemented).')
    # A negative value, even at roundoff, is not silently clipped.
    if np.min(T)<0:raise RuntimeError('Electron energy positivity lost at roundoff; refine solve')
    Un=capacity*T
    advective_flux=adv@T+advective_boundary
    conductive_flux=diffusion@T+conductive_boundary
    flux=advective_flux+conductive_flux
    outward=np.zeros(f.nfaces)
    outward[f.left<0]=-flux[f.left<0]
    outward[f.right<0]=flux[f.right<0]
    bdy={name:float(np.sum(outward[mask]))*dt_s for name,mask in
         [('anode',f.anode),('cathode',f.cathode),('radial',f.radial_boundary)]}
    residual=float(np.sum(Un-U)-np.sum(source)+np.sum(loss)+sum(bdy.values()))
    terminal_ledger=terminal_energy_ledger(f,advective_flux,conductive_flux,dt_s)
    return ElectronEnergyResult(Un.reshape(mesh.shape),T.reshape(mesh.shape),bdy,
        float(np.sum(source)),float(np.sum(loss)),residual,
        {'time_scheme':'backward Euler conservative finite volume',
         'advection':'first order implicit upwind electron enthalpy',
         'heat_flux':'diagonal normal part of 2.5 sigma_sym Te; off-diagonal heat transport omitted',
         'radial_sheath_energy_closure':radial_energy_coefficient_W_eV is not None,
         'floors_or_clipping':False,'boundary_temperature_eV':legacy_temperature,
         'electron_energy_boundaries':bound.metadata,
         'terminal_energy_ledger_J':terminal_ledger,
         'face_energy_outward_J':f.split(outward*dt_s)})
