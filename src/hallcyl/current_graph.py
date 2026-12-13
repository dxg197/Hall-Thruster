"""Closed current graph for a quasineutral native-cylindrical magnetic source.

The supplied conservative face currents are preserved. Interior branches pass
through cell centers and face centers; axial terminal branches connect to stated
collector planes and one external return conductor. This is an illustrative
spatial current distribution, not a reconstruction of actual electrodes or a
retarded electromagnetic/circuit model. Nonzero radial terminal currents need
an explicit wall collector and are rejected by this particular topology.
"""
from __future__ import annotations

import hashlib
import numpy as np
from scipy import sparse

from .material_magnetics import (NativeCurrentPath, FreeCurrentResult,
    magnetic_face_positions, stokes_source_faces, _regularized_native_current_integral)
from .windings import MU0


class ConservativeCurrentGraph:
    """Current-preserving native paths and explicit illustrative return routing.

    ``faces`` is an OpenCylindricalFaces instance. Positive face current follows
    +r/+theta/+z. All lengths are metres and currents are amperes. Geometry is
    fixed after construction, allowing optional linear-response caching. A
    uniform smoothing radius is numerical, not an exact conductor interior.
    """
    def __init__(self, faces, *, z_offset_m=0., return_radius_m=.08,
                 collector_clearance_m=.006, regularization_radius_m=.002,
                 quadrature_max_step_m=.00125, minimum_subdivisions=2,
                 closure_rtol=1e-8, maximum_cache_bytes=192*1024**2,
                 theta_symmetric_response=True):
        values=[z_offset_m,return_radius_m,collector_clearance_m,
                regularization_radius_m,quadrature_max_step_m,closure_rtol]
        if not np.all(np.isfinite(values)):
            raise ValueError('Current graph geometry and tolerances must be finite')
        if (return_radius_m<=faces.mesh.r_outer_m or collector_clearance_m<=0
                or regularization_radius_m<=0 or quadrature_max_step_m<=0
                or not 0<closure_rtol<1):
            raise ValueError('Require an exterior return radius and positive lengths/tolerance')
        if not isinstance(minimum_subdivisions,int) or minimum_subdivisions<2:
            raise ValueError('Require at least two quadrature nodes per native segment')
        if not isinstance(maximum_cache_bytes,int) or maximum_cache_bytes<0:
            raise ValueError('Cache byte limit must be a nonnegative integer')
        self.faces=faces; self.mesh=faces.mesh
        self.z_offset_m=float(z_offset_m); self.return_radius_m=float(return_radius_m)
        self.collector_clearance_m=float(collector_clearance_m)
        self.regularization_radius_m=float(regularization_radius_m)
        self.quadrature_max_step_m=float(quadrature_max_step_m)
        self.minimum_subdivisions=minimum_subdivisions; self.closure_rtol=float(closure_rtol)
        self.maximum_cache_bytes=maximum_cache_bytes; self._cache={}; self._cache_bytes=0
        centers=self.mesh.centers_rtheta_z.reshape(-1,3).copy(); centers[:,2]+=z_offset_m
        fpos=faces.positions_rtheta_z.copy(); fpos[:,2]+=z_offset_m
        za=z_offset_m-collector_clearance_m
        zc=z_offset_m+self.mesh.length_m+collector_clearance_m
        self.collector_z_m=(za,zc)
        paths=[]; face_indices=[]; starts=[]; ends=[]
        for face in np.flatnonzero(~faces.radial_boundary):
            left,right=faces.left[face],faces.right[face]
            p=fpos[face].copy()
            if left>=0 and right>=0:
                begin=centers[left].copy(); finish=centers[right].copy()
                if faces.axis[face]==1 and finish[1]<begin[1]:
                    finish[1]+=2*np.pi
                vertices=np.array([begin,p,finish])
                start,end=left,right
            elif faces.anode[face]:
                # A short, explicitly stated collector arc to theta=0.
                angle=(p[1]+np.pi)%(2*np.pi)-np.pi
                p[1]=angle; finish=centers[right].copy(); finish[1]=angle
                vertices=np.array([[return_radius_m,0.,za],[return_radius_m,angle,za],
                                   [return_radius_m,angle,p[2]],p,finish])
                start,end=faces.ncells,right
            elif faces.cathode[face]:
                angle=(p[1]+np.pi)%(2*np.pi)-np.pi
                p[1]=angle; begin=centers[left].copy(); begin[1]=angle
                vertices=np.array([begin,p,[return_radius_m,angle,p[2]],
                                   [return_radius_m,angle,zc],[return_radius_m,0.,zc]])
                start,end=left,faces.ncells+1
            else:
                raise ValueError('Unsupported current graph boundary')
            paths.append(NativeCurrentPath(vertices,regularization_radius_m,name=f'face_{face}'))
            face_indices.append(int(face)); starts.append(start); ends.append(end)
        paths.append(NativeCurrentPath([[return_radius_m,0.,zc],[return_radius_m,0.,za]],
                                      regularization_radius_m,name='external_return'))
        self.paths=tuple(paths); self.face_indices=np.asarray(face_indices,dtype=int)
        starts.append(faces.ncells+1); ends.append(faces.ncells)
        columns=np.arange(len(paths))
        self.incidence=sparse.coo_matrix((np.r_[np.ones(len(paths)),-np.ones(len(paths))],
             (np.r_[starts,ends],np.r_[columns,columns])),shape=(faces.ncells+2,len(paths))).tocsr()
        nodes=[];elements=[];source_path=[];offsets=[];count=0
        for index,path in enumerate(paths):
            offsets.append(count)
            for begin,finish in zip(path.vertices[:-1],path.vertices[1:]):
                delta=finish-begin
                if np.all(delta==0):
                    continue
                length_bound=np.sqrt(delta[0]**2+(max(begin[0],finish[0])*delta[1])**2+delta[2]**2)
                subdivisions=max(minimum_subdivisions,int(np.ceil(length_bound/quadrature_max_step_m)))
                fraction=(np.arange(subdivisions)+.5)/subdivisions
                positions=begin[None,:]+fraction[:,None]*delta[None,:]
                dl=np.broadcast_to(delta/subdivisions,(subdivisions,3)).copy()
                dl[:,1]*=positions[:,0]
                nodes.append(positions);elements.append(dl)
                source_path.extend([index]*subdivisions);count+=subdivisions
        self.source_positions=np.concatenate(nodes)
        self.line_elements_m=np.concatenate(elements)
        self.source_path=np.asarray(source_path,dtype=int)
        self.path_offsets=np.asarray(offsets,dtype=int)
        self.source_radii=np.full(count,regularization_radius_m)
        self.theta_symmetric_response=bool(theta_symmetric_response)
        self._orbits=self._find_theta_orbits() if self.theta_symmetric_response else None

    def _find_theta_orbits(self):
        """Group interior-face paths into exact theta-rotation orbits.

        Interior face path (axis, i, j, k) is the rotation of (axis, i, 0, k) by
        j*dtheta. Biot-Savart responses in native components depend only on
        the angle difference, so for a target grid with the same theta spacing
        the response is circulant in theta and can be built for one target
        column and applied by FFT. The quadrature is identical; only the
        evaluation order changes. Terminal collector arcs and the external
        return route to theta=0 and are kept as ordinary paths. Returns None
        (ordinary evaluation) if any orbit fails the exact geometric check.
        """
        f=self.faces;n=self.mesh.ntheta;dtheta=2*np.pi/n
        groups={}
        for p,face in enumerate(self.face_indices):
            if not f.interior[face]:continue
            a=int(f.axis[face]);name=('r','theta','z')[a]
            i,j,k=np.unravel_index(face-f.slices[name].start,f.shapes[name])
            groups.setdefault((a,i,k),{})[int(j)]=p
        if not groups:return None
        orbits=[]
        for key in sorted(groups):
            members=groups[key]
            if sorted(members)!=list(range(n)):return None
            orbits.append([members[j] for j in range(n)])
        orbits=np.asarray(orbits,dtype=int)
        counts=np.diff(np.r_[self.path_offsets,len(self.source_path)])
        for row in orbits:
            first=row[0];o0=self.path_offsets[first];c0=counts[first]
            base=self.source_positions[o0:o0+c0];dl0=self.line_elements_m[o0:o0+c0]
            for j,path in enumerate(row):
                o=self.path_offsets[path]
                if counts[path]!=c0:return None
                pos=self.source_positions[o:o+c0];dl=self.line_elements_m[o:o+c0]
                shift=np.angle(np.exp(1j*(pos[:,1]-base[:,1]-j*dtheta)))
                if (np.max(np.abs(pos[:,[0,2]]-base[:,[0,2]]))>1e-12 or np.max(np.abs(shift))>1e-9
                        or np.max(np.abs(dl-dl0))>1e-15):
                    return None
        other=np.setdiff1d(np.arange(len(self.paths)),orbits.ravel())
        return {'orbits':orbits,'other':other}

    def _response_for_paths(self,flat,paths,normal_component=None):
        """Response of flat targets [n,3] to the listed paths (same quadrature as _build_response)."""
        counts=np.diff(np.r_[self.path_offsets,len(self.source_path)])
        index=np.concatenate([np.arange(self.path_offsets[p],self.path_offsets[p]+counts[p]) for p in paths])
        offsets=np.r_[0,np.cumsum(counts[paths])[:-1]]
        source=self.source_positions[index];dl=self.line_elements_m[index]
        count=6 if normal_component is None else 1
        response=np.empty((len(flat),count,len(paths)))
        for first in range(0,len(flat),48):
            last=min(first+48,len(flat)); rr,tt,zz=flat[first:last].T
            angle=source[None,:,1]-tt[:,None];co=np.cos(angle);si=np.sin(angle)
            radial=rr[:,None]-source[None,:,0]*co
            angular=-source[None,:,0]*si;axial=zz[:,None]-source[None,:,2]
            distance2=radial*radial+angular*angular+axial*axial+self.regularization_radius_m**2
            fa=MU0/(4*np.pi)/np.sqrt(distance2);fb=fa/distance2
            jr=dl[None,:,0]*co-dl[None,:,1]*si
            jt=dl[None,:,0]*si+dl[None,:,1]*co
            jz=np.broadcast_to(dl[None,:,2],jr.shape)
            cross=(jt*axial-jz*angular,jz*radial-jr*axial,jr*angular-jt*radial)
            if normal_component is None:
                for component,term in enumerate(cross):
                    response[first:last,component,:]=np.add.reduceat(fb*term,offsets,axis=1)
                for component,term in enumerate((jr,jt,jz)):
                    response[first:last,component+3,:]=np.add.reduceat(fa*term,offsets,axis=1)
            elif normal_component<3:
                response[first:last,0,:]=np.add.reduceat(fb*cross[normal_component],offsets,axis=1)
            else:
                response[first:last,0,:]=np.add.reduceat(fa*(jr,jt,jz)[normal_component-3],offsets,axis=1)
        return response

    def _theta_target_layout(self,target):
        """Return True if target is [A, ntheta, B, 3] on a uniform theta grid with this mesh's spacing."""
        n=self.mesh.ntheta
        if target.ndim!=4 or target.shape[1]!=n:return False
        step=np.angle(np.exp(1j*(target[:,1:,:,1]-target[:,:-1,:,1]-2*np.pi/n)))
        same=np.max(np.abs(target[:,1:,:,[0,2]]-target[:,:1,:,[0,2]]),initial=0.) if n>1 else 0.
        return bool(np.max(np.abs(step),initial=0.)<1e-12 and same<1e-15)

    def _build_symmetric(self,target,normal_component):
        orbits=self._orbits['orbits'];other=self._orbits['other'];n=self.mesh.ntheta
        column=target[:,0].reshape(-1,3)
        r0=self._response_for_paths(column,orbits.ravel(),normal_component)
        r0=r0.reshape(len(column),r0.shape[1],orbits.shape[0],n)
        spectrum=np.conj(np.fft.rfft(r0,axis=-1))
        flat=target.reshape(-1,3)
        rest=self._response_for_paths(flat,other,normal_component) if len(other) else None
        return {'spectrum':spectrum,'other':rest,'shape':target.shape}

    def _apply_symmetric(self,response,branch):
        orbits=self._orbits['orbits'];other=self._orbits['other'];n=self.mesh.ntheta
        A,_,B,_=response['shape'];spectrum=response['spectrum']
        current=np.fft.rfft(branch[orbits],axis=-1)
        values=np.fft.irfft(np.einsum('tcok,ok->tck',spectrum,current),n=n,axis=-1)
        values=values.reshape(A,B,spectrum.shape[1],n).transpose(0,3,1,2)
        if response['other'] is not None:
            values=values+(response['other']@branch[other]).reshape(A,n,B,-1)
        return values

    def clear_cache(self):
        self._cache.clear(); self._cache_bytes=0

    @staticmethod
    def _entry_bytes(response):
        if isinstance(response,dict):
            return response['spectrum'].nbytes+(0 if response['other'] is None else response['other'].nbytes)
        return response.nbytes

    def _make_room(self,size):
        """Evict oldest responses until `size` fits (clearing everything made co-resident targets thrash)."""
        while self._cache and self._cache_bytes+size>self.maximum_cache_bytes:
            oldest=next(iter(self._cache))
            self._cache_bytes-=self._entry_bytes(self._cache.pop(oldest))

    def _currents(self, face_current_A):
        current=np.asarray(self.faces.flatten(face_current_A),dtype=float)
        if current.shape!=(self.faces.nfaces,) or not np.all(np.isfinite(current)):
            raise ValueError('Current graph requires one finite current per oriented face')
        if np.any(current[self.faces.radial_boundary]!=0):
            raise ValueError('Nonzero radial boundary current requires explicit wall return routing')
        reference=max(float(np.max(np.abs(current))),1e-300)
        cell_residual=np.asarray(self.faces.incidence@current)
        local=float(np.max(np.abs(cell_residual)))/reference
        ia=float(np.sum(current[self.faces.anode])); ic=float(np.sum(current[self.faces.cathode]))
        terminal=abs(ia-ic)/max(abs(ia),abs(ic),reference)
        if local>self.closure_rtol or terminal>self.closure_rtol:
            raise ValueError(f'Current graph requires conservative currents; local={local:g}, terminal={terminal:g}')
        branch=np.r_[current[self.face_indices],ic]
        residual=np.asarray(self.incidence@branch)
        graph_error=float(np.max(np.abs(residual)))/max(reference,abs(ia),abs(ic))
        if graph_error>self.closure_rtol:
            raise ValueError('Explicit return graph does not satisfy node current balance')
        metadata={
            'method':'native cylindrical conservative face-current graph with explicit collector/return paths',
            'external_current_return_path_included':True,
            'source_current_closure_relative':local,
            'terminal_current_closure_relative':terminal,
            'graph_node_current_closure_relative':graph_error,
            'maximum_node_current_residual_A':float(np.max(np.abs(residual))),
            'anode_current_A':ia,'cathode_current_A':ic,'external_return_current_A':ic,
            'net_outward_source_current_A':ic-ia,
            'preserves_supplied_face_currents':True,'current_projection_applied':False,
            'native_components_retained':['r','theta','z'],'azimuthal_averaging':False,
            'graph_branch_count':len(self.paths),'quadrature_node_count':len(self.source_positions),
            'regularization_radius_m':self.regularization_radius_m,
            'quadrature_max_step_m':self.quadrature_max_step_m,
            'minimum_subdivisions_per_segment':self.minimum_subdivisions,
            'collector_z_m':list(self.collector_z_m),'return_radius_m':self.return_radius_m,
            'return_theta_rad':0.,'routing_calibrated':False,
            'routing':'terminal-plane radial collectors, exterior-radius axial bus segments, shortest outer arcs to theta=0, one axial exterior return',
            'limitations':['Illustrative collector/lead routing is not actual device geometry.',
                'Core feedthroughs/insulated cutouts and material intersection checks require actual hardware geometry.',
                'Current graph filaments and smoothing require spatial, path-quadrature and radius convergence.',
                'Quasineutral instantaneous current closure; no charge-storage or displacement-current branch.',
                'No induction, retarded fields, lead voltage drops, cathode attachment or conductor heat in this source.',
                'Nonzero radial terminal current is rejected until a physical wall collector is specified.']}
        return branch,metadata

    def validate_currents(self, face_current_A):
        """Check cell, terminal and full graph KCL without changing currents."""
        return self._currents(face_current_A)[1]

    @staticmethod
    def _targets(targets):
        target=np.asarray(targets,dtype=float)
        if target.shape[-1:]!=(3,) or not np.all(np.isfinite(target)) or np.any(target[...,0]<0):
            raise ValueError('Magnetic targets require finite native positions with r>=0')
        return target

    def _build_response(self,target,normal_component=None):
        """Batched path quadrature; reduce contiguous source nodes to branches."""
        flat=target.reshape(-1,3); n=len(flat); npath=len(self.paths)
        count=6 if normal_component is None else 1
        response=np.empty((n,count,npath))
        source=self.source_positions; dl=self.line_elements_m
        for first in range(0,n,48):
            last=min(first+48,n); rr,tt,zz=flat[first:last].T
            angle=source[None,:,1]-tt[:,None];co=np.cos(angle);si=np.sin(angle)
            radial=rr[:,None]-source[None,:,0]*co
            angular=-source[None,:,0]*si;axial=zz[:,None]-source[None,:,2]
            distance2=radial*radial+angular*angular+axial*axial+self.regularization_radius_m**2
            fa=MU0/(4*np.pi)/np.sqrt(distance2);fb=fa/distance2
            jr=dl[None,:,0]*co-dl[None,:,1]*si
            jt=dl[None,:,0]*si+dl[None,:,1]*co
            jz=np.broadcast_to(dl[None,:,2],jr.shape)
            cross=(jt*axial-jz*angular,jz*radial-jr*axial,jr*angular-jt*radial)
            if normal_component is None:
                for component,term in enumerate(cross):
                    response[first:last,component,:]=np.add.reduceat(fb*term,self.path_offsets,axis=1)
                for component,term in enumerate((jr,jt,jz)):
                    response[first:last,component+3,:]=np.add.reduceat(fa*term,self.path_offsets,axis=1)
            elif normal_component<3:
                response[first:last,0,:]=np.add.reduceat(fb*cross[normal_component],self.path_offsets,axis=1)
            else:
                response[first:last,0,:]=np.add.reduceat(fa*(jr,jt,jz)[normal_component-3],self.path_offsets,axis=1)
        return response

    def _evaluate(self,branch,target,*,normal_component=None,cache_response=False):
        target=self._targets(target)
        if not cache_response or target.size==0:
            moments=self.line_elements_m*branch[self.source_path,None]
            b,a=_regularized_native_current_integral(self.source_positions,moments,self.source_radii,target)
            values=np.concatenate([b,a],axis=-1)
            return values if normal_component is None else values[...,normal_component,None]
        key=(target.shape,normal_component,hashlib.sha256(target.tobytes()).digest())
        if self._orbits is not None and self._theta_target_layout(target):
            key=('theta_circulant',)+key
            response=self._cache.get(key)
            if response is None:
                response=self._build_symmetric(target,normal_component)
                size=response['spectrum'].nbytes+(0 if response['other'] is None else response['other'].nbytes)
                if size>self.maximum_cache_bytes:
                    return self._apply_symmetric(response,branch)
                self._make_room(size)
                self._cache[key]=response;self._cache_bytes+=size
            return self._apply_symmetric(response,branch)
        response=self._cache.get(key)
        if response is None:
            needed=int(np.prod(target.shape[:-1]))*(6 if normal_component is None else 1)*len(self.paths)*8
            if needed>self.maximum_cache_bytes:
                return self._evaluate(branch,target,normal_component=normal_component,cache_response=False)
            self._make_room(needed)
            response=self._build_response(target,normal_component)
            self._cache[key]=response; self._cache_bytes+=response.nbytes
        values=response.reshape(-1,len(self.paths))@branch
        return values.reshape(target.shape[:-1]+(response.shape[1],))

    def field(self, face_current_A, targets=None, *, cache_response=False):
        branch,metadata=self._currents(face_current_A)
        if targets is None:
            targets=self.mesh.centers_rtheta_z.copy(); targets[...,2]+=self.z_offset_m
        values=self._evaluate(branch,targets,cache_response=cache_response)
        metadata['response_cache_bytes']=self._cache_bytes
        metadata['response_cache_requested']=bool(cache_response)
        return FreeCurrentResult(values[...,:3],values[...,3:],metadata)

    def field_with_faces(self, face_current_A, target_mesh, *, cache_response=True):
        """Cell B/A and exact face-average normal source B on every target-mesh face.

        Face values are Stokes circulations of A on the primal edges
        (``stokes_source_faces``), so they are face averages of B = curl A
        and solenoidal to roundoff. The cached response stores six cell
        quantities and one tangential A component per edge quadrature node.
        No source current is averaged in theta or projected.
        """
        branch,metadata=self._currents(face_current_A)
        values=self._evaluate(branch,target_mesh.centers_rtheta_z,cache_response=cache_response)
        normal=stokes_source_faces(target_mesh,lambda p,axis:self._evaluate(
            branch,p,normal_component=3+axis,cache_response=cache_response)[...,0])
        metadata['response_cache_bytes']=self._cache_bytes
        metadata['response_cache_requested']=bool(cache_response)
        return FreeCurrentResult(values[...,:3],values[...,3:],metadata),normal


def illustrative_conservative_currents(faces, terminal_current_A=5., hall_loop_current_A=.3):
    """Uncalibrated KCL fixture with axial, radial and nonaxisymmetric angular J."""
    m=faces.mesh;out={name:np.zeros(shape) for name,shape in faces.shapes.items()}
    weights=(1+.2*np.cos(m.theta_centers_rad))[None,:]*m.axial_face_areas_m2[:,None]
    weights/=np.sum(weights)
    out['z'][:]=terminal_current_A*weights[...,None]
    out['theta'][:]=hall_loop_current_A
    # A local r-theta circulation varies theta and requires both components.
    amplitude=hall_loop_current_A*.4;k=m.nz//2
    out['r'][1,0,k]+=amplitude;out['theta'][1,0,k]+=amplitude
    out['r'][1,1,k]-=amplitude;out['theta'][0,0,k]-=amplitude
    return out


def run_current_graph_verification(output_directory):
    """Reproduce KCL, performance and fixed-smoothing quadrature diagnostics."""
    import json,time,platform
    from pathlib import Path
    from .mesh import CylindricalMesh
    from .open_transport import OpenCylindricalFaces
    output=Path(output_directory);output.mkdir(parents=True,exist_ok=True)
    mesh=CylindricalMesh(3,8,8,.03,.05,.03)
    faces=OpenCylindricalFaces(mesh)
    target=CylindricalMesh(16,8,20,.005,.085,.08)
    currents=illustrative_conservative_currents(faces)
    graph=ConservativeCurrentGraph(faces,z_offset_m=.02)
    start=time.perf_counter();field,normal=graph.field_with_faces(currents,target)
    cold=time.perf_counter()-start
    start=time.perf_counter();repeat,_=graph.field_with_faces(currents,target)
    warm=time.perf_counter()-start
    points=np.array([[.04,0,.035],[.04,.8,.035],[.079,0,.035],
                     [.08,.4,.014],[.034,.4,.022],[.02,1.4,.056]])
    study=[];fields=[]
    for step in [.005,.0025,.00125,.000625,.0003125]:
        candidate=ConservativeCurrentGraph(faces,z_offset_m=.02,quadrature_max_step_m=step)
        b=candidate.field(currents,points).magnetic_rtheta_z_T;fields.append(b)
        study.append({'maximum_step_m':step,'source_node_count':len(candidate.source_positions),
                      'B_rtheta_z_T':b.tolist()})
    reference=fields[-1]
    for row,b in zip(study,fields):
        row['relative_sample_L2_difference_from_finest']=float(np.linalg.norm(b-reference)/np.linalg.norm(reference))
    result={'benchmark':'synthetic conservative-current topology and fixed-smoothing quadrature',
        'calibrated':False,'source_mesh':list(mesh.shape),'target_mesh':list(target.shape),
        'cold_seconds':cold,'warm_seconds':warm,'cache_bytes':graph._cache_bytes,
        'repeat_bitwise_equal':bool(np.array_equal(field.magnetic_rtheta_z_T,repeat.magnetic_rtheta_z_T)),
        'maximum_target_B_T':float(np.max(np.linalg.norm(field.magnetic_rtheta_z_T,axis=-1))),
        'metadata':field.metadata,'quadrature_sample_positions_rtheta_z':points.tolist(),
        'quadrature_study':study,'python':platform.python_version(),'numpy':np.__version__,
        'module_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'limitations':'Quadrature convergence at fixed graph and fixed smoothing does not establish current-distribution, smoothing-radius or device convergence.'}
    (output/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(output/'source_fields.npz',B_rtheta_z_T=field.magnetic_rtheta_z_T,
        A_rtheta_z_T_m=field.vector_potential_rtheta_z_T_m,
        **{f'normal_B_{key}_T':value for key,value in normal.items()})
    return result


if __name__=='__main__':
    import argparse,json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='data/magnetic_current_graph_verification')
    args=parser.parse_args()
    print(json.dumps(run_current_graph_verification(args.output),indent=2))
