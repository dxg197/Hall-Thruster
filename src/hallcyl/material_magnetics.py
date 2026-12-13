"""Native cylindrical magnetostatics with reversible nonlinear material response.

H = H_free - grad(psi), B = mu(|H|, T) H and div(B) = 0 are solved together.
Theta is periodic; the correction potential is zero at finite radial and axial
exterior boundaries. Those boundaries require an exterior-domain study.

This module is a magnetostatic component, NOT an electromagnetic/Darwin time
integrator. It does not supply induction, hysteresis, eddy currents or a coupled
electrical/thermal energy theorem. The v4 Maxwell reference retains those
implemented induction and reciprocal-port checks independently.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve, factorized

from .mesh import CylindricalMesh
from .windings import MU0, CircularWinding, fields_from_currents


@dataclass(frozen=True)
class SaturatingMaterial:
    """Explicitly synthetic, reversible isotropic B(H,T) verification law.

    B = mu0*H + J_s(T)*tanh(H/H0). Saturation concerns polarization J_s;
    high-field differential permeability tends to mu0, not zero. No coercivity,
    remanence, hysteresis or eddy-current losses are represented.
    """
    relative_permeability_initial: float = 100.0
    saturation_polarization_T: float = 1.5
    reference_temperature_K: float = 293.15
    saturation_temperature_coefficient_per_K: float = -0.001
    minimum_temperature_K: float = 200.0
    maximum_temperature_K: float = 700.0
    name: str = "synthetic_reversible_saturating_fixture"
    calibrated: bool = field(default=False, init=False)

    def __post_init__(self):
        values = [self.relative_permeability_initial, self.saturation_polarization_T,
                  self.reference_temperature_K, self.saturation_temperature_coefficient_per_K,
                  self.minimum_temperature_K, self.maximum_temperature_K]
        if not np.all(np.isfinite(values)) or self.relative_permeability_initial <= 1 or self.saturation_polarization_T <= 0:
            raise ValueError("Synthetic material requires finite mu_r>1 and positive saturation polarization")
        if not 0 < self.minimum_temperature_K <= self.reference_temperature_K <= self.maximum_temperature_K:
            raise ValueError("Invalid temperature range")
        self._saturation(np.array([self.minimum_temperature_K, self.maximum_temperature_K]))

    @property
    def H_scale_A_m(self):
        return self.saturation_polarization_T/(MU0*(self.relative_permeability_initial-1))

    def _saturation(self, temperature_K):
        t = np.asarray(temperature_K, dtype=float)
        if np.any(~np.isfinite(t)) or np.any(t < self.minimum_temperature_K) or np.any(t > self.maximum_temperature_K):
            raise ValueError("Temperature is outside the declared synthetic material range")
        js = self.saturation_polarization_T*(1+self.saturation_temperature_coefficient_per_K*(t-self.reference_temperature_K))
        if np.any(js <= 0):
            raise ValueError("Synthetic saturation law became nonpositive")
        return js

    def B_magnitude_T(self, H_A_m, temperature_K=293.15):
        h = _nonnegative(H_A_m, "H magnitude")
        return MU0*h + self._saturation(temperature_K)*np.tanh(h/self.H_scale_A_m)

    def permeability_H_m(self, H_A_m, temperature_K=293.15):
        h = _nonnegative(H_A_m, "H magnitude")
        x = h/self.H_scale_A_m
        ratio = np.ones_like(x)
        np.divide(np.tanh(x), x, out=ratio, where=x != 0)
        return MU0 + self._saturation(temperature_K)/self.H_scale_A_m*ratio

    def differential_permeability_H_m(self, H_A_m, temperature_K=293.15):
        h = _nonnegative(H_A_m, "H magnitude")
        tanh = np.tanh(h/self.H_scale_A_m)
        return MU0+self._saturation(temperature_K)/self.H_scale_A_m*(1-tanh*tanh)

    def energy_density_J_m3(self, H_A_m, temperature_K=293.15):
        """Stored reversible magnetic energy integral H dB, at fixed T."""
        h = _nonnegative(H_A_m, "H magnitude")
        x = h/self.H_scale_A_m
        logcosh = np.logaddexp(x, -x)-np.log(2.0)
        reversible=x*np.tanh(x)-logcosh
        # Avoid subtracting nearly equal log(2) terms for weak fields.
        reversible=np.where(np.abs(x)<1e-3,x*x*(0.5-0.25*x*x+x**4/9),reversible)
        return 0.5*MU0*h*h+self._saturation(temperature_K)*self.H_scale_A_m*reversible

    def provenance(self):
        return {"name": self.name, "calibrated": False, "source": "Analytic numerical fixture; not measured iron data",
                "law": "B=mu0 H+Js(T)tanh(H/H0)", "temperature_range_K": [self.minimum_temperature_K,self.maximum_temperature_K],
                "hysteresis": False, "eddy_currents": False}


class TabulatedBHMaterial:
    """Monotone reversible B-H curves with explicit temperature/data provenance.

    Interpolation is linear in H and temperature. Beyond the last H point,
    dB/dH=mu0 (fixed saturated polarization). Temperature extrapolation is
    forbidden. A single-temperature table is valid only at that temperature.
    The caller supplies justified measured or modeled data; none are invented.
    """
    def __init__(self, H_A_m, B_T, temperatures_K, *, source, name="tabulated_material", calibrated=False):
        self.H_A_m = np.asarray(H_A_m, dtype=float)
        self.temperatures_K = np.atleast_1d(np.asarray(temperatures_K, dtype=float))
        self.B_T = np.asarray(B_T, dtype=float)
        if self.B_T.ndim == 1:
            self.B_T = self.B_T[None, :]
        if self.H_A_m.ndim != 1 or self.H_A_m.size < 2 or self.H_A_m[0] != 0 or np.any(np.diff(self.H_A_m) <= 0):
            raise ValueError("H table must start at zero and increase strictly")
        if self.temperatures_K.ndim != 1 or np.any(self.temperatures_K <= 0) or np.any(np.diff(self.temperatures_K) <= 0):
            raise ValueError("Temperatures must be positive and increase strictly")
        if self.B_T.shape != (len(self.temperatures_K),len(self.H_A_m)):
            raise ValueError("B table must have shape (temperature_count, H_count)")
        if not all(np.all(np.isfinite(a)) for a in [self.H_A_m,self.B_T,self.temperatures_K]):
            raise ValueError("Material data must be finite")
        if np.any(self.B_T[:,0] != 0) or np.any(np.diff(self.B_T, axis=1) <= 0):
            raise ValueError("Reversible B table must start at zero and increase strictly")
        if np.any(self.B_T < MU0*self.H_A_m[None,:]*(1-1e-10)):
            raise ValueError("This ferromagnetic table model requires B>=mu0*H")
        # Each segment must also have differential permeability >= mu0
        # (B>=mu0*H at the nodes alone admitted dB/dH = 0.088 mu0).
        if np.any(np.diff(self.B_T, axis=1) < MU0*np.diff(self.H_A_m)[None,:]*(1-1e-10)):
            raise ValueError("This ferromagnetic table model requires dB/dH>=mu0 on every segment")
        if not isinstance(source,str) or not source.strip():
            raise ValueError("Material data require source/provenance")
        if not isinstance(calibrated,(bool,np.bool_)):
            raise ValueError("Material calibration status must be an explicit boolean")
        self.source, self.name, self.calibrated = source, name, bool(calibrated)

    @classmethod
    def from_json(cls, path, *, require_calibrated=False):
        data = json.loads(Path(path).read_text())
        if data.get("units") != {"H":"A/m","B":"T","temperature":"K"}:
            raise ValueError("B-H file must state exact SI units")
        material = cls(data["H_A_m"], data["B_T"], data["temperatures_K"],
                       source=data["source"], name=data.get("name","tabulated_material"),
                       calibrated=data.get("calibrated",False))
        if require_calibrated and not material.calibrated:
            raise ValueError("A calibrated material dataset is required")
        return material

    def _curves(self, h, temperature):
        h, t = np.broadcast_arrays(_nonnegative(h,"H magnitude"), np.asarray(temperature,dtype=float))
        if np.any(~np.isfinite(t)) or np.any(t < self.temperatures_K[0]) or np.any(t > self.temperatures_K[-1]):
            raise ValueError("Temperature extrapolation of B-H data is forbidden")
        if len(self.temperatures_K) == 1:
            curves = np.broadcast_to(self.B_T[0], h.shape+(len(self.H_A_m),))
        else:
            lo = np.clip(np.searchsorted(self.temperatures_K,t,side="right")-1,0,len(self.temperatures_K)-2)
            frac = (t-self.temperatures_K[lo])/(self.temperatures_K[lo+1]-self.temperatures_K[lo])
            curves = self.B_T[lo]*(1-frac[...,None])+self.B_T[lo+1]*frac[...,None]
        return h, curves

    def _evaluate(self, H_A_m, temperature_K):
        h, curves = self._curves(H_A_m,temperature_K)
        index = np.clip(np.searchsorted(self.H_A_m,h,side="right")-1,0,len(self.H_A_m)-2)
        b0 = np.take_along_axis(curves,index[...,None],axis=-1)[...,0]
        b1 = np.take_along_axis(curves,(index+1)[...,None],axis=-1)[...,0]
        slope = (b1-b0)/(self.H_A_m[index+1]-self.H_A_m[index])
        b = b0+slope*(h-self.H_A_m[index])
        high = h > self.H_A_m[-1]
        b = np.where(high,curves[...,-1]+MU0*(h-self.H_A_m[-1]),b)
        slope = np.where(high,MU0,slope)
        return h, curves, b, slope

    def B_magnitude_T(self,H_A_m,temperature_K):
        return self._evaluate(H_A_m,temperature_K)[2]

    def differential_permeability_H_m(self,H_A_m,temperature_K):
        return self._evaluate(H_A_m,temperature_K)[3]

    def permeability_H_m(self,H_A_m,temperature_K):
        h,_,b,slope = self._evaluate(H_A_m,temperature_K)
        result = np.array(slope,copy=True)
        np.divide(b,h,out=result,where=h != 0)
        return result

    def energy_density_J_m3(self,H_A_m,temperature_K):
        h, curves = self._curves(H_A_m,temperature_K)
        energy = np.zeros_like(h)
        for i,(left,right) in enumerate(zip(self.H_A_m[:-1],self.H_A_m[1:])):
            end = np.minimum(np.maximum(h,left),right)
            slope = (curves[...,i+1]-curves[...,i])/(right-left)
            energy += 0.5*slope*(end*end-left*left)
        end = np.maximum(h,self.H_A_m[-1])
        energy += 0.5*MU0*(end*end-self.H_A_m[-1]**2)
        return energy

    def provenance(self):
        return {"name":self.name,"source":self.source,"calibrated":self.calibrated,
                "temperature_range_K":[float(self.temperatures_K[0]),float(self.temperatures_K[-1])],
                "H_table_range_A_m":[0.0,float(self.H_A_m[-1])],
                "high_H_extrapolation":"fixed saturated polarization; differential permeability mu0",
                "temperature_extrapolation":"forbidden","hysteresis":False,"eddy_currents":False}


def _nonnegative(value,name):
    array = np.asarray(value,dtype=float)
    if np.any(~np.isfinite(array)) or np.any(array < 0):
        raise ValueError(f"{name} must be nonnegative and finite")
    return array


def rectangular_winding_pack(radius_inner_m, radius_outer_m, z_start_m, z_end_m,
                             radial_layers, axial_turns_per_layer, wire_radius_m,
                             *, polarity=1, **wire_properties):
    """Resolve each circular turn at a finite pack location (interconnects omitted)."""
    if not all(isinstance(x,(int,np.integer)) and not isinstance(x,bool) and x>0 for x in [radial_layers,axial_turns_per_layer]):
        raise ValueError("Pack layer and turn counts must be positive integers")
    if polarity not in [-1,1] or not 0 < radius_inner_m < radius_outer_m or z_end_m <= z_start_m or wire_radius_m <= 0:
        raise ValueError("Invalid winding pack geometry/polarity")
    dr=(radius_outer_m-radius_inner_m)/radial_layers
    dz=(z_end_m-z_start_m)/axial_turns_per_layer
    if min(dr,dz) < 2*wire_radius_m:
        raise ValueError("Pack turn tubes overlap; include conductor and insulation spacing")
    return tuple(CircularWinding(radius_inner_m+(i+0.5)*dr,z_start_m+(j+0.5)*dz,
                                 polarity,wire_radius_m=wire_radius_m,**wire_properties)
                 for i in range(radial_layers) for j in range(axial_turns_per_layer))


def core_region_mask(mesh, r_range_m, z_range_m, theta_range_rad=None):
    """Cell-centered rectangular native core region; arbitrary masks also accepted."""
    r,t,z=np.moveaxis(mesh.centers_rtheta_z,-1,0)
    mask=(r>=r_range_m[0])&(r<=r_range_m[1])&(z>=z_range_m[0])&(z<=z_range_m[1])
    if theta_range_rad is not None:
        limits=np.asarray(theta_range_rad,dtype=float)
        if limits.shape!=(2,) or not np.all(np.isfinite(limits)):
            raise ValueError("Angular core range must contain two finite values")
        if abs(limits[1]-limits[0])>=2*np.pi-1e-14:
            return mask
        start,end=limits% (2*np.pi)
        angular=(t>=start)&(t<=end) if start<=end else (t>=start)|(t<=end)
        mask &= angular
    return mask


class NativeCurrentPath:
    """Explicit lead/winding path in native coordinates, with declared smoothing.

    Consecutive vertices define linear r(theta,z) parameter segments; theta is
    intentionally unwrapped. Midpoint quadrature integrates dℓ=(dr,r*dtheta,dz).
    The regularization radius is stated, not a physical internal-wire solution.
    Open paths are source contributions only and must be connected to the rest
    of the physical current circuit before using a magnetostatic interpretation.
    """
    def __init__(self,vertices_rtheta_z,regularization_radius_m,*,name='native_current_path'):
        vertices=np.asarray(vertices_rtheta_z,dtype=float)
        if vertices.ndim!=2 or vertices.shape[1]!=3 or len(vertices)<2 or not np.all(np.isfinite(vertices)) or np.any(vertices[:,0]<=0):
            raise ValueError("Current path requires finite native vertices with r>0")
        if not np.isfinite(regularization_radius_m) or regularization_radius_m<=0:
            raise ValueError("Current-path regularization must be finite and positive")
        self.vertices=vertices.copy();self.regularization_radius_m=float(regularization_radius_m);self.name=name
        delta=vertices[-1]-vertices[0]
        self.closed=bool(abs(delta[0])<1e-12 and abs(delta[2])<1e-12 and abs(np.sin(delta[1]/2))<1e-12)

    def field_per_amp(self,positions_rtheta_z,*,subdivisions_per_segment=32):
        if not isinstance(subdivisions_per_segment,int) or subdivisions_per_segment<2:
            raise ValueError("At least two quadrature subdivisions per path segment are required")
        target=np.asarray(positions_rtheta_z,dtype=float)
        if target.shape[-1:]!=(3,) or np.any(~np.isfinite(target)) or np.any(target[...,0]<0):
            raise ValueError("Targets require finite native positions with r>=0")
        fraction=(np.arange(subdivisions_per_segment)+.5)/subdivisions_per_segment
        difference=np.diff(self.vertices,axis=0)
        nodes=(self.vertices[:-1,None,:]+fraction[None,:,None]*difference[:,None,:]).reshape(-1,3)
        elements=np.broadcast_to(difference[:,None,:]/subdivisions_per_segment,
                                 (len(difference),subdivisions_per_segment,3)).copy().reshape(-1,3)
        elements[:,1]*=nodes[:,0]
        b,a=_regularized_native_current_integral(nodes,elements,
              np.full(len(nodes),self.regularization_radius_m),target)
        return b,a

    def provenance(self):
        return {'name':self.name,'closed':self.closed,'regularization_radius_m':self.regularization_radius_m,
                'geometry':'piecewise linear native r/theta/z curve; unwrapped theta',
                'scope':'lead/path current contribution; open endpoints require the rest of the circuit'}


def _regularized_native_current_integral(source,moments,radii,target):
    shape=target.shape;flat=target.reshape(-1,3)
    b=np.zeros_like(flat);a=np.zeros_like(flat)
    for start in range(0,len(flat),64):
        stop=min(start+64,len(flat));rr,tt,zz=flat[start:stop].T
        angle=source[None,:,1]-tt[:,None];co=np.cos(angle);si=np.sin(angle)
        radial=rr[:,None]-source[None,:,0]*co;azimuthal=-source[None,:,0]*si
        axial=zz[:,None]-source[None,:,2]
        distance2=radial*radial+azimuthal*azimuthal+axial*axial+radii[None,:]**2
        factor=MU0/(4*np.pi)/np.sqrt(distance2)
        jr=moments[None,:,0]*co-moments[None,:,1]*si
        jt=moments[None,:,0]*si+moments[None,:,1]*co
        jz=np.broadcast_to(moments[None,:,2],jr.shape)
        a[start:stop,0]=np.sum(factor*jr,axis=1);a[start:stop,1]=np.sum(factor*jt,axis=1);a[start:stop,2]=np.sum(factor*jz,axis=1)
        factor=factor/distance2
        b[start:stop,0]=np.sum(factor*(jt*axial-jz*azimuthal),axis=1)
        b[start:stop,1]=np.sum(factor*(jz*radial-jr*axial),axis=1)
        b[start:stop,2]=np.sum(factor*(jr*azimuthal-jt*radial),axis=1)
    return b.reshape(shape),a.reshape(shape)


def magnetic_face_positions(mesh):
    """Native positive-normal face centers; theta face j is cell j's upper face."""
    r=np.stack(np.meshgrid(mesh.r_edges_m,mesh.theta_centers_rad,mesh.z_centers_m,indexing='ij'),axis=-1)
    t=np.stack(np.meshgrid(mesh.r_centers_m,mesh.theta_edges_rad[1:],mesh.z_centers_m,indexing='ij'),axis=-1)
    z=np.stack(np.meshgrid(mesh.r_centers_m,mesh.theta_centers_rad,mesh.z_edges_m,indexing='ij'),axis=-1)
    return {'r':r,'theta':t,'z':z}


EDGE_QUADRATURE_POINTS = 8


def magnetic_edge_quadrature(mesh,points=EDGE_QUADRATURE_POINTS):
    """Gauss-Legendre nodes on every primal edge for Stokes face fluxes.

    Returns ({'r','theta','z'} node arrays, weights on [0,1]). Each array is
    laid out [X, ntheta, Y, 3] with theta on axis 1 (theta-circulant caches
    apply): r-edges (nr*q, ntheta, nz+1) at theta/z edges, theta-edges
    ((nr+1)*q, ntheta, nz+1) at r/z edges, z-edges (nr+1, ntheta, nz*q).
    """
    if isinstance(points,bool) or not isinstance(points,(int,np.integer)) or points<1:
        raise ValueError('Edge quadrature needs a positive integer point count')
    s,w=np.polynomial.legendre.leggauss(int(points)); s=.5*(s+1.); w=.5*w
    re,te,ze=mesh.r_edges_m,mesh.theta_edges_rad[:-1],mesh.z_edges_m
    rq=(re[:-1,None]+mesh.dr_m*s[None,:]).ravel()
    radial=np.stack(np.meshgrid(rq,te,ze,indexing='ij'),axis=-1)
    tq=te[None,:]+mesh.dtheta_rad*s[:,None]                                  # (q, ntheta)
    shape=(len(re),len(s),len(te),len(ze))
    angular=np.stack([np.broadcast_to(re[:,None,None,None],shape),
                      np.broadcast_to(tq[None,:,:,None],shape),
                      np.broadcast_to(ze[None,None,None,:],shape)],axis=-1).reshape(len(re)*len(s),len(te),len(ze),3)
    zq=(ze[:-1,None]+mesh.dz_m*s[None,:]).ravel()
    axial=np.stack(np.meshgrid(re,te,zq,indexing='ij'),axis=-1)
    return {'r':radial,'theta':angular,'z':axial},w


def stokes_face_fields(mesh,tangential_A,weights):
    """Face-average normal B (flux/area) from edge circulations of A.

    ``tangential_A`` holds A_r, A_theta, A_z at the matching
    ``magnetic_edge_quadrature`` nodes. Flux = closed line integral of A
    around each oriented face, so the result is the exact face average of
    B = curl A for any profile (e.g. B_theta = c/r) up to edge quadrature,
    and the source flux divergence vanishes to roundoff. Point samples at face
    centres are only O(h^2) and that error is amplified by mu_r in iron.
    """
    q=len(weights); nr,nt,nz=mesh.shape; w=np.asarray(weights)
    ar=np.asarray(tangential_A['r'],float).reshape(nr,q,nt,nz+1)
    at=np.asarray(tangential_A['theta'],float).reshape(nr+1,q,nt,nz+1)
    az=np.asarray(tangential_A['z'],float).reshape(nr+1,nt,nz,q)
    er=np.einsum('iqjk,q->ijk',ar,w)*mesh.dr_m
    et=np.einsum('iqjk,q->ijk',at,w)*mesh.r_edges_m[:,None,None]*mesh.dtheta_rad
    ez=np.einsum('ijkq,q->ijk',az,w)*mesh.dz_m
    up=lambda e:np.roll(e,-1,axis=1)
    flux={'r':et[:,:,:-1]+up(ez)-et[:,:,1:]-ez,
          'theta':up(ez)[:-1]+up(er)[:,:,1:]-up(ez)[1:]-up(er)[:,:,:-1],
          'z':er+et[1:]-up(er)-et[:-1]}
    areas=_face_areas(mesh)
    return {k:flux[k]/areas[k] for k in flux}


def stokes_source_faces(mesh,vector_potential_at,points=EDGE_QUADRATURE_POINTS):
    """Evaluate ``vector_potential_at(positions, component)`` on edges and return face-average B."""
    nodes,weights=magnetic_edge_quadrature(mesh,points)
    values={k:vector_potential_at(nodes[k],axis) for axis,k in enumerate(('r','theta','z'))}
    return stokes_face_fields(mesh,values,weights)


@dataclass
class WindingSource:
    magnetic_rtheta_z_T: np.ndarray
    vector_potential_rtheta_z_T_m: np.ndarray
    face_normal_B_T: dict


def winding_source_fields(mesh,windings,currents_A,*,edge_points=EDGE_QUADRATURE_POINTS,**quadrature_options):
    """Closed-loop winding B/A at cells and exact face-average normal B, suitable for caching.

    ``face_normal_B_T`` is flux/area from Stokes circulations of A on the
    primal edges (``stokes_face_fields``), not face-centre point samples.
    Coaxial circular windings have A = A_theta(r,z) e_theta only, so every
    r/z-edge circulation vanishes and each theta-edge circulation is
    A_theta*r*dtheta exactly: only one A_theta per (r,z) mesh corner is needed.
    Mesh points inside a round wire of a resolved pack use the uniform-current
    wire interior instead of rejecting a refined mesh.
    """
    windings=tuple(windings)
    nodes,weights=magnetic_edge_quadrature(mesh,edge_points)
    cells=mesh.centers_rtheta_z.reshape(-1,3); ncell=len(cells)
    if all(isinstance(w,CircularWinding) for w in windings):
        # Deduplicate source queries only; the material solve and plasma-current
        # sources remain fully nonaxisymmetric.
        corners=np.stack(np.meshgrid(mesh.r_edges_m,[0.],mesh.z_edges_m,indexing='ij'),axis=-1).reshape(-1,3)
        positions=np.concatenate([cells,corners])
        rz,inverse=np.unique(positions[:,[0,2]],axis=0,return_inverse=True)
        unique_positions=np.column_stack((rz[:,0],np.zeros(len(rz)),rz[:,1]))
        bu,au=fields_from_currents(windings,currents_A,unique_positions,**{'interior':'uniform_current',**quadrature_options})
        b,a=bu[inverse[:ncell]],au[inverse[:ncell]]
        corner_a=au[inverse[ncell:],1].reshape(mesh.nr+1,1,1,mesh.nz+1)
        q=len(weights)
        edge_a={'r':np.zeros(nodes['r'].shape[:-1]),'z':np.zeros(nodes['z'].shape[:-1]),
                'theta':np.broadcast_to(corner_a,(mesh.nr+1,q,mesh.ntheta,mesh.nz+1)).reshape(nodes['theta'].shape[:-1])}
    else:
        shapes=[v.shape[:-1] for v in nodes.values()]
        positions=np.concatenate([cells]+[v.reshape(-1,3) for v in nodes.values()])
        currents=np.asarray(currents_A,dtype=float);b=np.zeros_like(positions);a=np.zeros_like(positions)
        if currents.shape!=(len(windings),) or not np.all(np.isfinite(currents)):
            raise ValueError('Provide one finite current per winding.')
        for winding,current in zip(windings,currents):
            # Circular windings accept mesh points inside the wire, as in the all-circular branch; quadrature
            # options apply to circular windings only (paths have their own fixed segment quadrature).
            extra={'interior':'uniform_current',**quadrature_options} if isinstance(winding,CircularWinding) else {}
            bw,aw=winding.field_per_amp(positions,**extra)
            b+=current*bw;a+=current*aw
        offset=ncell;edge_a={}
        for component,(key,shape) in enumerate(zip(nodes,shapes)):
            count=int(np.prod(shape)); edge_a[key]=a[offset:offset+count,component].reshape(shape)
            offset+=count
        b,a=b[:ncell],a[:ncell]
    face_b=stokes_face_fields(mesh,edge_a,weights)
    return WindingSource(b.reshape(mesh.shape+(3,)),a.reshape(mesh.shape+(3,)),face_b)


@dataclass
class FreeCurrentResult:
    magnetic_rtheta_z_T: np.ndarray
    vector_potential_rtheta_z_T_m: np.ndarray
    metadata: dict


class FreeCurrentField:
    """Volume-current Biot-Savart/A integrals in native cylindrical components.

    Each cell is a current moment J*dV at its center with a stated Plummer
    regularization radius. B=curl(A) for that kernel. Shrink/refine the source
    cells and vary the regularization in convergence studies. A truncated open
    current distribution does not include its external return path.
    """
    def __init__(self,mesh,*,softening_fraction=0.5):
        if not np.isfinite(softening_fraction) or softening_fraction <= 0:
            raise ValueError("Explicit positive source-cell softening fraction required")
        self.mesh=mesh
        self.source_positions=mesh.centers_rtheta_z.reshape(-1,3)
        self.volumes=mesh.volumes_m3.ravel()
        self.softening_fraction=float(softening_fraction)
        self.radius_m=softening_fraction*np.cbrt(3*self.volumes/(4*np.pi))

    def field(self,current_density_rtheta_z_A_m2,targets=None):
        j=np.asarray(current_density_rtheta_z_A_m2,dtype=float)
        if j.shape != self.mesh.shape+(3,) or not np.all(np.isfinite(j)):
            raise ValueError("Current density needs finite native cell vectors")
        target=np.asarray(self.mesh.centers_rtheta_z if targets is None else targets,dtype=float)
        if target.shape[-1:] != (3,) or np.any(~np.isfinite(target)) or np.any(target[...,0]<0):
            raise ValueError("Targets need finite native positions with r>=0")
        b,a=_regularized_native_current_integral(self.source_positions,j.reshape(-1,3)*self.volumes[:,None],self.radius_m,target)
        normal=_normal_faces_from_cells(self.mesh,j)
        flux={k:normal[k]*_face_areas(self.mesh)[k] for k in normal}
        div=_flux_divergence(flux)/self.mesh.volumes_m3
        jscale=max(self.mesh.volume_weighted_l2(j),1e-300)
        net=float(np.sum(_flux_divergence(flux)))
        meta={'method':'native cylindrical regularized cell-current Biot-Savart and vector potential',
              'softening_fraction':self.softening_fraction,'minimum_source_radius_m':float(self.radius_m.min()),
              'maximum_source_radius_m':float(self.radius_m.max()),
              'source_current_divergence_rms_A_m3':self.mesh.volume_weighted_l2(div),
              'source_current_closure_relative':self.mesh.volume_weighted_l2(div)*self.mesh.length_m/jscale,
              'net_outward_source_current_A':net,
              'external_current_return_path_included':False,
              'scope':'instantaneous current contribution; no retarded fields, induction or global circuit closure'}
        return FreeCurrentResult(b,a,meta)

    def field_with_faces(self,current_density_rtheta_z_A_m2,target_mesh=None):
        """Cell B/A and Stokes face-average normal B on ``target_mesh`` (default: source mesh)."""
        mesh=self.mesh if target_mesh is None else target_mesh
        centers=self.field(current_density_rtheta_z_A_m2,mesh.centers_rtheta_z)
        normal=stokes_source_faces(mesh,lambda p,axis:
            self.field(current_density_rtheta_z_A_m2,p).vector_potential_rtheta_z_T_m[...,axis])
        return centers,normal


def _face_areas(mesh):
    return {'r':np.broadcast_to(mesh.radial_face_areas_m2[:,None,None],(mesh.nr+1,mesh.ntheta,mesh.nz)),
            'theta':np.full(mesh.shape,mesh.theta_face_area_m2),
            'z':np.broadcast_to(mesh.axial_face_areas_m2[:,None,None],(mesh.nr,mesh.ntheta,mesh.nz+1))}


def _normal_faces_from_cells(mesh,vectors):
    v=np.asarray(vectors)
    r=np.empty((mesh.nr+1,mesh.ntheta,mesh.nz)); r[0]=v[0,...,0]; r[-1]=v[-1,...,0]
    r[1:-1]=0.5*(v[:-1,...,0]+v[1:,...,0])
    t=0.5*(v[...,1]+np.roll(v[...,1],-1,axis=1))
    z=np.empty((mesh.nr,mesh.ntheta,mesh.nz+1)); z[...,0]=v[...,0,2]; z[...,-1]=v[...,-1,2]
    z[...,1:-1]=0.5*(v[...,:-1,2]+v[...,1:,2])
    return {'r':r,'theta':t,'z':z}


def _flux_divergence(flux):
    return flux['r'][1:]-flux['r'][:-1]+flux['theta']-np.roll(flux['theta'],1,axis=1)+flux['z'][...,1:]-flux['z'][...,:-1]


def _cell_vectors_from_normal_faces(normal):
    return np.stack([0.5*(normal['r'][:-1]+normal['r'][1:]),
                     0.5*(normal['theta']+np.roll(normal['theta'],1,axis=1)),
                     0.5*(normal['z'][...,:-1]+normal['z'][...,1:])],axis=-1)


def _material_H_from_B(material,bmag,temperature,initial_H):
    """Safeguarded local inversion of the monotone constitutive law."""
    lower=np.zeros_like(bmag);upper=bmag/MU0
    h=np.clip(initial_H,lower,upper)
    scale=np.maximum(bmag,1e-30)
    for _ in range(80):
        value=material.B_magnitude_T(h,temperature)-bmag
        if np.max(np.abs(value)/scale)<1e-12:
            return h
        lower=np.where(value<0,h,lower);upper=np.where(value>0,h,upper)
        newton=h-value/material.differential_permeability_H_m(h,temperature)
        outside=(newton<lower)|(newton>upper)|(~np.isfinite(newton))
        h=np.where(outside,0.5*(lower+upper),newton)
    raise RuntimeError("Local reversible B-H inversion failed")


@dataclass
class MagnetostaticResult:
    magnetic_rtheta_z_T: np.ndarray
    H_rtheta_z_A_m: np.ndarray
    scalar_correction_A: np.ndarray
    face_flux_Wb: dict
    permeability_H_m: np.ndarray
    energy_J: float
    metadata: dict


class NativeMagnetostaticSolver:
    """Finite-volume scalar correction for full-angle native 3D material fields."""
    def __init__(self,mesh):
        self.mesh=mesh
        self.indices=np.arange(np.prod(mesh.shape)).reshape(mesh.shape)
        self.areas=_face_areas(mesh)
        self.geometry={'r':np.broadcast_to(mesh.radial_conductances_m[:,None,None],self.areas['r'].shape),
                       'theta':np.broadcast_to(mesh.theta_conductances_m[:,None,None],mesh.shape),
                       'z':np.broadcast_to(mesh.axial_conductances_m[:,None,None],self.areas['z'].shape).copy()}
        self.geometry['z'][...,[0,-1]]*=2
        self._vacuum_matrix,self._vacuum_faces=self._matrix(np.full(mesh.shape,MU0))
        self._vacuum_solve=factorized(self._vacuum_matrix)

    def _face_mu(self,mu):
        r=np.empty(self.areas['r'].shape); r[0]=mu[0]; r[-1]=mu[-1]
        r[1:-1]=2*mu[:-1]*mu[1:]/(mu[:-1]+mu[1:])
        other=np.roll(mu,-1,axis=1); t=2*mu*other/(mu+other)
        z=np.empty(self.areas['z'].shape); z[...,0]=mu[...,0]; z[...,-1]=mu[...,-1]
        z[...,1:-1]=2*mu[...,:-1]*mu[...,1:]/(mu[...,:-1]+mu[...,1:])
        return {'r':r,'theta':t,'z':z}

    def _matrix(self,mu):
        face_mu=self._face_mu(mu); g={k:face_mu[k]*self.geometry[k] for k in face_mu}
        rows=[]; cols=[]; entries=[]; ii=self.indices
        def connect(left,right,weight):
            l=left.ravel(); r=right.ravel(); w=weight.ravel()
            rows.extend([l,r,l,r]); cols.extend([l,r,r,l]); entries.extend([w,w,-w,-w])
        connect(ii[:-1],ii[1:],g['r'][1:-1])
        connect(ii,np.roll(ii,-1,axis=1),g['theta'])
        connect(ii[...,:-1],ii[...,1:],g['z'][...,1:-1])
        for nodes,weight in [(ii[0],g['r'][0]),(ii[-1],g['r'][-1]),
                             (ii[...,0],g['z'][...,0]),(ii[...,-1],g['z'][...,-1])]:
            rows.append(nodes.ravel());cols.append(nodes.ravel());entries.append(weight.ravel())
        size=ii.size
        matrix=sparse.coo_matrix((np.concatenate(entries),(np.concatenate(rows),np.concatenate(cols))),shape=(size,size)).tocsc()
        return matrix,face_mu

    def _jumps(self,psi,boundary=None):
        m=self.mesh
        r=np.empty(self.areas['r'].shape);r[0]=psi[0];r[-1]=-psi[-1];r[1:-1]=psi[1:]-psi[:-1]
        t=np.roll(psi,-1,axis=1)-psi
        z=np.empty(self.areas['z'].shape);z[...,0]=psi[...,0];z[...,-1]=-psi[...,-1];z[...,1:-1]=psi[...,1:]-psi[...,:-1]
        if boundary is not None:
            r[0]-=boundary['r_inner'];r[-1]+=boundary['r_outer']
            z[...,0]-=boundary['z_start'];z[...,-1]+=boundary['z_end']
        return {'r':r,'theta':t,'z':z}

    def _gradient_cells(self,psi,boundary=None):
        jumps=self._jumps(psi,boundary); face_grad={k:self.geometry[k]*jumps[k]/self.areas[k] for k in jumps}
        return np.stack([0.5*(face_grad['r'][:-1]+face_grad['r'][1:]),
                         0.5*(face_grad['theta']+np.roll(face_grad['theta'],1,axis=1)),
                         0.5*(face_grad['z'][...,:-1]+face_grad['z'][...,1:])],axis=-1)

    def solve(self,source_B_rtheta_z_T,material=None,core_mask=None,temperature_K=293.15,
              source_face_B_T=None,*,rtol=1e-9,max_iterations=240,relaxation=0.6,
              initial_correction_A=None,require_calibrated_material=False,
              boundary_correction_A=None):
        m=self.mesh; source=np.asarray(source_B_rtheta_z_T,dtype=float)
        if source.shape != m.shape+(3,) or not np.all(np.isfinite(source)):
            raise ValueError("Source field requires finite native cell vectors")
        if not 0<rtol<1e-2 or not 0<relaxation<=1 or isinstance(max_iterations,bool) or not isinstance(max_iterations,int) or max_iterations<1:
            raise ValueError("Invalid nonlinear controls")
        temp=np.broadcast_to(np.asarray(temperature_K,dtype=float),m.shape)
        if np.any(~np.isfinite(temp)) or np.any(temp<=0):
            raise ValueError("Temperature must be positive and finite")
        if material is not None and core_mask is None:
            raise ValueError("A material requires an explicit core mask; plasma is not silently made magnetic")
        mask=np.zeros(m.shape,dtype=bool) if core_mask is None else np.asarray(core_mask,dtype=bool)
        if mask.shape != m.shape:
            raise ValueError("Core mask must match the mesh")
        if np.any(mask) and material is None:
            raise ValueError("A nonempty core mask requires a material")
        if require_calibrated_material and material is not None and not material.calibrated:
            raise ValueError("A calibrated material dataset is required")
        source_faces=_normal_faces_from_cells(m,source) if source_face_B_T is None else {k:np.asarray(v,dtype=float) for k,v in source_face_B_T.items()}
        if set(source_faces) != set(self.areas) or any(source_faces[k].shape != self.areas[k].shape or not np.all(np.isfinite(source_faces[k])) for k in self.areas):
            raise ValueError("Source face fields require the documented r/theta/z shapes")
        psi=np.zeros(m.shape) if initial_correction_A is None else np.array(initial_correction_A,dtype=float,copy=True)
        if psi.shape != m.shape or not np.all(np.isfinite(psi)):
            raise ValueError("Invalid initial scalar correction")
        boundary_shapes={'r_inner':(m.ntheta,m.nz),'r_outer':(m.ntheta,m.nz),
                         'z_start':(m.nr,m.ntheta),'z_end':(m.nr,m.ntheta)}
        if boundary_correction_A is not None and set(boundary_correction_A)-set(boundary_shapes):
            raise ValueError("Unknown magnetic correction boundary")
        boundary={key:np.broadcast_to(np.asarray((boundary_correction_A or {}).get(key,0.0),dtype=float),shape)
                  for key,shape in boundary_shapes.items()}
        if any(not np.all(np.isfinite(value)) for value in boundary.values()):
            raise ValueError("Magnetic boundary correction must be finite")
        h=source/MU0-self._gradient_cells(psi,boundary)
        mu=np.full(m.shape,MU0)
        if np.any(mask):
            mu[mask]=material.permeability_H_m(np.linalg.norm(h,axis=-1)[mask],temp[mask])
        # Reconstruct B from continuous solved normal fluxes, then H=B/mu on
        # each material side. Averaging correction gradients across a mu jump
        # gives an incorrect interface H. The source-consistency correction is
        # O(h^2) and retains the known source cell value in the vacuum limit.
        source_cells=_cell_vectors_from_normal_faces(source_faces);source_correction=source-source_cells
        previous_material_residual=np.inf
        alpha=relaxation
        for iteration in range(1,max_iterations+1):
            matrix,fmu=self._matrix(mu) if np.any(mask) else (self._vacuum_matrix,self._vacuum_faces)
            # source_face_B_T must be face AVERAGES (flux/area); the winding, current-graph and
            # volume-current producers supply exact Stokes averages (stokes_face_fields).  Point
            # samples are O(h^2) and the H_free - grad(psi) cancellation amplifies that by mu_r.
            source_flux={k:fmu[k]/MU0*source_faces[k]*self.areas[k] for k in self.areas}
            rhs=-_flux_divergence(source_flux)
            rhs[0]+=fmu['r'][0]*self.geometry['r'][0]*boundary['r_inner']
            rhs[-1]+=fmu['r'][-1]*self.geometry['r'][-1]*boundary['r_outer']
            rhs[...,0]+=fmu['z'][...,0]*self.geometry['z'][...,0]*boundary['z_start']
            rhs[...,-1]+=fmu['z'][...,-1]*self.geometry['z'][...,-1]*boundary['z_end']
            psi=(spsolve(matrix,rhs.ravel()) if np.any(mask) else self._vacuum_solve(rhs.ravel())).reshape(m.shape)
            jumps=self._jumps(psi,boundary)
            flux={k:source_flux[k]-fmu[k]*self.geometry[k]*jumps[k] for k in self.areas}
            normal={k:flux[k]/self.areas[k] for k in flux}
            # The source correction fixes the point-vs-face-average defect of the source's shape. In a material
            # cell it scales with the field, not the source: per component, by the reconstructed total/source
            # ratio (mu/mu0 for H-driven tangential flux, the reluctance ratio for normal flux), bounded to
            # [0, mu/mu0]. A scalar ratio let a large tangential component scale a small normal one (up to
            # 271% error). Components near a source null (correction > 10% of the source) keep ratio 1.
            b=_cell_vectors_from_normal_faces(normal)
            scale=float(np.abs(source_cells).max()) if source_cells.size else 0.
            significant=mask[...,None]&(np.abs(source_cells)>1e-3*np.linalg.norm(source_cells,axis=-1,keepdims=True))
            significant&=np.abs(source_cells)>1e-9*max(scale,1e-300)
            significant&=np.abs(source_correction)<=.1*np.abs(source_cells)   # near a null the ratio is ill-conditioned
            ratio=np.where(significant,b/np.where(significant,source_cells,1.),1.)
            ratio=np.where(significant,np.clip(ratio,0.,(mu/MU0)[...,None]),1.)
            b=b+ratio*source_correction
            h_new=b/mu[...,None]
            field_change=m.volume_weighted_l2(h_new-h)/max(m.volume_weighted_l2(h_new),1e-300)
            h=h_new
            target_mu=np.full(m.shape,MU0)
            if np.any(mask):
                bmag=np.linalg.norm(b,axis=-1)[mask]
                constitutive_h=_material_H_from_B(material,bmag,temp[mask],np.linalg.norm(h,axis=-1)[mask])
                target_mu[mask]=material.permeability_H_m(constitutive_h,temp[mask])
            material_residual=float(np.max(np.abs(target_mu-mu)/mu))
            flux_scale=max(max(float(np.max(np.abs(v))) for v in flux.values()),1e-300)
            residual=float(np.max(np.abs(_flux_divergence(flux))))/flux_scale
            if residual<=rtol and material_residual<=rtol:
                break
            if material_residual>previous_material_residual*1.1:
                alpha=max(0.1,0.5*alpha)
            mu=mu+alpha*(target_mu-mu)
            previous_material_residual=material_residual
        else:
            raise RuntimeError(f"Nonlinear magnetic solve failed: flux residual={residual:.3e}, material residual={material_residual:.3e}")
        hmag=np.linalg.norm(h,axis=-1)
        energy_density=0.5*MU0*hmag*hmag
        if np.any(mask):
            energy_density[mask]=material.energy_density_J_m3(hmag[mask],temp[mask])
        absdiv=np.abs(_flux_divergence(flux))/m.volumes_m3
        meta={'coordinate_system':'cylindrical_r_theta_z','axisymmetric':False,
              'field_model':'instantaneous reversible nonlinear magnetostatics',
              'material':None if material is None else material.provenance(),
              'core_cell_count':int(mask.sum()),'nonlinear_iterations':iteration,
              'relative_flux_divergence':residual,'max_divergence_T_m':float(absdiv.max()),
              'relative_material_permeability_residual':material_residual,
              'last_relative_H_change':float(field_change),
              'source_faces':'supplied normal fields' if source_face_B_T is not None else 'cell-interpolated normal fields',
              'boundaries':{'r':'Dirichlet correction at finite inner/outer boundaries; zero unless supplied','theta':'full 2pi periodic','z':'Dirichlet correction at finite axial exterior boundaries; zero unless supplied'},
              'nonzero_boundary_correction_supplied':boundary_correction_A is not None,
              'energy_definition':'cell integral of reversible H dB at fixed temperature; not a transient energy-conservation claim',
              'cell_B_definition':'solved normal-flux reconstruction plus source consistency correction; H=B/mu on each material side; solenoidal diagnostic uses face fluxes',
              'limitations':['Finite exterior and excluded-axis domain require refinement.',
                'No hysteresis, remanence, eddy currents or induction in this static component.',
                'Temperature-dependent material energy exchange requires a separate thermodynamic/electrical coupling.',
                'Actual geometry and calibrated B-H(T) data are supplied by the user; analytic fixture is not measured iron.']}
        return MagnetostaticResult(b,h,psi,flux,mu,m.integrate(energy_density),meta)


def run_magnetic_verification(output_dir):
    """Reproduce source/grid/exterior/material studies; these are numerical cases."""
    import hashlib
    import platform
    import time
    import scipy
    started=time.perf_counter()
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    coil=CircularWinding(.095,.03,100,wire_radius_m=.0003)
    grid=[]
    for scale in [1,2,3]:
        mesh=CylindricalMesh(3*scale,8*scale,6*scale,.02,.08,.06)
        source=winding_source_fields(mesh,[coil],[1.2])
        result=NativeMagnetostaticSolver(mesh).solve(source.magnetic_rtheta_z_T,
                                                    source_face_B_T=source.face_normal_B_T)
        error=mesh.volume_weighted_l2(result.magnetic_rtheta_z_T-source.magnetic_rtheta_z_T)/mesh.volume_weighted_l2(source.magnetic_rtheta_z_T)
        grid.append({'shape':list(mesh.shape),'relative_cell_B_projection_error':error,
                     'relative_face_flux_divergence':result.metadata['relative_flux_divergence']})
    interfaces=[]
    for nr in [16,32]:
        mesh=CylindricalMesh(nr,6,25,.01,.09,.5)
        radial=mesh.centers_rtheta_z[...,0]
        source=np.zeros(mesh.shape+(3,));source[...,0]=MU0*100/radial
        faces=magnetic_face_positions(mesh)
        normal={'r':MU0*100/faces['r'][...,0],'theta':np.zeros(faces['theta'].shape[:-1]),'z':np.zeros(faces['z'].shape[:-1])}
        mask=(radial>=.04)&(radial<=.06)
        law=TabulatedBHMaterial([0,1e8],[[0,50*MU0*1e8]],[300],source='linear analytic interface fixture')
        denominator=np.log(.04/.01)+np.log(.09/.06)+np.log(.06/.04)/50
        coefficient=MU0*100*np.log(.09/.01)/denominator
        rr=mesh.r_centers_m
        resistance=np.log(np.minimum(rr,.04)/.01)+np.log(np.maximum(np.minimum(rr,.06),.04)/.04)/50+np.log(np.maximum(rr,.06)/.06)
        boundary_value=(100*np.log(rr/.01)-coefficient/MU0*resistance)[:,None]
        result=NativeMagnetostaticSolver(mesh).solve(source,law,mask,300,source_face_B_T=normal,
               boundary_correction_A={'z_start':boundary_value,'z_end':boundary_value})
        expected=coefficient/radial
        use=mask&(abs(mesh.centers_rtheta_z[...,2]-.25)<.01)
        error=float(np.max(np.abs(result.magnetic_rtheta_z_T[...,0][use]/expected[use]-1)))
        interfaces.append({'shape':list(mesh.shape),'maximum_relative_core_Br_error':error,
                           'relative_material_residual':result.metadata['relative_material_permeability_residual']})
    domains=[]
    for nr,length in [(10,.12),(14,.16),(18,.20)]:
        mesh=CylindricalMesh(nr,12,round(length/.01),.005,.005+nr*.01,length)
        source=np.zeros(mesh.shape+(3,));source[...,2]=.01
        mask=core_region_mask(mesh,(.034,.066),(length/2-.014,length/2+.014))
        result=NativeMagnetostaticSolver(mesh).solve(source,SaturatingMaterial(relative_permeability_initial=20),mask)
        mean=float(np.sum(result.magnetic_rtheta_z_T[...,2][mask]*mesh.volumes_m3[mask])/np.sum(mesh.volumes_m3[mask]))
        domains.append({'shape':list(mesh.shape),'r_outer_m':mesh.r_outer_m,'length_m':length,
                        'radial_and_axial_cell_size_m':.01,'core_cell_count':int(mask.sum()),
                        'core_volume_mean_Bz_T':mean,'relative_face_flux_divergence':result.metadata['relative_flux_divergence']})
    mesh=CylindricalMesh(4,12,8,.02,.08,.06)
    source=np.zeros(mesh.shape+(3,));source[...,2]=.2
    mask=core_region_mask(mesh,(.035,.06),(.02,.04),(.2,4.5))
    material=SaturatingMaterial(relative_permeability_initial=100)
    solver=NativeMagnetostaticSolver(mesh)
    cold=solver.solve(source,material,mask,293.15)
    hot=solver.solve(source,material,mask,500)
    doubled=solver.solve(2*source,material,mask,293.15)
    np.savez_compressed(output/'material_fields.npz',positions_rtheta_z=mesh.centers_rtheta_z,
                        core_mask=mask,source_B_T=source,cold_B_T=cold.magnetic_rtheta_z_T,
                        hot_B_T=hot.magnetic_rtheta_z_T,doubled_source_B_T=doubled.magnetic_rtheta_z_T,
                        cold_scalar_correction_A=cold.scalar_correction_A)
    metadata={
        'scope':'Executed numerical verification of native static sources and reversible materials; not device calibration',
        'coordinate_system':'cylindrical_r_theta_z','axisymmetric':False,
        'grid_study':{'geometry_m':{'r_inner':.02,'r_outer':.08,'length':.06},
                      'coil':{'radius_m':.095,'z_m':.03,'turns':100,'current_A':1.2},
                      'reference':'independently integrated vacuum circular-loop cell field',
                      'runs':grid,'interpretation':'finite-volume source-flux projection error shrinks with grid size; not coupled discharge convergence'},
        'material_interface_study':{'source':'manufactured radial H_free=100/r A/m',
              'geometry_m':{'r_inner':.01,'r_outer':.09,'length':.5,'core_inner':.04,'core_outer':.06},
              'core_relative_permeability':50,'temperature_K':300,
              'reference':'analytic series-reluctance B_r=C/r with consistent analytic correction potential at axial boundaries',
              'runs':interfaces,'interpretation':'normal B continuity and separate material-side H; do not average H across a permeability jump'},
        'exterior_domain_study':{'source':'uniform axial .01 T manufactured source',
             'core_geometry':'r in [.034,.066] m and |z-L/2|<=.014 m; fixed .01m radial/axial cells',
             'material':SaturatingMaterial(relative_permeability_initial=20).provenance(),
             'runs':domains,
             'last_pair_relative_core_mean_change':abs(domains[-1]['core_volume_mean_Bz_T']-domains[-2]['core_volume_mean_Bz_T'])/abs(domains[-1]['core_volume_mean_Bz_T']),
             'limitations':'inner boundary remains .005m; this does not establish an infinite exterior or axis treatment'},
        'nonaxisymmetric_material_study':{
             'material':material.provenance(),'shape':list(mesh.shape),
             'source_axial_B_T':.2,
             'cold_temperature_K':293.15,'hot_temperature_K':500.,
             'cold_peak_B_T':float(np.linalg.norm(cold.magnetic_rtheta_z_T,axis=-1).max()),
             'hot_peak_B_T':float(np.linalg.norm(hot.magnetic_rtheta_z_T,axis=-1).max()),
             'relative_warm_field_change':mesh.volume_weighted_l2(hot.magnetic_rtheta_z_T-cold.magnetic_rtheta_z_T)/mesh.volume_weighted_l2(cold.magnetic_rtheta_z_T),
             'relative_departure_from_linear_current_scaling':mesh.volume_weighted_l2(doubled.magnetic_rtheta_z_T-2*cold.magnetic_rtheta_z_T)/mesh.volume_weighted_l2(2*cold.magnetic_rtheta_z_T),
             'cold_iterations':cold.metadata['nonlinear_iterations'],
             'maximum_relative_flux_divergence':max(r.metadata['relative_flux_divergence'] for r in [cold,hot,doubled]),
             'maximum_relative_material_residual':max(r.metadata['relative_material_permeability_residual'] for r in [cold,hot,doubled]),
             'cold_energy_J':cold.energy_J,'hot_energy_J':hot.energy_J},
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform()},
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'wall_clock_seconds':time.perf_counter()-started,
        'remaining_models':['measured winding/core geometry and B-H(T)', 'hysteresis and conducting-core eddy currents where relevant',
             'external current return path and infinite exterior/axis limit','inductive E and reciprocal transient material/circuit/thermal work in a unified physical driver']}
    (output/'verification.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return metadata


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Native cylindrical magnetic component verification')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    print(json.dumps(run_magnetic_verification(args.output),indent=2))
