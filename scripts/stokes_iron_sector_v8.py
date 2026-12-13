"""Iron sector around an axial current: face-centre samples vs log-mean vs Stokes sources (review repro)."""
import numpy as np
from hallcyl.windings import MU0
from hallcyl.material_magnetics import *
from hallcyl.mesh import CylindricalMesh
def run(nr,mur,exact_faces,free_walls=False):
    mesh=CylindricalMesh(nr,12,5,.02,.06,.05)
    c=50.;th=mesh.theta_centers_rad
    mask1=(th>1.)&(th<3.2);mu=np.where(mask1,mur*MU0,MU0)
    S=np.sum(mesh.dtheta_rad/mu);Br_=2*np.pi*c/S
    pe=np.r_[0,np.cumsum((c-Br_/mu)*mesh.dtheta_rad)];pc=.5*(pe[1:]+pe[:-1])
    r=mesh.centers_rtheta_z[...,0]
    src=np.zeros(mesh.shape+(3,));src[...,1]=MU0*c/r
    law=TabulatedBHMaterial([0,1e8],[[0,mur*MU0*1e8]],[300],source='lin')
    mask=np.broadcast_to(mask1[None,:,None],mesh.shape)
    bc={'r_inner':pc[:,None],'r_outer':pc[:,None],'z_start':pc[None,:],'z_end':pc[None,:]}
    faces=None
    if exact_faces=='stokes':
        faces=stokes_source_faces(mesh,lambda p,ax:(-MU0*c*np.log(p[...,0])) if ax==2 else np.zeros(p.shape[:-1]))
    elif exact_faces:
        f=magnetic_face_positions(mesh)
        logmean=(np.log(mesh.r_edges_m[1:]/mesh.r_edges_m[:-1])/mesh.dr_m)[:,None,None]
        faces={'r':np.zeros(f['r'].shape[:-1]),'theta':MU0*c*np.broadcast_to(logmean,mesh.shape).copy(),'z':np.zeros(f['z'].shape[:-1])}
    res=NativeMagnetostaticSolver(mesh).solve(src,law,mask,300,boundary_correction_A=bc,source_face_B_T=faces)
    fl=res.face_flux_Wb['theta']/(np.log(mesh.r_edges_m[1:]/mesh.r_edges_m[:-1])*mesh.dz_m)[:,None,None]/Br_
    return np.abs(fl-1).max()
for mur in [30,300,3000]:
    print('mur',mur,'default faces err (nr=4,8,16):',['%.3g'%run(n,mur,False) for n in [4,8,16]],' log-mean theta source flux:',['%.2g'%run(n,mur,True) for n in [4,8]],' stokes:',['%.2g'%run(n,mur,'stokes') for n in [4,8,16]])
