"""Interior start whose drift END lands 1 ulp below an interior face: floor() cell and crossing-time test disagree -> abort."""
import numpy as np
from hallcyl.mesh import CylindricalMesh
from hallcyl.xenon import XenonParticles, push_open
m=CylindricalMesh(2,4,7,.03,.05,.03);dz=m.dz_m;zero=np.zeros(m.shape+(3,));target=np.nextafter(3*dz,0);rng=np.random.default_rng(0);found=0;tried=0
while found<3 and tried<200000:
    tried+=1;vz=rng.uniform(50,500);dt=rng.uniform(1e-9,5e-9);z0=target-vz*dt
    for z in (z0,np.nextafter(z0,0),np.nextafter(z0,1)):
        if z+vz*dt==target:
            try:push_open(XenonParticles([[.04,.4,z]],[[0.,0.,vz]],[1e9],[1]),m,zero,zero,dt);print('ok',z,vz,dt)
            except RuntimeError as e:found+=1;print(f'CRASH start z={z!r} (interior, {(3*dz-z)/dz:.2e} cells from face) vz={vz!r} dt={dt!r} -> {e}')
            break
print('constructed candidates tried',tried)
