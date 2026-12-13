"""Exact radial-face start with v_r == 0 (pure azimuthal/axial velocity): push_open aborts when floor() puts the start in the lower cell."""
import numpy as np
from hallcyl.mesh import CylindricalMesh
from hallcyl.xenon import XenonParticles, push_open, cell_indices
count=0;total=0
for (ri,ro) in [(.03,.05),(.02,.08),(.04,.05),(.035,.05)]:
    for nr in range(2,13):
        m=CylindricalMesh(nr,8,4,ri,ro,.03);zero=np.zeros(m.shape+(3,))
        for k in range(1,nr):
            r=float(m.r_edges_m[k]);total+=1
            cell=int(np.unravel_index(cell_indices(m,np.array([[r,.4,.01]])),m.shape)[0][0])
            try:push_open(XenonParticles([[r,.4,.01]],[[0.,300.,0.]],[1e9],[1]),m,zero,zero,2e-9)
            except RuntimeError as e:
                count+=1
                if count<=6:print(f'CRASH annulus {ri}-{ro} nr={nr} r=r_edges[{k}]={r!r} v=(0,300,0) dt=2e-9: floor-cell={cell} -> {e}')
print(f'{count} of {total} exact interior radial-face starts with v_r=0 abort')
