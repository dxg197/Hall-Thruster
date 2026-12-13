"""Adversarial fuzz of push_open / trajectory_charge_transfers: face starts, ulp-off faces, theta wrap, walls."""
import numpy as np, collections, traceback
from hallcyl.mesh import CylindricalMesh
from hallcyl.xenon import XenonParticles, push_open
rng=np.random.default_rng(0)
fails=collections.Counter(); examples={}; worst=0.; total=0
def nudge(x,k):
    for _ in range(abs(k)): x=np.nextafter(x,np.inf if k>0 else -np.inf)
    return x
for trial in range(6000):
    nr,nt,nz=rng.integers(2,6),rng.integers(3,12),rng.integers(3,9)
    m=CylindricalMesh(int(nr),int(nt),int(nz),.03,.05,.03)
    r=rng.uniform(.03,.05);th=rng.uniform(0,2*np.pi);z=rng.uniform(0,.03)
    kind=[]
    if rng.random()<.5:
        r=nudge(m.r_edges_m[rng.integers(0,nr+1)],int(rng.integers(-2,3)));kind.append('r')
    if rng.random()<.5:
        th=nudge(rng.integers(0,nt+1)*m.dtheta_rad,int(rng.integers(-2,3)));kind.append('t')
    if rng.random()<.5:
        z=nudge(rng.integers(0,nz+1)*m.dz_m,int(rng.integers(-2,3)));kind.append('z')
    r=min(max(r,.03),.05);z=min(max(z,0.),.03);th=float(np.mod(th,2*np.pi))
    scale=10.**rng.uniform(-3,5)
    v=rng.normal(0,scale,3)
    for c in range(3):
        if rng.random()<.15:v[c]=0.
    dt=10.**rng.uniform(-11,-7)
    E=np.zeros(m.shape+(3,));B=np.zeros(m.shape+(3,))
    if rng.random()<.5:E[:]=rng.normal(0,3e4,3);B[:]=rng.normal(0,.02,3)
    p=XenonParticles([[r,th,z]],[v],[1e9],[int(rng.integers(0,2)) if rng.random()<.2 else 1])
    total+=1
    try:
        out,ev,s=push_open(p,m,E,B,dt,max_cell_crossing=1.)
        worst=max(worst,s['max_continuity_residual_C']/(1e9*1.602e-19))
        if s['max_continuity_residual_C']>1e-6*1e9*1.602e-19:
            fails['continuity']+=1;examples.setdefault('continuity',(m.shape,[r,th,z],v.tolist(),dt,kind))
    except ValueError as e:
        if 'transit' in str(e):continue
        key='ValueError:'+str(e)[:50];fails[key]+=1;examples.setdefault(key,(m.shape,[r,th,z],v.tolist(),dt,kind,bool(E.any())))
    except Exception as e:
        key=type(e).__name__+':'+str(e)[:60];fails[key]+=1;examples.setdefault(key,(m.shape,[r,th,z],v.tolist(),dt,kind,bool(E.any())))
print('trials',total,'worst continuity/q',worst)
for k,v in fails.items():print(v,k);print('   ',repr(examples[k]))
