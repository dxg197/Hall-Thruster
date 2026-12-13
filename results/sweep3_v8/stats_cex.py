"""CEX rate z-test: exchanged atoms vs sum_i w_i*nn*sigma*g*dt (one cell, cold neutrals, monoenergetic ions)."""
import numpy as np
from hallcyl.mesh import CylindricalMesh
from hallcyl.xenon import XenonParticles, charge_exchange, charge_exchange_cross_section, cell_indices
m=CylindricalMesh(2,3,3,.03,.05,.03);V=m.volumes_m3[0,0,0]
def run(wi,wn,Ni,Nn,dt,reps,seed,g=1.2e4):
    rng=np.random.default_rng(seed);tot=[];nl=0
    pos=np.tile([.034,.5,.004],(Ni+Nn,1));vel=np.zeros((Ni+Nn,3));vel[:Ni,2]=g
    w=np.r_[np.full(Ni,wi),np.full(Nn,wn)];ch=np.r_[np.ones(Ni),np.zeros(Nn)]
    p=XenonParticles(pos,vel,w,ch)
    sig=float(charge_exchange_cross_section(g,outside='endpoint')[0]);tau=Nn*wn/V*sig*g*dt
    for _ in range(reps):
        out,led=charge_exchange(p,m,dt,rng);tot.append(led['exchanged_atoms']);nl+=led['neutral_limited_events']
        assert led['atom_residual']==0 and abs(led['charge_residual_C'])<1e-9*p.charge_C
    tot=np.array(tot);exp=Ni*wi*(-np.expm1(-tau))
    print(f'wi/wn={wi/wn:g} Ni={Ni} Nn={Nn} tau={tau:.3g}: mean/expected={tot.mean()/exp:.4f} z={(tot.mean()-exp)/(tot.std(ddof=1)/np.sqrt(reps)):+.1f} neutral_limited/rep={nl/reps:.2f}')
nn=5e18
for wi,ratio,Ni,Nn,dt in [(1e9,1,40,40,2e-6),(1e9,1/25,40,40,None),(1e9,10,40,400,None),(1e9,100,8,800,None),(1e9,1000,4,4000,None)]:
    wn=wi/ratio
    if dt is None:
        sig=float(charge_exchange_cross_section(1.2e4,outside='endpoint')[0]);dt=.02/(Nn*wn/V*sig*1.2e4)
    run(wi,wn,Ni,Nn,dt,300,1)
