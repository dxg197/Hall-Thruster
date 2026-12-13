"""Uniform plasma, uniform tilted B=(.01,0,.003), insulating walls, 300 V.  Axisymmetric => E_theta=0, Hall current is
purely azimuthal, so axial current must cross B:  J_z = sigma_eff E_z with J_r=0:
sigma_eff = sigma_perp*sigma_par/(sigma_perp+(sigma_par-sigma_perp) b_r^2)  (1-D channel estimate, ignores electrode end layers)."""
from transport_common import *
Bv=(.01,0.,.003);bn=np.array(Bv)/np.linalg.norm(Bv)
for beta in (30.,100.,1e3):
    nu=QE*np.linalg.norm(Bv)/ME/beta;s0=1e17*QE**2/(ME*nu);sp=s0/(1+beta**2)
    seff=sp*s0/(sp+(s0-sp)*bn[0]**2)
    I1d=seff*300/.03*np.pi*(.05**2-.03**2)
    print(f'beta={beta:.0e}: sigma0={s0:.3e} sigma_perp={sp:.3e} 1-D insulated-channel estimate Ia={I1d:.4e} A')
    for lv in ((4,3,8),(8,3,16),(16,3,32),(32,3,64)):
        mesh=CylindricalMesh(*lv,.03,.05,.03);row=f'   {lv}: '
        for name,rec,o in (('legacy','legacy',None),('bc','boundary_constrained',None),('compat(stab=1,default)','compatible_corner',{}),
                           ('compat(stab=.25)','compatible_corner',dict(stabilization=.25)),('compat(stab=0)','compatible_corner',dict(stabilization=0.))):
            n,T,nu_,B,Ji=state(mesh,B=Bv,nu=nu,T=0.)
            s=HybridElectronCurrent(mesh,reconstruction=rec,compatible_options=o)
            r=s.solve_assembled(s.assemble(n,T,nu_,B,Ji,300.,0.))
            row+=f'{name}={r.anode_current_A:.4e} ({r.anode_current_A/I1d:.2f}x) '
        print(row)
