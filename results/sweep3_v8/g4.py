import sys,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from transport_common import *
mesh=CylindricalMesh(6,8,16,.03,.05,.03)
for rec,Bv in (('legacy',(.01,0,0)),('compatible_corner',(.01,0,0))):
  for beta in (1e3,1e4,1e5):
    n,T,nu,B,Ji=state(mesh,B=Bv,nu=QE*np.linalg.norm(Bv)/ME/beta)
    s=HybridElectronCurrent(mesh,reconstruction=rec);sysm=s.assemble(n,T,nu,B,Ji,300.,0.)
    md=s.solve_assembled(sysm,linear_solver='gmres',preconditioner='ilu').metadata['linear_solver']
    print(rec,beta,md['used_fallback'],md['iterations'],md.get('gmres_accepted_before_tolerance'),md.get('gmres_stagnated'))
