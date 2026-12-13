import sys, numpy as np
sys.path.insert(0,'scripts')
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent
from hallcyl.constants import QE, ME
def state(mesh, B=(.01,0.,.003), nu=1e8, n=1e17, T=5., jz=0.):
    s=mesh.shape
    return (np.full(s,n),np.full(s,T),np.full(s,nu),np.broadcast_to(B,s+(3,)).copy(),
            np.concatenate([np.zeros(s+(2,)),np.full(s+(1,),jz)],axis=-1))
