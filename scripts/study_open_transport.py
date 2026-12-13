"""Manufactured spatial convergence of the released electrical transport."""
from pathlib import Path
import hashlib,json
import numpy as np
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent,electron_conductivity


def run(output='sample_results/v5_numerics/open_transport_spatial_v5.json'):
    rows=[]
    for name,b in [('unmagnetized',(0.,0.,0.)),('radial',(.01,0.,0.)),('tilted',(.01,0.,.003))]:
        errors=[]
        for level in (1,2,4):
            m=CylindricalMesh(3*level,8*level,6*level,.03,.05,.03)
            s=HybridElectronCurrent(m);f=s.faces
            r,theta,z=f.positions_rtheta_z.T
            a=np.pi*(r-m.r_inner_m)/(m.r_outer_m-m.r_inner_m);beta=np.pi*z/m.length_m
            grad=np.stack([-2*np.pi/(m.r_outer_m-m.r_inner_m)*np.sin(a)*np.cos(2*theta)*np.sin(beta),
                -4/r*np.cos(a)*np.sin(2*theta)*np.sin(beta),
                -30/m.length_m+2*np.pi/m.length_m*np.cos(a)*np.cos(2*theta)*np.cos(beta)],axis=-1)
            face_b=np.broadcast_to(b,(f.nfaces,3)).copy()
            sigma=electron_conductivity(np.full(f.nfaces,1e17),np.full(f.nfaces,1e8),face_b)
            j=np.einsum('...ij,...j->...i',sigma,grad)
            flux=j[np.arange(f.nfaces),f.axis]*f.area
            current=s.solve(np.full(m.shape,1e17),np.full(m.shape,5.),np.full(m.shape,1e8),
                np.broadcast_to(b,m.shape+(3,)),np.zeros(m.shape+(3,)),30.,ion_face_current_A=f.split(flux))
            r,theta,z=np.moveaxis(m.centers,-1,0)
            exact=30*(1-z/m.length_m)+2*np.cos(np.pi*(r-m.r_inner_m)/(m.r_outer_m-m.r_inner_m))*np.cos(2*theta)*np.sin(np.pi*z/m.length_m)
            error=m.volume_weighted_l2(current.potential_V-exact);errors.append(error)
        rows.append({'case':name,'native_B_T':b,'grid_shapes':[[3*l,8*l,6*l] for l in (1,2,4)],
                     'rms_potential_error_V':errors,'successive_error_ratios':(np.array(errors[:-1])/errors[1:]).tolist()})
    root=Path(__file__).resolve().parents[1]
    report={'scope':'manufactured steady electrical-conductivity PDE; not plasma or physical-magnetic validation',
        'source':'analytic ion-face source balances the prescribed conductivity and exact potential',
        'exact_phi':'30*(1-z/L)+2*cos(pi*(r-ri)/(ro-ri))*cos(2theta)*sin(pi*z/L)',
        'interpretation':'unmagnetized and radial-field near-second-order; tilted full-Hall approximately first-order must be distinguished',
        'runs':rows,'source_sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__),root/'src/hallcyl/open_transport.py')}}
    destination=Path(output);destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':run()
