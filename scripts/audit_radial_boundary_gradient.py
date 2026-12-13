"""Check native FV reconstruction at insulating radial boundaries.

The smooth prescribed phi has constant axial terminal values and exactly
zero radial current at both walls for the chosen tilted conductivity tensor.
Its radial electric field is nonzero at each wall. This tests consistency of
the flux construction, not stability or convergence of a nonlinear device.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from hallcyl.constants import ME, QE
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent, electron_conductivity


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'sample_results/v5_numerics/initial_current_spatial'


def main():
    density=1e17; nu=2e7; B0=np.array([.01,0.,.003]); Va=100.
    sigma=electron_conductivity(np.array(density),np.array(nu),B0)
    ratio=sigma[0,2]/sigma[0,0]
    rows=[]
    for shape in [(3,8,8),(6,16,16),(12,32,32)]:
        mesh=CylindricalMesh(*shape,.03,.05,.03)
        faces=HybridElectronCurrent(mesh).faces
        width=.02; length=.03
        def fields(pos):
            u=(pos[...,0]-.03)/width;s=pos[...,2]/length
            f=width*(2*u**3-3*u*u+u);fp=6*u*u-6*u+1
            h=1-3*s*s+2*s**3;hp=(-6*s+6*s*s)/length;hpp=(-6+12*s)/length**2
            phi=Va*(h-ratio*f*hp)
            grad=np.stack([-Va*ratio*fp*hp,np.zeros_like(u),Va*(hp-ratio*f*hpp)],axis=-1)
            return phi,grad
        phi, cell_true_gradient=fields(mesh.centers)
        _, face_true_gradient=fields(faces.positions_rtheta_z)
        bg=faces.boundary_gradient(Va,0.)
        bc=np.stack([op@bg for op in faces.reconstruct],axis=1)
        bc[faces.anode|faces.cathode,:2]=0.
        gradient=np.stack([op@phi.ravel() for op in faces.grad_face],axis=1)+bc
        B=np.broadcast_to(B0,mesh.shape+(3,))
        sf=electron_conductivity(np.full(faces.nfaces,density),np.full(faces.nfaces,nu),faces.vector_faces(B))
        numerical=-np.einsum('ij,ij->i',sf[np.arange(faces.nfaces),faces.axis,:],gradient)
        numerical[faces.radial_boundary]=0.
        true=-np.einsum('ij,ij->i',sigma[faces.axis,:],face_true_gradient)
        volume_weight=faces.area*faces.distance
        active=~faces.radial_boundary
        error=numerical-true
        reconstructed=faces.cell_gradient(phi,Va,0.)
        nearwall=np.zeros(mesh.shape,dtype=bool);nearwall[[0,-1],:,:]=True
        er_error=(-reconstructed[...,0]+cell_true_gradient[...,0])[nearwall]
        adjacent_axial=(faces.axis==2)&((np.isclose(faces.positions_rtheta_z[:,0],mesh.r_centers_m[0]))|
                                                     (np.isclose(faces.positions_rtheta_z[:,0],mesh.r_centers_m[-1])))
        rows.append({'mesh':list(shape),
                     'exact_wall_normal_current_max_A_m2':float(np.max(np.abs(true[faces.radial_boundary]))),
                     'exact_wall_radial_electric_field_max_abs_V_m':float(np.max(np.abs(face_true_gradient[faces.radial_boundary,0]))),
                     'reconstructed_wall_adjacent_cell_Er_max_abs_V_m':float(np.max(np.abs(reconstructed[...,0][nearwall]))),
                     'wall_adjacent_cell_Er_error_max_V_m':float(np.max(np.abs(er_error))),
                     'wall_adjacent_axial_face_radial_gradient_error_max_V_m':float(np.max(np.abs((gradient-face_true_gradient)[adjacent_axial,0]))),
                     'all_active_face_current_error_relative_l2':float(np.sqrt(np.sum(volume_weight[active]*error[active]**2)/np.sum(volume_weight[active]*true[active]**2))),
                     'radial_boundary_gradient_rows_zero_and_unused_for_reconstruction':True})
    report={'scope':'Flux consistency audit using an analytic smooth potential; no full PDE solve and no device validation',
            'potential_V':'100*(h(z)-a*f(r)*dh_dz), h=1-3s^2+2s^3, s=z/L; f=w*(2u^3-3u^2+u), u=(r-ri)/w; a=sigma_rz/sigma_rr',
            'insulating_bc':'f=0 and df/dr=1 at each radial wall imply sigma_rr*dphi/dr+sigma_rz*dphi/dz=0 exactly',
            'terminal_bc':'dh/dz=0 at z=0,L gives phi=100 and phi=0 constant over each axial plane',
            'density_m3':density,'collision_frequency_s_1':nu,'B_rtheta_z_T':B0.tolist(),
            'hall_parameter':float(QE*np.linalg.norm(B0)/(ME*nu)),
            'sigma_rz_over_sigma_rr':float(ratio),'records':rows,
            'source_hashes':{name:sha256((ROOT/name).read_bytes()).hexdigest() for name in
                ['src/hallcyl/open_transport.py','scripts/audit_radial_boundary_gradient.py']},
            'interpretation':'Radial boundary D rows are zero, but those rows are excluded from cell_average. The wall-adjacent cell radial field is reconstructed from the nearest interior radial face and is nonzero. Prescribing the boundary flux directly does not impose Er=0 on the adjacent cells. Near-wall transverse reconstruction is only first order; strong anisotropy can amplify that truncation error.'}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'radial_boundary_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
