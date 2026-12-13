"""Solved core field with Stokes face-average sources vs v0.7 face-centre samples (device magnetic mesh refinement)."""
import json,numpy as np
import hallcyl.device as D
from hallcyl.windings import fields_from_currents
from hallcyl.material_magnetics import magnetic_face_positions
from hallcyl.current_graph import illustrative_conservative_currents
raw=json.load(open('configs_device/boundary_current_v7.json'))
for nr,nz in ((16,20),(24,30),(32,40)):
    cfg=D.DeviceConfig(**{**raw,'magnetic_nr':nr,'magnetic_nz':nz});mg=D.DeviceMagnetics(cfg);m=mg.mesh
    pos=magnetic_face_positions(m)
    coil_pts={k:fields_from_currents(mg.coils,np.ones(len(mg.coils)),p.reshape(-1,3),interior='uniform_current')[0][:,i].reshape(p.shape[:-1]) for i,(k,p) in enumerate(pos.items())}
    I=illustrative_conservative_currents(mg.current_graph.faces,terminal_current_A=5.,hall_loop_current_A=.3)
    free,stokes=mg.current_graph.field_with_faces(I,m)
    graph_pts={k:mg.current_graph.field(I,p).magnetic_rtheta_z_T[...,i] for i,(k,p) in enumerate(pos.items())}
    src=mg.unit.magnetic_rtheta_z_T*2.+free.magnetic_rtheta_z_T
    out={}
    for name,faces in (('stokes',{k:mg.unit.face_normal_B_T[k]*2.+stokes[k] for k in stokes}),('point',{k:coil_pts[k]*2.+graph_pts[k] for k in stokes})):
        res=mg.solver.solve(src,mg.material,mg.core,300.,source_face_B_T=faces,rtol=2e-8);out[name]=res
    core=mg.core;b1,b2=out['stokes'].magnetic_rtheta_z_T,out['point'].magnetic_rtheta_z_T
    rel=lambda mask:np.linalg.norm((b1-b2)[mask])/np.linalg.norm(b1[mask])
    print(f'magnetic mesh {nr}x{cfg.ntheta}x{nz}: core cells {int(core.sum())}, |dB|/|B| core {rel(core):.3e}, non-core {rel(~core):.3e}; Btheta core rel {np.linalg.norm((b1-b2)[core][:,1])/max(np.linalg.norm(b1[core][:,1]),1e-30):.3e}',flush=True)
