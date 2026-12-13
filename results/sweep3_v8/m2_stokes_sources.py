"""Stokes faces orientation, winding_source_fields branches, _OffsetMesh, FreeCurrentField."""
import numpy as np, time
from hallcyl.mesh import CylindricalMesh
from hallcyl.material_magnetics import (stokes_source_faces, magnetic_edge_quadrature, stokes_face_fields, winding_source_fields,
    NativeCurrentPath, FreeCurrentField, _face_areas, _flux_divergence, _cell_vectors_from_normal_faces, NativeMagnetostaticSolver)
from hallcyl.windings import CircularWinding, MU0, fields_from_currents
from hallcyl.device import _OffsetMesh

m = CylindricalMesh(4, 6, 5, .02, .06, .05)
print('--- A. general analytic A with all components; compare with dense face averages of curl A ---')
def A(p):
    r, t, z = p[..., 0], p[..., 1], p[..., 2]
    return np.stack([np.sin(30*z)*np.cos(t)*r*20, r*r*z*300+np.sin(2*t)*r, np.cos(2*t+1)*r*40*np.exp(10*z)], -1)
def B(p):
    r, t, z = p[..., 0], p[..., 1], p[..., 2]
    Ar = np.sin(30*z)*np.cos(t)*r*20; At = r*r*z*300+np.sin(2*t)*r; Az = np.cos(2*t+1)*r*40*np.exp(10*z)
    dAz_dt = -2*np.sin(2*t+1)*r*40*np.exp(10*z); dAt_dz = r*r*300
    dAr_dz = 30*np.cos(30*z)*np.cos(t)*r*20; dAz_dr = np.cos(2*t+1)*40*np.exp(10*z)
    drAt_dr = 3*r*r*z*300+2*np.sin(2*t)*r; dAr_dt = -np.sin(30*z)*np.sin(t)*r*20
    return np.stack([dAz_dt/r-dAt_dz, dAr_dz-dAz_dr, (drAt_dr-dAr_dt)/r], -1)
f = stokes_source_faces(m, lambda p, axis: A(p)[..., axis])
g, w = np.polynomial.legendre.leggauss(12); g = .5*(g+1); w = .5*w
re, te, ze = m.r_edges_m, m.theta_edges_rad, m.z_edges_m
# r faces
T = te[:-1, None]+m.dtheta_rad*g; Z = ze[:-1, None]+m.dz_m*g; R = re[:-1, None]+m.dr_m*g
P = np.stack(np.broadcast_arrays(re[:, None, None, None, None], T[None, :, :, None, None], Z[None, None, None, :, :]), -1)
ref_r = np.einsum('ijakb,a,b->ijk', B(P)[..., 0], w, w)
P = np.stack(np.broadcast_arrays(R[:, :, None, None, None], te[None, None, 1:, None, None], Z[None, None, None, :, :]), -1)
ref_t = np.einsum('iajkb,a,b->ijk', B(P)[..., 1], w, w)
P = np.stack(np.broadcast_arrays(R[:, :, None, None, None], T[None, None, :, :, None], ze[None, None, None, None, :]), -1)
ref_z = np.einsum('iajbk,a,b->ijk', B(P)[..., 2]*P[..., 0], w, w)/m.r_centers_m[:, None, None]
for k, ref in (('r', ref_r), ('theta', ref_t), ('z', ref_z)):
    print(k, 'max rel err', np.abs(f[k]-ref).max()/np.abs(ref).max())

print('--- B. mixed circular+path branch vs all-circular branch ---')
coil = CircularWinding(.04, .02, 10, wire_radius_m=1.5e-3)   # wire inside the mesh; a corner near/inside
m2 = CylindricalMesh(4, 6, 4, .036, .044, .008)
coil2 = CircularWinding(.04, .004, 2, wire_radius_m=1.5e-3)
path = NativeCurrentPath([[.05, 0, 0.], [.05, 0., .01]], .002)
t = time.time(); a = winding_source_fields(m2, [coil2], [1.3]); ta = time.time()-t
t = time.time(); b = winding_source_fields(m2, [coil2, path], [1.3, 0.]); tb = time.time()-t
print('cell B max abs diff', np.abs(a.magnetic_rtheta_z_T-b.magnetic_rtheta_z_T).max(), 'scale', np.abs(a.magnetic_rtheta_z_T).max(), f'times {ta:.2f}s {tb:.2f}s')
for k in a.face_normal_B_T:
    print(' face', k, 'max abs diff', np.abs(a.face_normal_B_T[k]-b.face_normal_B_T[k]).max(), 'scale', np.abs(a.face_normal_B_T[k]).max())
print('--- B2. mixed branch: currents length mismatch / quadrature options ---')
try:
    r = winding_source_fields(m2, [coil2, path], [1.3]); print('mismatched currents (2 windings, 1 current) ACCEPTED silently; path ignored')
except Exception as e: print('mismatch raises', type(e).__name__, e)
try:
    r = winding_source_fields(m2, [coil2], [1.3, 5.]); print('all-circular mismatch accepted')
except Exception as e: print('all-circular mismatch raises', type(e).__name__, e)
try:
    r = winding_source_fields(m2, [coil2, path], [1.3, 1.], n_phi=1024); print('n_phi accepted in mixed')
except Exception as e: print('mixed + n_phi raises', type(e).__name__, e)
try:
    r = winding_source_fields(m2, [coil2, path], [1.3, float('nan')]); print('NaN current accepted in mixed branch; finite faces?', all(np.all(np.isfinite(v)) for v in r.face_normal_B_T.values()))
except Exception as e: print('mixed NaN raises', type(e).__name__, e)

print('--- C. _OffsetMesh: FreeCurrentField on offset mesh equals shifted evaluation ---')
pm = CylindricalMesh(3, 8, 8, .03, .05, .03); off = .02
om = _OffsetMesh(pm, off)
print('z_edges', om.z_edges_m[[0, -1]], 'z_centers', om.z_centers_m[[0, -1]], 'centers z', om.centers[0, 0, [0, -1], 2], om.centers_rtheta_z[0, 0, [0, -1], 2])
rng = np.random.default_rng(1); j = rng.normal(size=pm.shape+(3,))*1e4
mag = CylindricalMesh(6, 8, 8, .005, .085, .08)
c1, n1 = FreeCurrentField(om).field_with_faces(j, mag)
tg = mag.centers_rtheta_z.copy(); tg[..., 2] -= off
c2 = FreeCurrentField(pm).field(j, tg)
print('offset-mesh B vs shifted-target B: max abs diff', np.abs(c1.magnetic_rtheta_z_T-c2.magnetic_rtheta_z_T).max(), 'scale', np.abs(c2.magnetic_rtheta_z_T).max())
# default-target path of FreeCurrentField(om).field(j): targets None -> self.mesh.centers_rtheta_z (offset) ok
c3 = FreeCurrentField(om).field(j); c4 = FreeCurrentField(pm).field(j)
print('self-target field identical under offset:', np.abs(c3.magnetic_rtheta_z_T-c4.magnetic_rtheta_z_T).max())
# source-mesh Stokes faces on the offset mesh itself (target_mesh=None): uses om.r_edges/theta/z_edges
c5, n5 = FreeCurrentField(om).field_with_faces(j); c6, n6 = FreeCurrentField(pm).field_with_faces(j)
print('own-mesh Stokes faces identical under offset:', max(np.abs(n5[k]-n6[k]).max() for k in n5), 'scale', max(np.abs(n6[k]).max() for k in n6))
