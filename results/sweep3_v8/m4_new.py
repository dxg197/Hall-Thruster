"""Source null inside iron: ratio = |b|/|source_cells| is unbounded when the source's cell average passes through zero."""
import inspect, textwrap, numpy as np
import hallcyl.material_magnetics as MM
from hallcyl.material_magnetics import *
from hallcyl.mesh import CylindricalMesh
from hallcyl.windings import CircularWinding
from scipy.optimize import brentq

src = textwrap.dedent(inspect.getsource(NativeMagnetostaticSolver.solve))
OLD = "b=b+ratio*source_correction"
ns = dict(MM.__dict__); exec(src.replace(OLD, "b=b+source_correction"), ns); solve_unit = ns['solve']
ns2 = dict(MM.__dict__); exec(src.replace(OLD, "b=b+ratio*source_correction;self._ratio=ratio.max(-1)"), ns2); solve_ship = ns2['solve']

mesh = CylindricalMesh(12, 6, 15, .02, .08, .06)
inner = CircularWinding(.012, .03, 100, wire_radius_m=3e-4); outer = CircularWinding(.095, .03, 100, wire_radius_m=3e-4)
u1 = winding_source_fields(mesh, [inner], [1.]); u2 = winding_source_fields(mesh, [outer], [1.])
mask = core_region_mask(mesh, (.04, .06), (.02, .04))
cell = (5, 0, 7)                                    # r=.0475, z=.030 (coil plane), inside the iron block
assert mask[cell]
def cellavg(I1):
    f = {k: I1*u1.face_normal_B_T[k]+u2.face_normal_B_T[k] for k in u1.face_normal_B_T}
    return MM._cell_vectors_from_normal_faces(f)[cell]
I0 = brentq(lambda I: cellavg(I)[2], .1, 100.)
print('inner-coil current that puts the source cell-average null in iron cell', cell, ':', I0, 'A (outer coil 1 A, 100 turns each)')
solver = NativeMagnetostaticSolver(mesh)
for material, label in ((SaturatingMaterial(relative_permeability_initial=100), 'saturating mu_r=100'),):
    for d in (.2, .05, .01, 1e-3, 1e-5, 1e-8, 0.):
        I1 = I0*(1+d)
        source = I1*u1.magnetic_rtheta_z_T+u2.magnetic_rtheta_z_T
        faces = {k: I1*u1.face_normal_B_T[k]+u2.face_normal_B_T[k] for k in u1.face_normal_B_T}
        nb = max(abs(faces[k]).max() for k in faces)
        row = f'I1=I0*(1+{d:g}): src cell-avg |B|={np.linalg.norm(cellavg(I1)):.2e} T, src point |B|={np.linalg.norm(source[cell]):.2e} T (max face {nb:.2e}) | '
        for name, fn in (('shipped', solve_ship), ('ratio=1', solve_unit)):
            try:
                res = fn(solver, source, material, mask, 293.15, source_face_B_T=faces)
                b = res.magnetic_rtheta_z_T
                face_max = max(abs(res.face_flux_Wb['z'][cell[0], cell[1], cell[2]:cell[2]+2]/mesh.axial_face_areas_m2[cell[0]]).max(),
                               abs(res.face_flux_Wb['r'][cell[0]:cell[0]+2, cell[1], cell[2]]/mesh.radial_face_areas_m2[cell[0]:cell[0]+2]).max())
                extra = f' ratio={solver._ratio[cell]:.3g}' if name == 'shipped' else ''
                row += f'{name}: cell |B|={np.linalg.norm(b[cell]):.3e} T (cell faces max {face_max:.2e}), max|B| in core={np.linalg.norm(b,axis=-1)[mask].max():.3e}, mu_r={res.permeability_H_m[cell]/MU0:.1f}, its={res.metadata["nonlinear_iterations"]},E={res.energy_J:.3e}J{extra} | '
            except Exception as e:
                row += f'{name}: {type(e).__name__}: {e} | '
        print(row)
