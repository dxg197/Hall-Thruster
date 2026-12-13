"""Source-consistency correction scaled by a scalar |b|/|source| ratio: mixed normal+tangential field in iron.

Exact solution: radial manufactured H_free = 100/r through an iron shell (series reluctance, B_r = C/r, the
repository's own interface study) PLUS a uniform axial source B0 (psi unchanged; B_z = mu_r*B0 in the shell).
"""
import inspect, textwrap, numpy as np
import hallcyl.material_magnetics as MM
from hallcyl.material_magnetics import *
from hallcyl.material_magnetics import _cell_vectors_from_normal_faces
from hallcyl.mesh import CylindricalMesh

# variants of the solver with the ratio line replaced (text patch of the shipped source; nothing else changes)
src = textwrap.dedent(inspect.getsource(NativeMagnetostaticSolver.solve))
OLD = "b=b+ratio*source_correction"
assert OLD in src
def variant(new):
    ns = dict(MM.__dict__); exec(src.replace(OLD, new), ns); return ns['solve']
solve_unit = variant("b=b+source_correction")
solve_comp = solve_unit

def case(nr, B0, mur=50, material='linear'):
    mesh = CylindricalMesh(nr, 6, 25, .01, .09, .5)
    radial = mesh.centers_rtheta_z[..., 0]
    source = np.zeros(mesh.shape+(3,)); source[..., 0] = MU0*100/radial; source[..., 2] = B0
    faces = magnetic_face_positions(mesh)
    normal = {'r': MU0*100/faces['r'][..., 0], 'theta': np.zeros(faces['theta'].shape[:-1]), 'z': np.full(faces['z'].shape[:-1], B0)}
    mask = (radial >= .04) & (radial <= .06)
    law = TabulatedBHMaterial([0, 1e8], [[0, mur*MU0*1e8]], [300], source='linear analytic interface fixture')
    den = np.log(.04/.01)+np.log(.09/.06)+np.log(.06/.04)/mur
    coefficient = MU0*100*np.log(.09/.01)/den
    rr = mesh.r_centers_m
    resistance = np.log(np.minimum(rr, .04)/.01)+np.log(np.maximum(np.minimum(rr, .06), .04)/.04)/mur+np.log(np.maximum(rr, .06)/.06)
    bv = (100*np.log(rr/.01)-coefficient/MU0*resistance)[:, None]
    out = {}
    use = mask & (abs(mesh.centers_rtheta_z[..., 2]-.25) < .01)
    for name, fn in (('shipped ratio', NativeMagnetostaticSolver.solve), ('ratio=1 (previous)', solve_unit), ('per-component', solve_comp)):
        res = fn(NativeMagnetostaticSolver(mesh), source, law, mask, 300, source_face_B_T=normal, boundary_correction_A={'z_start': bv, 'z_end': bv})
        b = res.magnetic_rtheta_z_T
        er = np.max(np.abs(b[..., 0][use]/(coefficient/radial[use])-1))
        ez = np.max(np.abs(b[..., 2][use]/(mur*B0)-1)) if B0 else 0.
        out[name] = (er, ez)
    return out

for B0, MUR in ((0., 50), (1e-2, 50), (1e-2, 1000), (1e-3, 1000)):
    for nr in (16, 32):
        o = case(nr, B0, MUR)
        print(f'mu_r={MUR} B0={B0:g} T nr={nr}: max rel error of core B_r (and B_z): ' + '; '.join(f'{k}: {v[0]:.3e} ({v[1]:.1e})' for k, v in o.items()))
print('source B_r at core centre ~', MU0*100/.05, 'T; exact core B_r ~ 1.22x that; B_z exact = 50*B0')
