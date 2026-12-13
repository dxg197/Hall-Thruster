"""rtol tighter than the quadrature's roundoff floor silently switches to the elliptic closed form, which is LESS accurate near the axis."""
import numpy as np
from hallcyl.windings import CircularWinding, MU0
w = CircularWinding(.03, .012, 5, wire_radius_m=3e-4); a = .03; dz = .004; S = a*a+dz*dz; c = MU0*5*a*a/2
calls = {'n': 0}; orig = CircularWinding._elliptic
def counted(self, r, z): calls['n'] += r.size; return orig(self, r, z)
CircularWinding._elliptic = counted
B0 = c*S**-1.5; B0pp = 3*c*(4*dz*dz-a*a)*S**-3.5; B0p = -3*c*dz*S**-2.5; B0ppp = 3*c*dz*S**-4.5*(15*a*a-20*dz*dz)
for f in (1.2e-4, 1.5e-4, 2e-4, 4e-4):
    r = f*np.sqrt(S)
    ref_A = r*B0/2-r**3*B0pp/16; ref_Br = -r/2*B0p+r**3/16*B0ppp       # axis series, truncation O((r/s)^4) ~ 1e-15
    for rtol in (1e-8, 1e-13):
        calls['n'] = 0; b, A = w.field_per_amp([r, 0, .012+dz], rtol=rtol)
        print(f'r/scale={f:.1e} rtol={rtol:g}: elliptic fallback used={bool(calls["n"])}  rel err A_theta={abs(A[1]/ref_A-1):.1e}  B_r={abs(b[0]/ref_Br-1):.1e}')
