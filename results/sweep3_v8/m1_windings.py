"""Windings: elliptic fallback, near-axis series, interior, vs brute-force references."""
import numpy as np, warnings
from scipy.integrate import quad
from scipy.special import ellipk, ellipe
from hallcyl.windings import CircularWinding, MU0
import hallcyl.windings as W

def brute(a, turns, r, dz):
    """Independent adaptive quadrature of Biot-Savart / A (half period, symmetric)."""
    pre = MU0*turns*a/(4*np.pi)
    d2 = lambda p: (r-a)**2+dz**2+2*a*r*(1-np.cos(p))
    kw = dict(epsabs=0, epsrel=1e-13, limit=2000, points=[0.0])
    br = 2*pre*quad(lambda p: dz*np.cos(p)/d2(p)**1.5, 0, np.pi, **kw)[0]
    bz = 2*pre*quad(lambda p: (a-r*np.cos(p))/d2(p)**1.5, 0, np.pi, **kw)[0]
    at = 2*pre*quad(lambda p: np.cos(p)/d2(p)**.5, 0, np.pi, **kw)[0]
    return br, bz, at

calls = {'n': 0}
orig = CircularWinding._elliptic
def counted(self, radius, dz):
    calls['n'] += radius.size
    return orig(self, radius, dz)
CircularWinding._elliptic = counted

print('--- A. elliptic fallback near a thin wire (default rtol) ---')
for turns in (7, -7):
    w = CircularWinding(.1, .02, turns, wire_radius_m=2e-5)
    for (dr, dz) in [(3e-5, 0.), (0., 3e-5), (-2.5e-5, 1e-5), (5e-5, -5e-5), (1e-4, 0)]:
        calls['n'] = 0
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            b, a = w.field_per_amp([.1+dr, 0.3, .02+dz])
            ref = brute(.1, turns, .1+dr, dz)
        err = [abs(b[0]-ref[0])/max(abs(ref[1]),abs(ref[0])), abs(b[2]/ref[1]-1), abs(a[1]/ref[2]-1)]
        print(f'turns={turns:+d} dr={dr:+.1e} dz={dz:+.1e} elliptic_pts={calls["n"]} relerr Br,Bz,A = {err[0]:.1e} {err[1]:.1e} {err[2]:.1e}')

print('--- B. tight rtol forces the fallback away from the wire: accuracy vs requested rtol ---')
w = CircularWinding(.03, .012, 5, wire_radius_m=3e-4)
for r in (1.5e-4*.03, 3e-4*.03, 1e-3*.03, 1e-2*.03, .5*.03):
    for dz in (.004, .3):
        calls['n'] = 0
        b, a = w.field_per_amp([r, 0, .012+dz], rtol=1e-13)
        # high-accuracy reference: on-axis Taylor series to O(r^6) is not available; use long double series of the integrand in mp-free way -> brute quad
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); ref = brute(.03, 5, r, dz)
        print(f'r/a={r/.03:.1e} dz={dz} elliptic_pts={calls["n"]} relerr Br={abs(b[0]/ref[0]-1):.1e} Bz={abs(b[2]/ref[1]-1):.1e} A={abs(a[1]/ref[2]-1):.1e}')

print('--- C. near-axis series (threshold 1e-4): claimed O((r/s)^4)~1e-16; Br has only the leading term ---')
for dz in (.001, .01, .03):
    s = np.hypot(.03, dz)
    for f in (0.5e-4, 0.999e-4, 1.001e-4):
        r = f*s
        b, a = w.field_per_amp([r, 0, .012+dz])
        # exact series including next order: Br = -r/2 B0' + r^3/16 B0'''
        c = MU0*5*.03**2/2; S = .03**2+dz**2
        B0p = -3*c*dz*S**-2.5; B0ppp = 3*c*dz*S**-4.5*(15*.03**2-20*dz**2)
        br_ref = -r/2*B0p + r**3/16*B0ppp
        print(f'dz={dz} r/scale={f:.4e} Br={b[0]:.15e} two-term series={br_ref:.15e} rel diff={b[0]/br_ref-1:+.2e}')
print('predicted jump at threshold: (r^2/8)(15a^2-20z^2)/s^2 ->', [(1e-8/8)*(15*.03**2-20*dz**2)/(.03**2+dz**2) for dz in (.001,.01,.03)])

print('--- D. does the existing "capped vs full" test compare elliptic with elliptic? ---')
coil = CircularWinding(.03, .012, 200, wire_radius_m=.0004)
calls['n'] = 0; coil.field_per_amp([.0307, 0, .012], n_phi=32, max_n_phi=64, rtol=1e-12); print('capped elliptic pts', calls['n'])
calls['n'] = 0; coil.field_per_amp([.0307, 0, .012], rtol=1e-12, max_n_phi=1 << 20); print('full elliptic pts', calls['n'])

print('--- E. interior uniform_current: jump at wire centre between approach directions; vs torus reference ---')
w = CircularWinding(.04, 0., 1, wire_radius_m=4e-4)
eps = 1e-9
pts = np.array([[.04+eps, 0, 0], [.04-eps, 0, 0], [.04, 0, eps], [.04, 0, -eps], [.04, 0, 0]])
b, a = w.field_per_amp(pts, interior='uniform_current')
scale = MU0/(2*np.pi*4e-4)
for p, bb, aa in zip(pts, b, a):
    print(f'pt r-R={p[0]-.04:+.0e} z={p[2]:+.0e}  Br={bb[0]:+.4e} Bz={bb[2]:+.4e} A={aa[1]:.8e}  (surface self field {scale:.3e})')
