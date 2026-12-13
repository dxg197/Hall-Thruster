# Native cylindrical particles

## State, units, and scope

Version 0.3 makes cylindrical coordinates the primary particle representation. `src/hallcyl/particles.py` stores and advances

\[
 \mathbf q=(r,\theta,z),\qquad
 \mathbf v=(v_r,v_\theta,v_z).
\]

Radius and axial position are in meters; azimuth is in radians. All three velocity components are physical components in meters per second in the local orthonormal basis `(e_r,e_theta,e_z)`. In particular, `v_theta` is tangential speed, not angular speed: `dtheta/dt = v_theta/r`.

There is no stored Cartesian particle position and no Cartesian advancement inside the production module. Cartesian transformations appear in independent analytic tests, where they provide an external check on the native-coordinate formulas. A plotting or external-backend adapter may transform output at an explicit boundary without changing the primary cylindrical solver state.

The reflecting-domain helper is a numerical verification boundary model: full `2π` azimuth, specular cylindrical radial walls, and a periodic axial interval. It does not represent anode injection, ceramic-wall absorption, secondary emission, or an open plume. The separate native neutral-injection function prepares a physical inlet distribution; it is not automatically coupled into the closed periodic plasma example.

## Force and geometric motion are separate substeps

In native physical velocity components the force-free geometric terms are

\[
 \dot r=v_r,\quad \dot\theta=v_\theta/r,\quad
 \dot v_r=v_\theta^2/r,\quad
 \dot v_\theta=-v_rv_\theta/r.
\]

Consequently, holding `vr` and `vtheta` fixed while incrementing `r` and `theta` along straight coordinate lines is incorrect. Even an initially pure azimuthal force-free velocity produces increasing radius and changing local velocity components as the basis rotates.

The implementation separates a fixed-position Lorentz-force update from an exact native free drift. A symmetric driver can use a half force update, full drift, field deposition/solve at the new positions, and another half force update. Its force discretization and the plasma field update still require time-step convergence tests; exact free drift does not make the full electromagnetic trajectory exact.

The force helper is:

```python
v_new = local_boris_velocity(v, E, B, charge_to_mass, dt)
```

Here `E` and `B` also contain physical cylindrical components. The ordinary cross product is valid in this right-handed orthonormal local basis. With position fixed, the helper applies the electric half impulse, Boris magnetic rotation, and electric half impulse. It accepts one particle or batches, uniform or per-particle fields, and scalar or per-particle charge-to-mass ratio. Negative force-substep time is permitted for reversibility tests.

The Lorentz components are

\[
 \begin{aligned}
 F_r/q &= E_r+v_\theta B_z-v_zB_\theta,\\
 F_\theta/q &= E_\theta+v_zB_r-v_rB_z,\\
 F_z/q &= E_z+v_rB_\theta-v_\theta B_r.
 \end{aligned}
\]

Geometric velocity changes belong to the drift; adding them again during the local Boris update would double count them. Field gathering must return physical `E_theta`, including the appropriate `1/r` factor when differentiating potential. Angular coordinate derivatives are not interchangeable with physical field components.

## Exact native free drift

`free_drift_cylindrical(position, velocity, h)` applies

\[
\begin{aligned}
 r' &= \sqrt{(r+v_rh)^2+(v_\theta h)^2},\\
 \Delta\theta &= \operatorname{atan2}(v_\theta h,r+v_rh),\\
 \theta' &= (\theta+\Delta\theta)\bmod 2\pi,\\
 z' &= z+v_zh,\\
 v_r' &= \frac{rv_r+(v_r^2+v_\theta^2)h}{r'},\\
 v_\theta' &= \frac{rv_\theta}{r'},\qquad v_z'=v_z.
\end{aligned}
\]

This accounts for the finite rotation of the local basis. `atan2` also handles a large angular change correctly. The implementation uses `hypot` for the new radius. No wall policy or axial wrapping is applied by this helper.

The formulas conserve kinetic energy and axial angular momentum `M*r*vtheta` in force-free motion, up to floating-point error. They also reverse when the same helper advances the resulting state by `-h`. An exact endpoint on `r=0` is rejected because the local cylindrical basis is undefined there. The annular reflecting routine stops an inward trajectory at the positive inner radius before it can reach that singularity.

## First radial-wall event and remaining-time advancement

The public domain API is:

```python
new_position, new_velocity, stats = drift_reflecting(
    position, velocity, dt, ri, ro, L, max_bounces=64,
)
```

Input and output arrays can have shape `(3,)`, `(N,3)`, or further particle dimensions ending in 3. `dt` must be nonnegative, and `0 < ri < ro`, `L > 0`. The routine wraps theta into `[0,2π)` and z into `[0,L)`. It returns total inner/outer wall hits, the number of particles experiencing a hit, and the maximum per-particle bounce count.

Along one exact free-drift segment,

\[
 r(t)^2=r_0^2+2r_0v_{r0}t+(v_{r0}^2+v_{\theta0}^2)t^2.
\]

Setting this expression equal to either wall radius squared gives candidate event times. The code selects the inward crossing of the inner cylinder and the outward crossing of the outer cylinder, using stable quadratic branches. A trajectory may cross the excluded inner region and return to an allowed endpoint radius; the full quadratic detects that event. Checking only the final radius would fail.

At the first event, the particle is advanced to the event azimuth and axial position, its radius is set to the wall radius, and its physical radial velocity changes sign. Tangential and axial components are retained. The remaining time is advanced with the reflected local state, including additional events when necessary. Radial specular reflection preserves kinetic energy and axial angular momentum because the normal impulse has no axial torque.

Particles with no event use a vectorized path. Only event-bearing particles enter the per-particle continuation loop. A small endpoint comparison tolerance is proportional to `dt`; it has no arbitrary seconds-scale floor. Final radius clipping is limited to roundoff, and a larger domain violation raises an error.

A boundary start directed outward reflects immediately. An inward start continues into the domain. An inner-wall tangent moves into the annulus and needs no reflection. Exact tangential motion starting on the outer wall is a singular grazing billiard state: the straight free path immediately leaves the allowed disk, while flipping a zero radial velocity cannot change it. The function reports `ParticleBoundaryError` for that case. It also reports an exhausted bounce budget instead of silently losing the remaining part of the step.

These are exact events for the free-drift substep. They are not an exact collision solution along a strongly accelerated orbit. Wall-sensitive charged-particle studies must refine the force/drift time step or provide a more specialized trajectory event method.

## Native annular neutral injection

```python
batch = sample_neutral_injection(
    2500, 5e-6, 1e-6, 400,
    ri=0.04, ro=0.05, amplitude=0.65, mode=3, phase_rad=0.4,
    seed=23,
)
```

The returned `NativeInjectionBatch` contains native positions, physical native velocities, atoms-per-macroparticle weights, atomic mass, and metadata. Every injected position initially has `z=0`. The angular density is proportional to `1+a*cos(m*theta+phase)`, with integer `m>=1` and strictly positive density ensured by `|a|<1`. Radius is sampled uniformly in squared radius, giving uniform physical annular area before the angular modulation.

For a zero-drift thermal reservoir, `vr` and `vtheta` are independent Gaussian draws with variance `kB*T/M`. Incoming `vz` is flux-weighted Rayleigh, with mean `sqrt(pi/2)*sqrt(kB*T/M)` and second moment `2*kB*T/M`. A half-volume-Maxwellian would give different boundary flux statistics.

Each weight is `mdot*dt/(M*N)`, so the summed physical mass equals `mdot*dt` independently of temperature. The metadata records the reservoir density implied by the supplied mass flow and thermal velocity model. This is an inlet sampler, not a plenum solver or automatic time-dependent injector. A production scheduler must assign birth times and handle zero-flow intervals explicitly.

## Executed component verification

Run from the project root after installing the package:

```bash
python -m unittest discover -s tests_cyl -p test_particles.py -v
```

All 16 particle/injection tests passed on the development host. They verify native free drift against independent Cartesian analytic trajectories; force-free energy, angular momentum, and time reversal; periodic wrapping; inner-hole detection despite an allowed endpoint; oblique reflection against an independent global event calculation; multiple bounces; wall starts and endpoint reflection; explicit grazing and event-limit policies; Boris electric acceleration, magnetic rotation sign, and reversibility; and native injection mass, area, angular, and velocity moments.

These tests establish the component behavior. Conservation in the coupled PIC model additionally depends on volume-aware deposition, cylindrical field operators, field gathering, electrostatic boundary conditions, and consistent diagnostics. A reflecting periodic verification domain does not establish the behavior of an open Hall-thruster discharge.
