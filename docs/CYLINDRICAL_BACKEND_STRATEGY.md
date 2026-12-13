# Native cylindrical 3D PIC: backend decision and implementation contract

**Decision date: 12 December 2026.** The primary coordinates are **`(r, theta, z)`**, with a resolved, periodic full-circumference theta mesh. Particle velocities are the physical components **`(v_r, v_theta, v_z)`**, in metres per second. The production interfaces and numerical operators preserve this choice.

This supersedes the Cartesian production recommendation in the earlier v2 handoff. The v3 cylindrical PIC reference is a numerical demonstrator with deliberately simplified boundaries and species. It is not yet a self-consistent Hall-thruster discharge, a calibrated wall model, or a validated thermal device simulation.

## 1. Backend choice

Use the **custom NumPy/SciPy cylindrical implementation** as the initial, inspectable CPU backend. Keep mesh, particles, field solver, collisions, wall processes, and hardware feedback behind separate interfaces. Preserve those contracts when porting sparse operators and particle kernels to GPUs. An external engine is optional and must demonstrate the required coordinate and physics combination before selection.

An optional **JAX matrix-free potential solver** now implements the same native integrated operator and has been compared with the SciPy solve on CPU. `JAX_ELECTROSTATICS_PLAN.md` records that implementation, its precision/device evidence, and its integration limits. It does not yet replace the complete PIC loop or establish Metal/GPU execution.

WarpX remains useful as an independent benchmark and a candidate for future custom integration. It is **not a mandatory dependency or an established native theta-mesh backend** for this version. No WarpX adapter, Apple Metal backend, or full-device M1 performance claim is made.

### What current WarpX evidence does and does not establish

| Feature | Verified evidence | Consequence here |
|---|---|---|
| RZ field geometry | An `r,z` mesh with azimuthal Fourier decomposition; one azimuthal mode is axisymmetric [1] | Distinct from the requested direct `r,theta,z` mesh |
| Multiple azimuthal modes | RZ electromagnetic examples use more than one mode [2] | Useful quasi-3D representation, but not proof that every electrostatic/collision/boundary combination supports it |
| Particle position storage | RZ positions are stored as radius, angle, and axial position; accessors also convert to Cartesian coordinates [3] | Do not inaccurately describe all WarpX RZ particle storage as Cartesian |
| Standard laboratory-frame electrostatics | In the reviewed source, `LabFrameExplicitES` calls a field reconstruction whose RZ branch operates on component zero, differentiates in `r,z`, and lacks an azimuthal derivative/mode loop [4] | This inspected path does not establish the needed nonaxisymmetric electrostatic solve; a custom/future solver would need separate verification |
| External field maps and fluids | Reviewed initialization restricts file-loaded external fields to one RZ mode; fluid species also reject multiple RZ modes [5] | Directly relevant limitations for imported magnetics and hybrid electron models |
| Embedded boundaries | Build documentation labels EB unsupported in RZ, while the repository also contains RZ EB examples [6] | Evidence is inconsistent across feature paths; support must be established for the exact solver/version, not assumed |

The source review is pinned to WarpX commit **`b8aee074a4bcfe7161a1c37f0da48119ca4290a8`**. These are narrow conclusions about reviewed paths, not a claim that WarpX can never support the problem. Running a deck successfully would also be insufficient: a nonzero azimuthal charge perturbation must produce the correct nonzero azimuthal electric field and modal response.

## 2. Required geometry and metric

For an annulus with `r_inner > 0`, the reference domain is

\[
r\in[r_{\rm inner},r_{\rm outer}],\qquad
\theta\in[0,2\pi),\qquad z\in[z_0,z_1].
\]

The exact cell volume is

\[
V_{ijk}=\tfrac12(r_{i+1/2}^2-r_{i-1/2}^2)
\,\Delta\theta_j\,\Delta z_k,
\]

corresponding to `dV = r dr dtheta dz`. Radial face area is `r_face*dtheta*dz`; a theta face has area `dr*dz`; an axial face has annular-sector area `0.5*(r_hi^2-r_lo^2)*dtheta`. The physical azimuthal spacing is **`r*dtheta`**, not `dtheta` metres.

For scalar potential,

\[
E_r=-\partial_r\phi,\quad
E_\theta=-\frac1r\partial_\theta\phi,\quad
E_z=-\partial_z\phi,
\]

\[
\nabla^2\phi=
\frac1r\partial_r(r\partial_r\phi)
+\frac1{r^2}\partial_\theta^2\phi
+\partial_z^2\phi=-\rho/\epsilon_0.
\]

Assemble Poisson from integrated face fluxes. Use the same metric, face orientation, and boundary distances for electric-field reconstruction, Gauss residuals, and field energy. A sparse operator normalized by cell volume can be nonsymmetric in the ordinary Euclidean inner product; use its volume-weighted symmetric form, or a suitable nonsymmetric solver. Do not apply conjugate gradients solely because the continuous equation is elliptic.

For deposited macroparticle charges, require `sum(rho*V) = sum(q_macro)` up to arithmetic error. Divide the deposited charge by the appropriate volume exactly once. Particle weights count physical particles; they are not an extra radial Jacobian. For uniform number density, sample radius uniformly in `r^2`, or use cell weights/counts that account for varying sector volumes.

Match the force to the discrete potential energy. For grounded radial boundaries, fixed background charge, and charge assignment `Q_i = sum_p(q_p*S_ip) + Q_background,i`, the discrete electrostatic energy is `U = 0.5*sum_i(Q_i*phi_i)`. Its particle force is the negative gradient of the **CIC-interpolated potential**, including the physical `1/r_particle` factor in the theta component. Interpolating a separately centered electric field is generally a different force and can produce substantial artificial energy growth. Check a virtual displacement against the change in solved field energy. CIC derivatives are discontinuous at stencil knots; time refinement remains necessary. A radially clamped interpolation has zero radial derivative in the clamped wall layer, another explicit reference-model limitation.

Periodic theta alone does **not** require neutral total plasma charge. With Dirichlet electrodes, the boundary can carry induced surface charge. A fully periodic or closed homogeneous-Neumann electric problem instead requires the appropriate volume-integrated compatibility condition and a potential gauge. Never carry over a Cartesian periodic solver's mean-charge removal indiscriminately.

## 3. Particle dynamics in the local cylindrical basis

Store physical tangential velocity `v_theta`, distinct from angular speed `theta_dot`. For a particle with charge-to-mass ratio `q/m`, the nonrelativistic equations are

\[
\dot r=v_r,\qquad \dot\theta=v_\theta/r,\qquad \dot z=v_z,
\]

\[
\dot v_r=\frac qm(E_r+v_\theta B_z-v_zB_\theta)+\frac{v_\theta^2}{r},
\]

\[
\dot v_\theta=\frac qm(E_\theta+v_zB_r-v_rB_z)-\frac{v_rv_\theta}{r},
\]

\[
\dot v_z=\frac qm(E_z+v_rB_\theta-v_\theta B_r).
\]

The last terms in the radial and tangential equations account for the changing basis. Omitting them makes a free particle artificially follow a circular trajectory or changes its kinetic energy. In a force-free flight, `v_r^2+v_theta^2+v_z^2` and `r*v_theta` are invariants. An exact native free-flight substep can preserve these while a local-basis Boris step applies the Lorentz force. Verify the complete splitting order and field sampling; a correct standalone Boris rotation does not certify a coupled integrator.

For radial walls, find the **first physical intersection along the trajectory**, apply the prescribed boundary event there, and advance the remaining time. Endpoint-only tests can miss a passage through the inner cylinder. A specular cylindrical reflection reverses the radial component at the impact point; it preserves tangential and axial components there. Reflecting radial walls and periodic axial boundaries are reference-model choices. A Hall device needs material-specific absorption/emission and injection/exhaust boundaries.

Resolve gyration, plasma oscillation, collision rates, and travel distances in each physical direction. The theta transit measure is approximately `abs(v_theta)*dt/(r*dtheta)`. A geometry-induced timestep restriction becomes tighter near the inner radius. A later plume mesh extending to `r=0` needs explicit axis regularity and particle-axis handling; it is not covered merely by reducing the inner-radius parameter to zero.

## 4. Full circumference, Fourier modes, and reduced domains

For full-circumference data, define diagnostics through

\[
f(r,\theta,z)=\sum_m f_m(r,z)e^{im\theta}.
\]

The axisymmetric contribution is `m=0`. In a convention retaining nonnegative modes `0,...,M-1`, requesting one mode retains only that axisymmetric contribution. A Fourier representation can describe three-dimensional variation when enough modes are retained; it is not intrinsically invalid. It is a different representation from explicit theta cells and must resolve the required mode range, nonlinear coupling, particle noise, and boundary asymmetry.

For `N_theta` evenly spaced cells, the sampling limit is roughly `|m| <= N_theta/2`; useful physical accuracy needs several cells per wavelength, not merely Nyquist sampling. The azimuthal wavelength is `2*pi*r/|m|`. A periodic sector of width `2*pi/K` permits only full-annulus modes divisible by `K`. It can therefore exclude a dominant spoke or force a different mode selection.

A Fourier transform may later accelerate a theta-periodic Poisson solve while preserving the direct mesh and all resolved angular degrees of freedom. For axisymmetric coefficients and compatible boundaries, each mode has radial operator

\[
\frac1r\partial_r(r\partial_r\phi_m)
-\frac{m^2}{r^2}\phi_m+\partial_z^2\phi_m=-\rho_m/\epsilon_0.
\]

Dropping the `-m^2/r^2` term changes the physical equation. Theta-dependent dielectric coefficients or geometry generally couple modes; do not assume independent mode solves then remain valid.

## 5. Interfaces for the Hall-device extension

| Interface | Native inputs and outputs | Required evidence before promotion |
|---|---|---|
| Mesh and metrics | Radial/theta/axial faces, exact volumes, boundary tags | Analytic annular volume and flux identities |
| Particle coupling | `(r,theta,z)`, weights, local vector components → density/moments; fields → particle forces | Charge balance, periodic continuity, weighted deposition/gather consistency |
| Electrostatic fields | Charge, dielectric data, electrode/surface state → potential, local E, residuals | Coaxial-capacitor solution, nonzero-m manufactured solutions, refinement |
| Particle advance | Local state and E/B → new state plus ordered boundary events | Free-flight invariants, Lorentz sign, wall events, timestep convergence |
| Chemistry and neutrals | Energy distributions, xenon cross sections, injection → products and depletion | Atom/charge/energy accounting; no fixed-background depletion claim |
| Walls and thermal | Impact events, patch charge, material temperature → emission and heat | Shared current/energy ledger; no double-counted sheath work |
| Magnetics and circuit | Coil currents, material state, electrical current → `B_r,B_theta,B_z`, voltages, hardware power | Field provenance, divergence checks, circuit/thermal energy balance |

Both eventual physics branches use these native interfaces: fully kinetic electrons and ions with electrostatic fields, or kinetic ions/neutrals with an electron-fluid transport and energy closure. They have different fidelity and cost. Neither becomes a Hall solver merely because the annulus and pusher work.

Keep wall temperatures and surface charge resolved in theta and z. Permit injector flow, cathode location, and magnetic maps to vary around the circumference. Include temperature-dependent coil resistance, nonlinear magnetic-material response, gas accommodation, and emission only with explicit models and attributable data. Accumulate fast plasma events into slower thermal and hardware updates, then demonstrate convergence with coupling interval. Preserve the original reduced model as a separate demonstrator until these connections are actually implemented.

## 6. CPU-to-GPU plan and acceptance gates

First use small native cylindrical cases on the CPU. SciPy sparse direct factorization is useful for a reference but its fill-in and memory growth must be measured; reuse a factorization only when the operator is unchanged. Production work should evaluate preconditioned sparse or matrix-free iterations, preserve arrays on device, and reduce wall/thermal statistics before transferring data.

Use separate arrays for each particle coordinate/component and store mesh metric arrays explicitly. GPU ports must preserve physical particle weights, periodic angle wrapping, the inner-wall event logic, and weighted conservation diagnostics. GPU acceleration is an implementation task, not a change of coordinate system. Mac M1 development starts on its CPU; no unverified Metal acceleration is implied.

Acceptance order:

1. Analytic metric, charge, Poisson, and force-free trajectory tests.
2. A coupled cylindrical electrostatic PIC run with nonzero theta variation, measured field/particle energy error, Gauss balance, and mesh/timestep refinement.
3. Boundary and chemistry validation before adding the full Hall discharge closure.
4. A CPU/GPU comparison on identical equations and boundary assumptions, judged by converged physical statistics.
5. Device validation against an identified xenon operating point, including discharge current, thrust, plume, thermal measurements, and uncertainty.

The included reference should be reported according to its actual test results. It does not establish spoke prediction, sheath fidelity, erosion, propellant efficiency, or long-time thermal stability.

## Primary evidence

1. [WarpX geometry and mode parameters](https://warpx.readthedocs.io/en/latest/usage/parameters.html).
2. [Official RZ electromagnetic example](https://warpx.readthedocs.io/en/latest/usage/examples/lwfa/README.html).
3. [Pinned particle-position accessors](https://github.com/BLAST-WarpX/warpx/blob/b8aee074a4bcfe7161a1c37f0da48119ca4290a8/Source/Particles/Pusher/GetAndSetPosition.H).
4. [Pinned lab-frame electrostatic orchestration](https://github.com/BLAST-WarpX/warpx/blob/b8aee074a4bcfe7161a1c37f0da48119ca4290a8/Source/FieldSolver/ElectrostaticSolvers/LabFrameExplicitES.cpp) and [field reconstruction](https://github.com/BLAST-WarpX/warpx/blob/b8aee074a4bcfe7161a1c37f0da48119ca4290a8/Source/FieldSolver/ElectrostaticSolvers/ElectrostaticSolver.cpp).
5. [Pinned external-field initialization](https://github.com/BLAST-WarpX/warpx/blob/b8aee074a4bcfe7161a1c37f0da48119ca4290a8/Source/Initialization/WarpXInitData.cpp) and [mode/fluid restrictions](https://github.com/BLAST-WarpX/warpx/blob/b8aee074a4bcfe7161a1c37f0da48119ca4290a8/Source/WarpX.cpp).
6. [Current build option table](https://warpx.readthedocs.io/en/latest/install/cmake.html) and [RZ electrostatic EB example](https://github.com/BLAST-WarpX/warpx/blob/development/Examples/Physics_applications/spacecraft_charging/inputs_test_rz_spacecraft_charging_picmi.py). Their coexistence is a reason to verify the exact feature combination, rather than infer universal compatibility.
