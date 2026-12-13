# Hall Thruster: Native Cylindrical 3D Framework

## Development handoff, version 0.3

12 December 2026. Conventional annular xenon Hall thruster; M1 CPU development first, larger GPU work later.

## 1. Coordinate decision and scope

Use **native cylindrical coordinates (r, theta, z)** throughout the active plasma framework. Radius spans the annular channel, theta covers the full circumference, and z follows the thrust axis. This replaces the Cartesian production recommendation in version 0.2.

The model remains three-dimensional. Axisymmetry is a separate approximation and is not imposed: density, potential, fields, electron energy, injected flow and wall state may vary with theta. A two-dimensional r-z calculation, even with three velocity components, is insufficient for the intended asymmetric studies.

The active `hallcyl` package now contains a cylindrical mesh, finite-volume Poisson solver, conservative charge deposition, particle-force coupling and a native cylindrical particle mover. Its executable reference couples these pieces self-consistently. The original 1D fluid/thermal/circuit components remain available for separate verification. The old Cartesian PIC example and its documentation are archived under `reference_v2_cartesian`; they are not installed as the active PIC engine.

The current cylindrical PIC run is a numerical reference with electrons, an immobile positive background, conducting radial boundaries, elastic radial reflection and periodic axial boundaries. It is not yet a xenon Hall discharge. The geometry decision is implemented; the Hall-specific physics integration remains a separate milestone.

## 2. Native data contract

| Quantity | Stored representation | Units and meaning |
|---|---|---|
| Particle position | r, theta, z | meters, radians, meters |
| Particle velocity | v_r, v_theta, v_z | All three are physical components in meters per second |
| Electric and magnetic fields | E_r, E_theta, E_z; B_r, B_theta, B_z | Physical components in the local orthonormal cylindrical basis |
| Scalar mesh data | array[n_r, n_theta, n_z] | Potential, density, temperature or other scalar |
| Vector mesh data | array[n_r, n_theta, n_z, 3] | Components ordered radial, azimuthal, axial |
| Particle weight | Physical particles represented | Number, not charge density and not mass |

The azimuthal velocity is not angular velocity. The position equation is

$$
\dot\theta = v_\theta/r.
$$

Particle motion and the field solver do not advance Cartesian coordinates. A renderer may transform native data to x and y for display; that transform does not change the numerical coordinate system. Independent tests may also use Cartesian analytical trajectories as an external check on the cylindrical formulas.

## 3. Geometry and field equations

Physical integration uses the cylindrical Jacobian. For a cell bounded by two radii,

$$
V_{ijk}=\frac{1}{2}(r_{i+1/2}^{2}-r_{i-1/2}^{2})\,\Delta\theta\,\Delta z.
$$

Radial face area is r_face times Delta-theta times Delta-z; an azimuthal face has area Delta-r times Delta-z; axial area is the annular-sector area. Charge, current, heat and mass integrals must use these measures. Equal counts of equal-weight particles on a uniform-r mesh do not represent a uniform physical density. The reference uses weights proportional to actual cell volume for its quiet start.

The electrostatic equation is

$$
\frac{1}{r}\frac{\partial}{\partial r}\left(r\frac{\partial\phi}{\partial r}\right)+\frac{1}{r^2}\frac{\partial^2\phi}{\partial\theta^2}+\frac{\partial^2\phi}{\partial z^2}=-\frac{\rho}{\epsilon_0}.
$$

Its physical electric components are

$$
E_r=-\partial_r\phi,\qquad E_\theta=-\frac{1}{r}\partial_\theta\phi,\qquad E_z=-\partial_z\phi.
$$

The supplied finite-volume solver assembles integrated face fluxes with cylindrical metric factors. It factors a sparse matrix once and reuses the factorization. Theta spans exactly 2*pi; z is periodic for this verification problem. The inner and outer radial potentials are prescribed conductors. Net charge is supported by radial boundary flux, so this solver does not subtract a physical mean charge to manufacture neutrality.

The mesh stores conservative face fluxes separately from cell-centered physical E. Gauss residuals and integrated boundary flux use the same operator as the solve. A small equation residual establishes the accuracy of that discrete solve, not convergence of the particle dynamics.

## 4. Cylindrical particle motion and field work

Curvature terms are part of the motion equations, even in force-free flight:

$$
\dot v_r=\frac{q}{m}(E_r+v_\theta B_z-v_z B_\theta)+\frac{v_\theta^2}{r},
$$

$$
\dot v_\theta=\frac{q}{m}(E_\theta+v_zB_r-v_rB_z)-\frac{v_rv_\theta}{r},
$$

$$
\dot v_z=\frac{q}{m}(E_z+v_rB_\theta-v_\theta B_r).
$$

The native mover uses a symmetric split: half a local electromagnetic velocity kick, exact force-free cylindrical drift with boundary events, a new field solve, and the second half kick. The free drift updates the rotating basis analytically, so free-flight speed and axial angular momentum are preserved to roundoff. It does not approximate a physical orbit as a straight line in r-theta space.

The radial-event algorithm finds the first contact from the radial quadratic, reflects the radial velocity at the contact and advances the remaining time. It detects a path entering the central excluded region even when its unconstrained endpoint has a valid radius. Full periodic azimuth and axial wrapping are applied after the reference drift. Exhausting the event budget raises an error rather than discarding the remaining time.

For the coupled electric PIC force, use minus charge times the physical gradient of the same interpolated potential implied by charge deposition. The azimuthal derivative includes 1/r at the particle. This connects particle work to the discrete field energy. Merely gathering a separately centered E field did not satisfy that work identity in the initial integration; it was replaced before final verification.

The force interpolation remains a finite-resolution approximation. The current radial shape clamps at the first and last cell centers; the derivative is zero in the outer half-cell support regions. Those boundary-shape limitations require refinement or improved wall-compatible shapes before sheath or wall-energy predictions. A work-consistent spatial force does not by itself make finite-step time integration exactly energy conserving.

## 5. Thermal, magnetic and flow nonlinearities in cylindrical form

Thermal solids and wall surfaces use local cylindrical state. Surface power is heat flux multiplied by the actual patch area. Radial conduction, angular conduction and axial conduction require their corresponding metric terms. Retain inner and outer wall temperatures as functions of theta and z, with radial solid layers where needed. One circumferential average cannot represent localized heating.

Magnetic maps store physical cylindrical components and satisfy the appropriate divergence condition:

$$
\frac{1}{r}\partial_r(rB_r)+\frac{1}{r}\partial_\theta B_\theta+\partial_z B_z=0.
$$

A spatially constant nonzero B_r alone violates this condition. The reference therefore offers a uniform axial B or an inverse-radius radial B inside the annulus. These are analytic numerical references, not magnetic circuits. Production maps must come from characterized geometry/materials or measurements and include coil-current, temperature and saturation dependence where appropriate.

The electron transport tensor operates in the same physical local basis as E and B. Current continuity and electron-energy fluxes must use cylindrical divergence. A Hall-specific hybrid model remains the main engineering path: kinetic ions and neutrals with fluid electron current and energy, retaining all three spatial coordinates. Fully kinetic electrons form a separate, more expensive study branch.

Neutral injection samples radius through uniform area in r squared, samples the desired angular distribution, and preserves total injected mass. Physical v_theta is used for its transverse thermal component; the entering axial velocity is flux weighted. Flow can vary with theta and time. Evolving depletion, refill, collisions and birth-time scheduling still need to be connected to the discharge.

The coupled model must retain shared wall-event accounting for particle loss, charge, momentum, emission and heat. The supplied reflecting conducting reference walls are not a dielectric charging, secondary-emission or sheath model. Grounded ceramics must not be substituted for the real wall problem simply to get a runnable discharge case.

## 6. Backend decision and M1-to-GPU path

The active native cylindrical reference uses **NumPy and SciPy on CPU**. It has no dependency on WarpX and makes no Metal claim. Keep the mesh, species, field solve, particle coupling and boundary-ledger interfaces separate so larger kernels can later be moved to a supported GPU implementation.

WarpX remains an optional candidate for selected comparisons or a verified adapter. Its documented RZ geometry uses an r-z field mesh with an azimuthal mode decomposition; the default single mode is axisymmetric. More Fourier modes can represent angular variation in supported solver combinations, but that does not establish a direct theta mesh or compatibility with every electrostatic, collision, fluid and boundary feature. [WarpX geometry documentation](https://warpx.readthedocs.io/en/latest/usage/parameters.html).

The reviewed standard laboratory-frame electrostatic source path does not provide the theta-dependent multimode field solve required here. Therefore version 0.3 removes the earlier requirement to use WarpX as the production engine. `docs/CYLINDRICAL_BACKEND_STRATEGY.md` records the exact inspected revision, source links, limitations and acceptance tests for any future adapter.

A later GPU port must preserve native coordinates, exact volumes, metric derivatives, work coupling and wall events. Start by porting the same verified operator and particle kernels; do not change physical normalization to fit hardware. Sparse-direct CPU factorization is a small-reference choice and will need a scalable iterative or structured solver for large meshes. Performance, memory and numerical equivalence must be measured on the target device.

### Optional JAX nonaxisymmetric electrostatics

The optional JAX implementation hand-codes the same cylindrical finite-volume operator as a matrix-free function and uses preconditioned conjugate gradients. Its integrated form is symmetric positive definite for the reference Poisson boundary problem. The checked wrapper recomputes the residual; it does not assume that a solver return value proves convergence. The source, tests and comparison script are included.

Both float64 and float32 JAX paths were executed on CPU against the independent sparse-direct implementation, including a nonaxisymmetric source and nonzero angular electric field. The pure potential solve also passed a source-amplitude derivative check. This is an electrostatic backend, not a port of the entire particle, collision and wall pipeline to JAX.

For fixed deposited charge, Poisson is linear. The full Hall problem becomes nonlinear through evolving charge, electron transport, reactions, boundary currents and material feedback. A future Hall-current closure may be nonsymmetric, so conjugate gradients must not be selected solely because it works for Poisson. Use a solver appropriate to the actual operator and verify nonlinear convergence.

Apple documents float64 as unsupported by its JAX Metal plugin. Keep CPU float64 as the reference and validate a pinned float32 Metal installation on the M1 before claiming GPU execution or speedup. This delivery was executed on Linux CPU. `docs/JAX_ELECTROSTATICS_PLAN.md` gives the numerical, precision and accelerator acceptance steps. [JAX CG documentation](https://docs.jax.dev/en/latest/_autosummary/jax.scipy.sparse.linalg.cg.html); [Apple JAX Metal documentation](https://developer.apple.com/metal/jax/).

## 7. Boundary and dimensional limits

The delivered mesh requires r_inner greater than zero. That is appropriate for the annular channel and avoids the axis coordinate singularity. A full plume that includes r=0 needs an axis-compatible discretization and mode regularity, or a separately verified domain treatment. Do not substitute a tiny arbitrary radius for a physical axis.

Theta is periodic over the complete circumference. A sector model restricts allowable angular wavelengths and must be explicitly labeled and compared with full-annulus results when global spokes or asymmetric operation matter. The current z periodicity is only a numerical-reference boundary. A Hall discharge needs anode/inlet and downstream cathode/plume boundary models with physical current and energy closure.

The native coordinate formulation makes asymmetric fields, injector patterns, temperatures and plasma structure representable. It does not establish a self-excited spoke, validated thrust, erosion rate or thermal limit. Those depend on the completed physical closures and independent validation.

## 8. Implementation order and acceptance

1. Preserve the cylindrical field, deposition, native mover, injection and coupled reference tests. Record all energy, charge and flux diagnostics and the execution environment.
2. Improve radial wall-compatible interpolation and implement independent cylindrical sheath/dielectric tests before using particle impacts to predict wall power.
3. Add an annular open-z transport case and a field boundary problem with anode, cathode and plume conditions. Verify atom, charge, current, momentum and energy accounting.
4. Implement electron current/energy closure with cylindrical metric terms, first against simpler reference problems and then in the full annulus.
5. Connect evolving xenon neutrals, ionization, excitation and charge exchange with provenance and conservative weights/energy. Extend charge states after the single-charge case is verified.
6. Couple local thermal state, magnetic maps, feed and circuit dynamics with a documented and refined coupling interval.
7. Introduce controlled asymmetry, quantify angular spectra and convergence, and compare against an identified experimental operating point with uncertainty.

## 9. Run the cylindrical implementation

From the extracted project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[plots]'
python -m unittest discover -s tests_cyl -v
python -m hallcyl run --config configs_cyl/cylindrical_3d.json --output outputs/cylindrical
python scripts/plot_cylindrical.py outputs/cylindrical
```

Use `configs_cyl/quick_cylindrical.json` for a shorter software smoke run. The field convergence study is reproduced with `python configs_cyl/verify_fields.py`. With the optional JAX dependencies installed, `python scripts/compare_jax_poisson.py` reproduces the backend comparison. The root assignment gives the revised developer task order.

## 10. Verification results and remaining numerical work

The base implementation has 34 cylindrical tests and preserves 21 earlier component tests. Five additional JAX tests were executed successfully with JAX and jaxlib 0.12.1 on CPU. The tests cover physical geometry, analytical fields, deposition, particle work, native motion, events, injection, solver residuals and one field-solve derivative.

The 3,072-cell coupled reference records approximately 0.074 percent maximum sampled energy variation, deposited-charge error at roundoff, and a discrete Gauss residual below 5e-15. Fixed-end-time energy variation decreases as the timestep is reduced. However, an independent comparison still found approximately 9 percent final-potential differences against a finer-step run. Small energy error does not establish converged fields or adequate particle statistics; this cold one-macro-per-cell example is a numerical reference.

For the independent nonaxisymmetric field problem, JAX float64 agrees with the SciPy potential to about 2.85e-15 relative error, while float32 agrees to about 3.72e-7. These numbers compare implementations of the same discrete equation. Both have about 2.205 percent potential error against the continuous analytical solution on that coarse mesh. Analytical manufactured-solution refinements separately measure continuum-discretization error. The report records exact configurations, norms, precision, execution host and limitations.

Before predictive discharge work, improve particle sampling and radial boundary support, refine space/time/shape choices, and implement the physical Hall boundaries and closures. See `docs/CYLINDRICAL_VERIFICATION_REPORT.md` for the complete evidence.
