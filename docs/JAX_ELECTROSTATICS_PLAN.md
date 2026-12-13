# Hand-coded cylindrical electrostatics with an optional JAX backend

**Version 0.3; 12 December 2026.** Keep the equations and numerical geometry under project control. The active mesh is full three-dimensional **`r, theta, z`**, and the project implements its finite-volume operator, physical metrics, boundary conditions, charge assignment, and particle-force coupling. SciPy and JAX provide numerical machinery for solving that operator; neither supplies the Hall-thruster physics automatically.

## 1. What runs now

The base `hallcyl` PIC reference uses NumPy particle/grid operations and a reusable SciPy sparse-direct Poisson factorization. The optional `src/hallcyl/jax_solver.py` implements the same integrated cylindrical operator without assembling a sparse matrix, using JAX conjugate gradients with an inverse-diagonal Jacobi preconditioner.

Two interfaces serve different purposes:

- `make_jax_potential_solver(...)` returns pure JIT-compiled potential, operator, and right-hand-side functions. Its `solve_potential(rho)` returns a JAX array and deliberately leaves application-level validation to the caller.
- `JaxCylindricalPoisson(...).solve(rho)` validates input, runs the solve, waits for completion, copies the result to NumPy, checks its actual residual, and reports potential/charge/flux diagnostics. It can reject a failed solve even when the library returns a numerical array.

**This is a potential-solver backend, not a completed JAX PIC driver.** The NumPy particle mover, deposition, wall events, and original multiphysics components have not become GPU kernels. The JAX result also does not yet replace the complete field/energy result object expected by the coupled driver. Integration requires shared postprocessing and a fresh coupled verification run.

## 2. Implemented CPU evidence

The supplied `sample_results/jax_poisson_comparison.json` records an executed comparison on **Linux CPU**, Python 3.12.16, JAX/jaxlib 0.12.1, with an `8 × 32 × 12` cylindrical mesh. Its independently specified analytic potential contains both nonzero azimuthal and axial variation. The tests also cover matrix-operator equivalence, unequal conductor voltages, insufficient iteration budgets, and a simple implicit derivative.

| Quantity | JAX float64 on CPU | JAX float32 on CPU |
|---|---:|---:|
| Relative potential difference from the SciPy discrete solution | `2.85e-15` | `3.72e-7` |
| Independently evaluated relative linear residual | `6.00e-14` | `6.59e-6` |
| RMS nonzero azimuthal electric field, V/m | `40.3982` | `40.3982` |

Both implementations have about **2.205% potential error against the continuous analytic solution on that particular mesh**. Agreement between numerical backends therefore does not imply negligible discretization error. The manufactured-solution refinement study, and eventually coupled particle/field refinement, address different questions.

The recorded device is `cpu:0`. These results establish neither Apple Metal support for this code nor a GPU/M1 speedup. Timings in the artifact are reproducibility data for a small verification problem, not a performance comparison across hardware.

## 3. Operator and solver contract

For cell-integrated charge `Q_i = rho_i*V_i`, write

\[
K\phi=Q/\epsilon_0+b_D,
\]

where `K` contains cylindrical face conductances and `b_D` contains prescribed radial boundary potentials. `K` is symmetric positive definite for the current radial Dirichlet problem. It includes radial half-cell distances at the walls, the integrated azimuthal metric, and periodic theta/axial fluxes.

JAX CG accepts a callable applying a linear operator, requires a Hermitian positive-definite system, and permits an inverse preconditioner. [1] Apply it to **the integrated operator `K`**. Dividing every row by its unequal cell volume produces a different matrix representation that is generally not symmetric in the ordinary Euclidean inner product. That representation cannot be passed to ordinary CG merely because the underlying differential equation is elliptic.

The matrix-free implementation and SciPy matrix must continue to agree for arbitrary test vectors. Preserve exact volume normalization and metric factors when changing dtype, compilation, or device. The Jacobi preconditioner divides by the positive diagonal of `K`; it is a modest starting point. Larger meshes or strong coefficient/mesh anisotropy will require measured evaluation of stronger preconditioners, such as geometric multigrid or a suitable structured approximation.

## 4. Convergence must be checked explicitly

Current JAX documentation describes CG's `info` result as a `None` placeholder. A returned potential is not sufficient evidence of convergence. The documented stopping condition also depends on the norm of the right-hand side. [1]

The checked wrapper independently evaluates `r = K*phi - b` using NumPy float64 coefficients. It reports the residual and its accepted threshold, including an explicit dtype-dependent roundoff allowance. It separately converts the residual to physical Gauss-error units through `epsilon_0*r/V` and checks global charge against radial boundary flux. It does not infer success from `info`.

Preserve this behavior when replacing host verification with device diagnostics. A pure JAX function cannot silently omit convergence acceptance because it is JIT-compiled. Return a usable success flag/residual or arrange a checked outer boundary. Log the requested tolerance, actual residual, dtype, device, and maximum iteration budget. Add warm starts and iteration monitoring as separate improvements; they are not established by the present wrapper.

## 5. Precision and the M1

JAX normally disables 64-bit array creation unless its X64 setting is enabled. [2] The float64 helper explicitly enables that setting and creates coefficients in the requested dtype. The float32 path explicitly creates float32 arrays even if X64 is already enabled. Record the actual result dtype rather than infer it from the requested mode.

Use **CPU float64** as the initial numerical reference on the M1. Apple offers a JAX Metal plugin, but its current documentation calls it experimental and lists float64 among unsupported types. [3] An M1 GPU experiment therefore needs a separately pinned and tested macOS/JAX/jaxlib/plugin combination and an explicit precision study. A CPU float32 test is useful preparation; it is not a Metal test.

Nondimensionalization is a planned improvement. With length scale `L_*` and potential scale `Phi_*`, use `K_hat = K/L_*`, `phi_hat = phi/Phi_*`, and `b_hat = b/(L_* Phi_*)`. This changes numerical scale without changing the physical equation. Record the scales, transform diagnostics back to SI, and verify the dimensionless and dimensional solutions agree. Scaling cannot recover physical information already lost through cancellation or inadequate resolution.

## 6. Differentiable potential solves have a limited scope

JAX CG already defines derivatives implicitly through another linear solve; its documentation requires both solves to converge for accurate derivatives. [1] `jax.lax.custom_linear_solve` provides an alternative interface for implicit derivatives and a transpose solve. Its assumed solve identity is not automatically checked. [4]

The included amplitude-derivative test is a narrow check of the pure potential function at fixed geometry. It does not establish derivatives with respect to changing mesh topology, material interfaces, particle trajectories, wall contacts, or Monte Carlo decisions. The checked wrapper's NumPy conversion is an application verification boundary, not a differentiable operation.

For future optimization work, first define a smooth scalar objective and a differentiable parameterization of fixed-topology coefficients/sources. Check gradients against independent finite differences across a range of step sizes and tighten both primal and adjoint solves. Treat CIC stencil knots, reflection/absorption events, particle creation, and random collision sampling explicitly before attempting derivatives of a complete PIC history.

## 7. Linear electrostatics inside a nonlinear Hall model

At fixed charge, material coefficients, geometry, and boundary state, this Poisson problem is linear. The coupled simulation becomes nonlinear because particle motion changes charge, electron transport depends on state, ionization depletes neutrals, sheaths and emission change wall currents, and temperature/current alter material and magnetic response.

A future electron-current equation with anisotropic conductivity, Hall terms, advection, or coupled boundary unknowns may be nonsymmetric. A coupled Newton system may also be indefinite. Check the actual linearized operator before choosing its solver. GMRES or another suitable nonsymmetric method, together with a physics-informed preconditioner, may be appropriate; CG is not a universal Hall solver.

The electrostatic backend also does not replace the variational particle-force contract. Continue to obtain particle forces from the derivative of the same deposited CIC potential, including `1/r_particle` in the angular component. Keep centered diagnostic fields distinct. Solver residual, particle-field energy error, and physical solution convergence must all be assessed separately.

## 8. Performance development without changing geometry

Keep static metrics on the chosen device and reuse compiled functions for a fixed mesh. Measure compilation separately from repeated execution, and synchronize before timing asynchronous work. Profile the complete intended workload, including transfers and convergence checks; a fast isolated potential call does not establish fast PIC.

A Fourier transform in theta is another possible acceleration when the operator coefficients and boundary operators are azimuthally invariant. Retaining every resolved mode preserves the explicit theta mesh's angular information; it does not impose axisymmetry. For the existing finite-volume operator, use the matching discrete angular symbol. Theta-dependent dielectric/material coefficients generally couple modes and invalidate independent modal solves.

The next deliverable is a backend-selectable field interface with common reconstruction/energy diagnostics and coupled CPU equivalence tests. After that, port selected particle/deposition kernels only when profiling identifies a benefit, validate float32 separately, and test the actual target GPU. Preserve the complete source, numerical evidence, device/precision manifest, and explicit scope at every stage.

## Primary documentation

1. [JAX conjugate gradients](https://docs.jax.dev/en/latest/_autosummary/jax.scipy.sparse.linalg.cg.html).
2. [JAX default dtypes and X64](https://docs.jax.dev/en/latest/101/default_dtypes.html).
3. [Apple: Accelerated JAX on Mac](https://developer.apple.com/metal/jax/).
4. [JAX custom linear solve and implicit derivatives](https://docs.jax.dev/en/latest/_autosummary/jax.lax.custom_linear_solve.html).
