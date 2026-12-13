# Independent verification of the v7 current boundaries

The optional `boundary_constrained` current method improves the tested tilted-field boundary calculations. It **does not establish a spatially converged operating current**. In the frozen device problem, the finest current change falls from 10.35% to 8.32%; the current remains sensitive to radial and axial resolution. The method remains opt-in while `legacy` preserves the earlier discretization.

**A separate physical-work diagnostic remains large and is worse on the same finest mesh:** cell `Je·E` is 31.59% below paired electron face work with the new method, compared with 21.98% below for legacy. This is a reconstruction/coupling discrepancy, not a measured true heating error or a failure of the exact paired conservation ledger. It is a second reason to retain the legacy default and avoid a predictive heating claim.

This note explains the independent measurements in `sample_results/v7_boundaries/standard`. It complements the production-method documentation. The complete numerical records, physical arrays, tolerances, source hashes, cache hashes, and accepted-solution diagnostics are saved there.

## What is independently checked

The study separates three questions:

1. **Does the selected discrete equation conserve current and paired electrical work?** Every numerical solution is checked against the actual unpreconditioned matrix residual, local oriented face-current divergence, terminal currents, and the matching electrical-work ledger.
2. **Does it reproduce a known continuum solution?** Six manufactured continuum problems supply an analytic potential and an independently calculated ion-current source. The test solves the entire potential equation, then compares potential, electron flux, terminal current, wall gradients, and pressure force with their exact references.
3. **Does the frozen device calculation become less mesh-sensitive?** Both methods receive the same analytic plasma state and the identical cached exterior magnetic field. Radial, axial, and azimuthal refinements are also varied separately.

No particles, particle noise, Monte Carlo reactions, time integration, CNN, smoothing, plasma self-field, or thermal evolution appear in these diagnostics. Their absence deliberately isolates the spatial electron-current calculation. These results do not test the accuracy of the complete transient thruster model.

### Continuum reference, independent of the numerical operator

For the five nonaxisymmetric cases, the exact potential is

\[
\phi=30(1-z/L)+2\cos\!\left(\pi\frac{r-r_i}{r_o-r_i}\right)\cos(2\theta)\sin(\pi z/L),
\]

with constant 30 V and 0 V electrode values. The sixth potential is an axisymmetric polynomial chosen to have a nonzero radial electric field and zero electron current normal to both radial walls under a tilted conductivity. All cases occupy the full annulus, 30–50 mm in radius and 30 mm in length.

The reference conductivity comes from a separate 3×3 inversion of the electron momentum equation,

\[
\left[I-\frac{e}{m_e\nu}[\mathbf B\times]\right]\mathbf J_e
=\frac{ne^2}{m_e\nu}\left(-\nabla\phi+T_e\nabla\ln n+\nabla T_e\right).
\]

The constant native magnetic components are prescribed transport coefficients for these mathematical tests; they do not assert a Maxwell-consistent magnetostatic solution. The reference code does not call the production conductivity function. It supplies

\[
\mathbf J_i=1000\,\hat{\mathbf z}-\mathbf J_e\quad[\mathrm{A/m^2}],
\]

so the exact total current is divergence-free, has no radial flux, and carries a known terminal current of 5.026548245744 A. This signed artificial ion current is a mathematical source for verifying the transport PDE; it is not a realizable thruster ion population.

Ion-current face sources are integrated with 4×4 Gauss–Legendre quadrature and the correct cylindrical surface measure. The labels never use `matrix @ exact_phi`, numerical face reconstruction, or a previously computed numerical solution. Separate reference tests check analytic gradients against finite differences, the Hall sign, the independent momentum inversion, exact through-current balance, pressure gradients, and the adequacy of four-point versus eight-point face quadrature.

The varying-pressure case uses positive analytic density and temperature, with zero true axial derivatives at the terminal planes. That choice allows both the old zero-normal-pressure approximation and the new extrapolated pressure reconstruction to approach the same continuum boundary data. The cell state, exact ion-face source, electrode values, and solver tolerances have matching hashes for each method pair.

## Full-PDE results

Both methods are run at 3×8×8, 6×16×16, 9×24×24, and 12×32×32 cells. The table gives the finest-level errors; the complete four-level trajectories are retained in `manufactured_report.json`.

| Continuum case | Legacy potential RMS error (V) | Boundary-constrained potential RMS error (V) | Legacy electron-flux error | Boundary-constrained electron-flux error |
|---|---:|---:|---:|---:|
| Unmagnetized control | 0.003470 | 0.003486 | 0.0429% | 0.0433% |
| Radial field control | 0.002813 | 0.002814 | 0.2293% | 0.2292% |
| Tilted field, Hall parameter about 18.4 | 0.142020 | 0.048507 | 1.0024% | 0.2415% |
| Tilted field, Hall parameter 50 | 0.302045 | 0.081292 | 0.9688% | 0.2089% |
| Tilted field, varying density/temperature | 1.574477 | 0.707370 | 1.9487% | 0.7770% |
| Tilted field, insulating-wall potential | 1.094233 | 0.208478 | 3.0368% | 0.4903% |

Potential error uses the exact cylindrical cell volumes. Electron-flux error compares surface-integrated electron currents, converted to density, with face-dual-volume weights on active faces. It includes all current directions. Its denominator is the matching analytic electron-flux norm.

The unmagnetized and purely radial controls retain near-second-order potential behavior. The new boundary scheme strongly reduces the tilted-case errors, but **the full-PDE convergence rate is not uniformly second order on these grids**. In the Hall-50 case, its potential errors are 0.1975, 0.1236, 0.0970, and 0.0813 V. The variable-density/temperature error is nonmonotone on coarse grids: 0.6211, 0.9666, 0.8571, and 0.7074 V. A lower error on one mesh cannot substitute for an established asymptotic sequence.

The insulating-wall case is particularly useful because terminal current does not cancel to its exact value by azimuthal symmetry. At the finest grid, the legacy method gives 6.215760 A and the new method gives 4.779966 A against the known 5.026548 A. The relative errors are 23.66% and 4.91%. The new method approaches the reference from below; it is not exact.

### Local reconstruction and the solved PDE are different tests

`constitutive_consistency.json` inserts the exact analytic potential into the implemented gradient without solving a PDE. It separates local truncation error from the subsequent amplification by the anisotropic equation. The strong tilted case's new interior gradient errors fall from 41.05 to 11.58 to 5.15 to 2.88 V/m as radial cells increase from 3 to 6 to 9 to 12. The electrode normal-gradient errors fall from 1.968 to 0.502 to 0.224 to 0.126 V/m. These local trends approach second order.

The slower full-PDE behavior therefore cannot be dismissed simply by calling the boundary polynomial second order. Strong anisotropy, boundary interactions, coefficient interpolation, and conditioning still require attention. The current evidence identifies a remaining numerical problem; it does not uniquely identify its dominant cause. An anisotropy-aware multipoint or weak-form comparison remains a sensible next independent check if further refinement remains slow.

## Frozen device-state results

The magnetic field is exactly the earlier cached 16×8×20 exterior solve, with the same periodic interpolation and +20 mm axial offset into that exterior domain. It represents the illustrative finite winding/core configuration at 2 A and 293.15 K. No magnetic-grid refinement or new hardware calibration is implied.

The prescribed state is unchanged:

- `n = 1e17*(1 + 0.15*cos(theta))` m⁻³;
- `nn = 5e18*(1 + 0.15*cos(theta))` m⁻³;
- `Te = 8` eV;
- `nu = max(nn*k_elastic(8 eV) + 0.02*e*abs(B)/me, 1e5)` s⁻¹;
- `Ji_z = e*n*1000` A/m²;
- 100 V anode, 0 V cathode, zero prescribed radial total current, and full-periodic angle.

| Plasma mesh | Legacy anode current (A) | Boundary-constrained anode current (A) |
|---|---:|---:|
| 3×8×8 | 5.029792 | 4.456235 |
| 6×16×16 | 2.551577 | 2.465575 |
| 9×24×24 | 2.040448 | 2.052829 |
| 12×32×32 | 1.849106 | 1.895092 |

The legacy results reproduce the retained v5 calculation. The last refinement changes current by 10.35% for legacy and 8.32% for the new method, using the finer current as denominator. The corresponding interpolated potential-field difference decreases from 4.13% to 2.90%. The two finest numerical currents are sensitivity points, not estimates of the true device current.

Independent directional refinements confirm that the improved boundary method does not remove the need for radial and axial resolution:

| Boundary-constrained comparison | Relative current change, finer denominator |
|---|---:|
| Axial: 6×16×16 → 6×16×32 | 18.17% |
| Radial: 6×16×16 → 12×16×16 | 8.95% |
| Radial: 6×16×32 → 12×16×32 | 10.52% |
| Axial: 12×16×16 → 12×16×32 | 19.88% |
| Azimuthal: 12×16×32 → 12×32×32 | 0.39% |

The small angular effect applies only to this smooth prescribed state. It says nothing about the angular resolution needed for spokes, cathode asymmetry, or turbulent transport in a transient calculation.

## Conservation, wall gradients, and electrical work

All 62 numerical solves in the standard matrix pass the same true-residual and local-current acceptance criteria. The largest true relative matrix residual is below 8×10⁻¹⁴, the largest local relative current defect is below 1×10⁻¹¹, and the paired electrical-work defect is below 1.2×10⁻¹² relative. These small values certify the solved discrete equations. They do not certify spatial accuracy.

The new constitutive radial-wall law closes to about 4.1×10⁻¹⁴ A at worst in the standard study, including the prescribed ion-face source and pressure terms. Its wall-normal electric field is recovered from that full current law and participates in neighboring transverse current reconstruction.

The legacy radial-boundary gradient row is unused because its radial total current is imposed directly. Substituting that unused zero diagnostic slope into the constitutive tensor can produce a large diagnostic mismatch, recorded with `wall_gradient_is_constitutive_constraint=false`. **This is not a leak in legacy face-current conservation and does not prove that the adjacent-cell radial electric field was forced to zero.** The old wall-adjacent cell gradient comes from the nearest interior face.

Electrical work is paired with oriented currents and topological potential differences. This remains the conservation ledger. A higher-order constitutive gradient is a distinct physical reconstruction: substituting its normal components into a work quadrature is not algebraically identical to potential differences. The study reports the difference rather than hiding it. In the finest frozen device calculation, this alternate constitutive-normal work differs by −0.897 W from the 189.509 W paired total. This approximately 0.47% discrepancy must not be described as physical-energy accuracy.

A second, more consequential comparison evaluates the physical cell integral `sum(Je_cell · E_cell * volume)` against the paired electron face work. The independent reviewer identified this distinction, and `recovery_work_audit.json` reproduces the production recovery metadata from every saved accepted frozen-state potential. On the finest new-method grid, cell electron work is **124.134 W** and paired electron face work is **181.456 W**. Their difference is **−57.322 W**, or **−31.59% of paired electron work** and **−30.25% of terminal power**. The corresponding legacy discrepancy is −38.874 W, or −21.98% of paired electron work. The new method improves several current-error measures while this physical-work compatibility diagnostic is worse at the same mesh.

For the new method, the discrepancy as a fraction of terminal power falls from −73.65% to −50.35% to −37.49% to −30.25% along the four-grid sequence. It remains substantial. This is not an algebraic ledger residual, and it has not been corrected by subtracting an error term or adjusting the energy source. It is direct evidence that the independently reconstructed cell fields and currents are not yet interchangeable with conservative face work in the strongly anisotropic device calculation. A compatible field/current/particle work reconstruction is an unresolved development gate alongside the current-refinement gate. The transient electron-energy equation and particle-work coupling have their own tests and approximations.

## Reproduction and runtime bounds

From the project root:

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/study_boundaries_v7.py --suite manufactured --preset standard --output sample_results/v7_boundaries/standard --timeout-s 60 --budget-s 420
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/study_boundaries_v7.py --suite device --preset standard --output sample_results/v7_boundaries/standard --timeout-s 60 --budget-s 180
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/audit_constitutive_gradient_v7.py
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/audit_current_recovery_v7.py
PYTHONPATH=src python scripts/plot_boundaries_v7.py
PYTHONPATH=src python -m unittest tests_device.test_boundary_validation_v7 -v
```

Each numerical case is a child process with a wall-time limit. The driver writes completed rows as it proceeds, records timeout/failure explicitly, and has an overall time budget. `--resume` reuses a successful artifact only when both its starting and ending source hashes match the current sources exactly. `--grids` and `--cases` allow targeted diagnostics; `--preset extended` adds 18×48×48 and retains the same explicit bounds. Extended-grid results are not included in the standard conclusions.

Runtime metadata describe this container CPU environment with single-thread BLAS settings. They are not Mac M1 or GPU measurements. `environment.json` records the Python, NumPy, SciPy, and architecture information. The six reference-label tests are deliberately small; the 62-solve study is a reproducible scientific diagnostic rather than a routine unit-test burden.

## Recommended next gate

Keep the new method opt-in and retain the unresolved-current release gate. The next numerical work should establish a larger-grid range for the strong tilted and variable-pressure manufactured cases; verify the same problem with an independent anisotropy-aware or weak-form discretization if slow convergence persists; repeat the frozen-state directional study; and then test boundary-condition sensitivity in the coupled transient. Replacing or smoothing these discretization errors with a learned model would conceal the quantity this study is intended to measure.
