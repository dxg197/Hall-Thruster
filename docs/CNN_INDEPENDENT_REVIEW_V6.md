# Independent review of the v0.6 CNN controller and benchmark

Review date: 2026-12-12.

## Conclusion and review scope

The optional CNN path preserves the original Hall electron-current equations. A learned potential correction supplies a starting guess; the ordinary physical solver still determines every accepted potential, face current, electrode current, and electrical-work result. The released benchmark provides **no evidence of a performance improvement from the trained CNN**. Its guarded deployment path rejects all 40 held-out proposals and uses the ordinary starting guess.

This review examined the controller, feature and domain contracts, dataset construction, benchmark methodology, and saved numerical artifacts separately from their implementation. It also checked the controller changes requested during review. It is a code and artifact review, not experimental validation of Hall-thruster physics or an independent derivation of the retained spatial discretization.

The main evidence is in `src/hallcyl/cnn_solver.py`, `src/hallcyl/cnn_features.py`, `scripts/study_cnn_assist.py`, and `sample_results/v6_cnn/`. The complete accepted-solve API and tolerances are described in `docs/CURRENT_SOLVER_V6.md`.

## Physical acceptance and fallback

The controller forms an ordinary potential guess from zero, an axial linear profile, or the previous accepted closure result. A CNN correction is considered only when the feature geometry and training-domain checks permit it. Its true initial equation residual must meet the configured comparison with the ordinary guess.

Every selected guess then goes through `HybridElectronCurrent.solve_assembled`. The Hall matrix is nonsymmetric, so the iterative option uses GMRES. Acceptance requires both the unpreconditioned residual of the actual assembled equation and the original face-current continuity criterion:

\[
\|A\phi-b\|_2\leq\max(\mathrm{atol},\mathrm{rtol}\|b\|_2),
\qquad
\frac{\max|D I_f|}{\max(\max|I_f|,10^{-30})}\leq10^{-8}.
\]

Here, \(D\) is the existing face-to-cell incidence operator and \(I_f\) is the recovered total face current. Potential, residual, and current arrays must be finite. Solver convergence flags alone are insufficient. Failed iterative solves or rejected returned answers trigger a checked direct solve when fallback is enabled. Failure of that direct solve propagates as an error.

Model-loading, inference, domain, and proposal-quality failures select the ordinary guess and remain visible in metadata. They do not authorize accepting a raw neural potential. Only an accepted physical result becomes the next cached potential. In this implementation, **previous means the previous accepted electron-current closure call, including supply-coupling iterations**, rather than necessarily the previous physical timestep.

These checks establish consistency with the assembled closure. They do not establish that the closure, transport coefficients, spatial mesh, or synthetic state family accurately represents a physical thruster.

## Findings resolved during review

| Finding | Correction inspected |
|---|---|
| Models injected through the Python API could bypass the feature-name and feature-unit checks performed when loading from disk. | The controller now supplies the expected names and units on prediction as well as geometry and operator contracts. |
| The “ordinary guess already converged” status originally considered only the linear residual. | It now also requires `assess_candidate` to pass the original local-current criterion. |
| Exceptions during domain checking, feature construction, or inference left the corresponding phase duration at zero. | Those phases now record elapsed time through a `finally` block. Total controller time also includes unsuccessful work. |
| Finite but extremely large proposal values could overflow diagnostics before rejection and make strict JSON serialization fail. | Derived diagnostics are checked for finiteness, rejected values are represented as null, and the correction RMS uses scaling to reduce overflow. A regression test covers a finite `1e308` proposal. |
| A staged training or evaluation invocation checked source contracts but did not verify the dataset file against its recorded identity. | Staged operations now check the dataset SHA256 against the generation report and, for evaluation, the model metadata. The provenance record documents rejection of tampered data and mismatched checkpoint identity. |

The first benchmark implementation also performed inference before checking whether a state was outside the declared training domain. This overcounted the guarded path's overhead compared with deployment. The evaluation was repeated with the domain check before feature construction and inference. The same weights, data, split, tolerances, and physical operator were retained. No model selection changed after test evaluation.

The old report and predictions are preserved. The measured script is saved at `sample_results/v6_cnn/provenance/study_cnn_assist_measured.py`, because the later staged-file verification guard changes the current script's source hash. `benchmark_timing_revision.json` and `provenance_verification.json` record the distinction. This review independently confirmed the recorded hashes and bitwise equality of every saved raw and corrected prediction array between the two evaluations.

## Dataset and leakage checks

The dataset contains 200 prescribed states in 40 independently parameterized sequences, each with five states. Whole sequences were assigned to training, validation, or test: 24, 8, and 8 groups respectively. The 40 held-out states therefore represent **eight independent held-out sequences**, not 40 independent thruster runs. The mesh is fixed at 4 radial × 12 azimuthal × 8 axial cells.

The first state's baseline is the electrode-consistent axial linear potential. Later baselines use the previous accepted direct potential in the same sequence. This is available history, not the current state's solution. Labels are the current direct potential minus that baseline. The current-step reference potential and boundary currents enter labels or evaluation only; they are absent from proposal features.

Normalization statistics and the padded physical-domain box use training states only. Validation chooses the epoch; the final test is not supplied to the fitting API. The stored model has 12,801 parameters, and the restored checkpoint was selected at epoch 19, with training stopping at epoch 59. Those are training-procedure facts, not evidence of useful solver acceleration.

The independent artifact checks found:

- All train, validation, and test group sets are disjoint and cover the 40 groups.
- Every one of the 200 saved correction labels exactly equals its reference potential minus its baseline. Every continuation baseline exactly equals the preceding accepted reference in the same group.
- Rebuilding features for all 40 test states gives exactly the saved feature arrays.
- Reconstructing reference face currents from the actual assembled operator gives exactly the saved currents. Electrode currents are recovered outputs, not reference boundary-current inputs.
- Saved prediction order matches the case IDs despite randomized timing order among strategies.
- Every saved corrected CNN potential and guarded corrected potential passes both physical acceptance tests. Their largest true relative equation residuals are respectively `4.476457576663585e-13` and `4.2264973741372716e-13`.
- Recomputed raw potential/current error diagnostics equal the saved values. Reloading the released model reproduces sampled saved raw predictions exactly.
- Dataset, model-weight, measured-source, and current-script hashes match the provenance records.

The full operator source remained frozen throughout this review. Its SHA256 is:

```text
2f434d1d752d41d17edfde368735493c8786a9c40bcd9013b8e06c60a9207f1f
```

## What the held-out results show

The raw CNN has a median relative, cylindrical-volume-weighted potential error of **4.2111%**, compared with **1.9541%** for the ordinary previous-or-axial baseline. Its median raw relative face-current L2 error is **4.3236**, compared with **0.2740** for that baseline. The latter figures are dimensionless relative errors.

Of the 40 states, 15 pass the training-domain box. **None of the 40 raw CNN proposals improves the actual initial equation residual**, including states that pass the domain check. All 40 guarded proposals are therefore rejected. This outcome is not explained solely by a conservative domain gate.

The following table uses the final, corrected timing report. Times sum the per-case median across three randomized strategy-order repeats. They include proposal preparation, preconditioner setup, physical solution, acceptance, recovery, and the shared assembly cost. Iteration counts sum one median repeat per case, not all three repeats.

| Strategy | Summed GMRES iterations | Time including assembly, seconds |
|---|---:|---:|
| Zero guess | 291 | 0.271361 |
| Axial linear guess | 286 | 0.269309 |
| Previous accepted potential, axial on first state | 270 | 0.267187 |
| Extrapolated history, previous/axial when unavailable | 246 | 0.264908 |
| Unconditional CNN guess followed by physical correction | 284 | 0.379588 |
| Domain- and residual-guarded CNN | 270 | 0.311801 |
| Direct solver | 0 | 0.241869 |

All iterative strategies use the same ILU preconditioner, `rtol=1e-12`, `atol=1e-14`, restart length 40, and limit of 100 restart cycles. None required direct fallback in this benchmark. Direct solving was fastest on these small CPU problems. The CNN's additional cost did not produce a compensating reduction in iterations.

The benchmark requires strictly smaller proposal residual; the deployment controller's default allows equality while forbidding an increase. No held-out case is tied, so this difference does not change these results. Cold compilation is reported separately. Timings are specific to the recorded Linux CPU environment; M1 and GPU performance was not measured, and these are closure-solve timings rather than whole-simulation timings.

## Remaining limitations and next decisions

The domain box detects violations of declared summary ranges and exact geometry/source contracts. It does not certify a new spatial pattern or physical regime. The feature rotation and model seam checks pass on the recorded case, but they do not establish accuracy on another mesh or geometry.

Training used prescribed electron density, temperature, collision rate, magnetic field, ion current, and voltage sequences. It did not evolve particles, thermal state, power electronics, magnetic material, or erosion. This CNN predicts a potential correction. It has not demonstrated particle-flow forecasting, improved transport closures, denoising, reduced discretization error, or improved physical fidelity.

Potential-only supervised error is poorly aligned with the current-solver objective in this experiment: a modest first-state potential improvement can coexist with worse face currents and a larger actual equation residual. A future residual- or current-aware training objective is a reasonable research direction. It needs a new untouched held-out set; the released test set should remain an audit record rather than become a tuning target.

The existing v5 current-spatial convergence issue remains. The last recorded refinement pair changed device current by about 10.35% relative to the finer result; the supporting data and definitions are in `sample_results/v5_numerics/initial_current_spatial/README.md` and its `report.json`. Neither a lower linear residual nor a learned starting guess resolves that spatial approximation. The direct physical path should remain the default while spatial verification and better solver-assistance models are investigated.
