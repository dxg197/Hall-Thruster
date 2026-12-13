# Independent review of the optional ML prototype

## Assessment

The released ML component is a reproducible **offline surrogate and numerical
acceptance prototype**. It predicts the potential and current fields of a narrow
synthetic steady electron-current case family. It is not a learned xenon-flow
predictor, particle-noise filter, anomalous-transport closure, or demonstrated
simulation accelerator. Keeping it outside the default device time integrator
is appropriate for the available evidence.

This review inspected `src/hallcyl/ml_assist.py`, `scripts/study_ml_assist.py`,
the saved model and NPZ/JSON results in `sample_results/v5_ml`, the focused tests,
and `docs/ML_ASSIST_V5.md`. It recomputed split, normalization, prediction, error,
source-hash and benchmark statistics directly from those artifacts. All seven
focused ML tests passed during the review. No physics source was changed.

## Leakage and the meaning of the held-out test

The saved dataset has 81 unique complete operating points. The 49 training,
16 calibration and 16 test IDs have zero pairwise overlap. Saved feature/output
means exactly match training-only means. The saved model reproduces all saved
test predictions bitwise, and all three recorded source hashes match the
reviewed files. No training/calibration/test leakage was found in the released
coefficient-fitting workflow.

The holdout is narrower than a new-device or new-regime test. Training and test
sets contain the same three discrete levels of each of four features. The split
therefore tests unseen combinations within a fixed geometry, mesh, density-shape
family, temperature and prescribed magnetic-field family. It does not test
unseen trajectories, independently sampled particle noise, geometries,
propellants, magnetic circuits or transient phases.

The projected-current benchmark intentionally supplies **reference boundary
currents from each test case**. That is additional truth information at test
time. It is not leakage into the regression coefficients, but it prevents the
projected error from being interpreted as autonomous prediction performance.
Only exterior entries of the supplied reference current are used by the
projection; interior reference currents are used for scoring.

## Errors and domain rejection

| Relative Euclidean L2 error | Median of 16 test points | Worst test point |
| --- | ---: | ---: |
| Potential | 2.1690% | 6.7813% |
| Raw predicted current | 29.3348% | 194.3991% |
| Projected current with reference boundaries | 6.0515% | 34.9091% |

**All 16 test points pass the implemented OOD gate**, including the cases with
large current error. The feature box and covariance radius can reject feature
extrapolation; passing them is not an error certificate. The separate query at
200 V, 0.02 T, 8e8/s collision frequency and 0.6 density modulation is rejected.
That one obvious extrapolation probe does not establish a detector's false
acceptance/rejection rates.

Geometry, field orientation outside the prescribed family, wall/cathode
properties, propellant, time history and particle statistics are absent from the
features. A change in one of those quantities cannot be detected by checking the
same four numerical feature values. The model must remain restricted to its
recorded physical case family even when its feature gate passes.

The empirical 95th-percentile calibration radius contains 14/16 test points.
This is an observed calibration statistic with only 16 calibration samples. It
does not establish a guaranteed 95% interval or quantify physical model error.

## Conservation and correction scope

The projection checks the finite-volume constraint `incidence @ I = target`
and preserves the supplied boundary currents exactly. Compatibility failures
are rejected. This is a useful deterministic numerical property, but it leaves
constitutive transport, energy, particle momentum, wall heating and spatial
fluctuation spectra unverified. The remaining current errors in the table show
that exact local continuity can coexist with substantial physical-field error.

The projected interior correction and the replacement of boundary entries are
both part of the reported improvement. Its pre-projection continuity residual
is evaluated after installing the trusted boundary values; it should not be
described as the unmodified model's raw continuity residual.

The residual-correction helper verifies the actual supplied linear equation and
optionally a user-provided acceptance callback. The recorded benchmark uses a
different, fixed Poisson operator with manufactured `b = A @ phi_reference`.
The test reference is deliberately used to construct its right-hand side. This
checks correction mechanics, not correction of the actual Hall electron-current
system or an unknown device flow. The benchmark does not supply an additional
physical acceptance callback.

If a correction returns a candidate that fails its gate, the wrapper attempts a
full solve. Solver/callback exceptions propagate; automatic recovery from those
exceptions is not implemented. The JSON loader performs basic scale and
coefficient checks, but does not fully validate all stored shapes, finite
normalization/covariance values, or an exact mesh/operator/provenance contract.
These are reliability gates to complete before enabling coupled deployment.

The separate TSC convergence result applies to the electrostatic PIC reference.
The integrated xenon hybrid retains NGP moments/gathering and an explicit
particle-work versus face-work defect. Neither that reference result nor the
ML residual-correction tests establish convergence of the hybrid flow.

## Acceleration evidence

| Recorded CG comparison | Baseline from zero | ML proposal plus correction |
| --- | ---: | ---: |
| Median iterations | 26 | 25 |
| Total iterations over 16 cases | 352 | 400 |
| Median correction/acceptance time | 0.3583 ms | 0.3966 ms |
| Summed correction/acceptance time | 5.0833 ms | 6.2325 ms |

The assisted path wins in iteration count on eight cases, ties on two, and loses
on six. Total iterations increase by approximately 13.6%; recorded summed time
increases by approximately 22.6%, with inference additional. Several simple
baseline cases take 12 iterations while their corrected learned proposals take
24–25. A smaller initial solution error does not necessarily make that Krylov
problem easier.

Both paths use the same true residual target, and both meet it. This makes the
correctness comparison fair for the manufactured operator. The small
single-pass timings are sensitive to scheduling and do not establish stable
performance ratios. The observed result supports **no acceleration claim**.
It also omits realistic alternatives such as the preceding timestep's field,
preconditioned solves and simpler interpolants.

## Concrete gates for the next implementation

1. **Bind the model to its data contract.** Validate units, output topology,
   geometry/mesh/operator version, all serialized shapes and finite values.
   Record training-data and model hashes. Reject unsupported physical case
   changes even when numerical feature values are inside their box.
2. **Benchmark the actual target solve.** Use the assembled electron-current
   system or another named expensive operator. Compare zero starts, previous
   timestep starts, suitable preconditioners, interpolation and ML under the
   same physical residual tolerances. Include inference, projection, assembly,
   fallback and transfer costs. Report per-case and aggregate work and timings.
3. **Remove oracle boundary dependence for predictive claims.** Obtain boundary
   currents from the real circuit/boundary closure, or explicitly account for
   the physical solve that supplies them. Retain constitutive and energy checks
   after any current projection.
4. **Generate data for the requested task.** For flow prediction, train on actual
   kinetic moments, conserved fluxes and histories. For noise reduction, create
   paired low-/high-statistics realizations of the same physical state. The
   present prescribed-density continuum cases contain neither task's labels.
5. **Hold out complete independent histories and regimes.** Split before any
   scaling, filtering or hyperparameter selection. Reserve untouched final
   operating-point/trajectory/geometry tests and report failures as well as
   successful predictions. Three discrete feature levels are not a general
   operating-envelope validation.
6. **Test a filter's physical effects.** Compare with more particles and a stated
   conventional filter. Check inventories, nonnegative moments, face continuity,
   heat/particle budgets, azimuthal mode amplitudes and phases, growth rates and
   wall-impact statistics. Avoid accepting a smoother field merely because its
   pixelwise error decreases.
7. **Validate inside the coupled time evolution.** Measure drift, conservation
   defects, rejection/fallback rates and behavior during feed, voltage, magnetic
   and thermal changes. Calibrate error estimates on independent cases. Keep
   the physics fallback and disable the learned component on failed acceptance.

## Wording suitable for the final handoff

> An optional offline ML prototype predicts potential and current fields for a
> small family of synthetic steady electron-current problems. It includes
> feature-domain rejection, conservative current projection and a physical
> linear-residual correction interface. The recorded study checks those
> mechanisms and reports their remaining errors. Learned particle-flow
> forecasting, noise reduction, coupled-device validation and simulation
> acceleration remain research work; the default simulation uses the physics
> solvers.
