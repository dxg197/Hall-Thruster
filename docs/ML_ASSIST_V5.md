# Machine learning assistance: implemented prototype and research handoff

## What is available now

`src/hallcyl/ml_assist.py` adds an optional, CPU-sized learning workflow alongside the physics solvers. It uses NumPy and SciPy, with no deep-learning framework or GPU dependency. It is suitable for an initial small-model workflow on an M1, but the recorded execution took place on Linux; no M1 performance claim is made.

The implemented surrogate predicts a complete potential field and oriented current field from operating-point features. It is trained on **actual outputs of this project's synthetic steady electron-current verification cases**. It has not been trained on measured Hall-thruster data, kinetic xenon trajectories, time-resolved spokes, neutral flow, erosion, or full device performance. It is not enabled in the default coupled device simulation.

There are three useful components:

1. **`RidgeSurrogate`** standardizes training features and outputs, fits a small quadratic ridge model, calibrates empirical error summaries on separate operating points, saves a portable JSON model, and rejects queries outside its feature trust region.
2. **`project_conservative_current`** restores the finite-volume local current constraint while keeping trusted boundary currents exact. It can repair conservation defects in a proposed current field. It does not establish correct constitutive transport or energy exchange.
3. **`correct_linear_system`** treats a learned field as an initial proposal, evaluates the real linear-system residual, solves the correction, and checks the final residual and any supplied physical acceptance test. Invalid guesses trigger a full physical solve. A result that fails the acceptance gate is never returned as a solution.

This makes the ML output a useful proposal for a solver or an offline response model. The physical solver remains responsible for the accepted result.

## Why these are useful first applications

For this project, the most defensible first learning targets are initial guesses for expensive field solves, reduced representations of moment fields, and limited response maps over a stated operating envelope. Later, one can learn electron transport or heat-flux closures from sufficiently resolved kinetic data. Published work demonstrates such possibilities, but also shows why a good offline fit is insufficient:

- **Jorns (2018)** used symbolic regression for anomalous electron collision-frequency closure and tested on another thruster. Its training envelope and geometry assumptions matter; that result does not give this project a universal closure. [Primary paper](https://pepl.engin.umich.edu/wp-content/uploads/pdf/PSST-2018-jorns.pdf).
- **Marks and Jorns (2023)** found that closures matching empirical collision-frequency profiles could diverge from those profiles after self-consistent coupling into the Hall-thruster equations. This directly motivates testing complete coupled trajectories in addition to held-out regression accuracy. [Author-hosted primary paper](https://thomasmarks.space/files/marks_jorns_2023_psst_challenges.pdf), DOI [10.1088/1361-6595/accd18](https://doi.org/10.1088/1361-6595/accd18).
- **Ma et al. (2020)** demonstrated learned Hammett–Perkins Landau-fluid closure and showed that architecture and input noise affect performance. Its nonlocal physics is a reminder that local features alone do not constitute a general kinetic closure. [Primary paper](https://arxiv.org/abs/1909.11509), DOI [10.1063/1.5129158](https://doi.org/10.1063/1.5129158).
- **Bar-Sinai et al. (2019)** placed learned numerical reconstructions within conservation-aware discretizations. This supports retaining the finite-volume equations around a learned component. Their model-problem results are not a speed or accuracy claim for this code. [Primary paper](https://arxiv.org/abs/1808.04930), DOI [10.1073/pnas.1814058116](https://doi.org/10.1073/pnas.1814058116).
- **Picklo et al. (2024)** examined SIAC filtering of PIC moments, including Fourier-space behavior and Bohm-speed calculations. This is a useful non-ML comparison for any proposed learned denoiser. It does not justify suppressing every small-scale fluctuation. [Primary article](https://www.sciencedirect.com/science/article/pii/S0021999124000391), DOI [10.1016/j.jcp.2024.112790](https://doi.org/10.1016/j.jcp.2024.112790).
- **Eckels et al. (2024)** used surrogate-assisted uncertainty analysis for a Hall-thruster system and found remaining model discrepancies that parameter uncertainty did not explain. A narrow surrogate error bar therefore cannot stand in for physical model uncertainty. [Primary article](https://link.springer.com/article/10.1007/s44205-024-00079-w).

These papers inform the implementation choices and the next research steps. No paper's trained weights, measured data, claimed accuracy, or source implementation is imported into the prototype.

## The executed synthetic-data study

`scripts/study_ml_assist.py` generates 81 complete operating points using the current `HybridElectronCurrent` solver on a full-angle `(3, 8, 6)` cylindrical mesh. The independent controls are:

| Feature | Values used |
| --- | --- |
| Anode potential | 20, 60, 100 V |
| Reference radial magnetic field | 0.004, 0.008, 0.012 T |
| Electron collision frequency | 1e8, 2e8, 4e8 per second |
| Density modulation amplitude | 0, 0.15, 0.30 |

The prescribed verification density is `1e17 * [1 + a*cos(theta)*sin(pi*z/L)]` per cubic meter. Electron temperature is fixed at 5 eV. The radial magnetic field scales as `B0*0.04/r`; a uniform axial component is `0.15*B0`. The cathode plane is at zero potential, total radial current is zero, and ion current is prescribed as zero. These are synthetic continuum test cases, not complete operating Hall discharges.

The split holds out entire operating points: **49 training, 16 calibration, and 16 final test points**. Every cell and face belonging to a point stays in its assigned split. Training means, standard deviations, feature ranges, and covariance statistics use training points only. A fixed seed preserves the split. Calibration targets do not fit the regression coefficients, and final test targets do not fit or calibrate the model.

The outputs are 144 cell potentials in volts followed by 504 oriented face currents in amperes. The fitted model has standardized linear and quadratic feature terms and a ridge coefficient of `1e-5`. Its domain gate uses the training feature box and a covariance-distance radius; the study allows a declared 2% padding. Omitted variables such as geometry, cathode treatment, wall material, transient phase, and propellant are not covered by that gate. The saved model is restricted to the stated case family. An explicit query outside the feature envelope was rejected.

### Measured held-out errors

| Quantity across the 16 test points | Measured median |
| --- | ---: |
| Potential relative Euclidean L2 error | 2.1690% |
| Raw predicted face-current relative L2 error | 29.3348% |
| Face-current relative L2 error after the constrained projection | 6.0515% |

All 16 test operating points pass the implemented feature-domain gate. The
largest errors within that accepted feature region are **6.7813% for potential,
194.3991% for raw face current, and 34.9091% for projected face current**. The gate
therefore detects the tested feature extrapolation, not an accuracy threshold.
The explicit outside-domain probe is a useful rejection check, but the study
does not measure a general OOD detection success rate or accuracy in unseen
physical regimes.

The projection used **trusted boundary currents taken from each reference solver case**. Therefore the reduction from 29.33% to 6.05% is not an autonomous discharge-current forecast and is not an ML gain alone. It demonstrates a consistency correction when physical boundary information is already available. All boundary entries were preserved exactly, and the largest post-projection local current residual was `3.2641e-13 A`. The remaining 6% median current error also demonstrates that exact local conservation is insufficient to establish the correct physical current field.

The empirical 95th-percentile calibration radius for standardized global RMS prediction error contained **14 of the 16 test points**. The model reports this as a calibration statistic, not a guaranteed 95% uncertainty interval. This prototype provides neither Bayesian posterior uncertainty nor conformal coverage guarantees.

### Actual residual-correction benchmark

The warm-start correction was also executed against a fixed native cylindrical Poisson matrix. To keep the test independent of the current solver's private matrix assembly, it uses a manufactured right-hand side `b = A @ phi_reference` for each held-out reference potential. It tests the correction mechanics; it is not a benchmark of solving the full current-closure system.

Both the baseline and assisted paths use conjugate gradients with the same actual residual target. The gate requires `||A*phi-b|| / ||b|| <= 1e-10`; iterations are counted by the CG callback.

| Benchmark measure | Physical solve from zero | ML proposal plus physical correction |
| --- | ---: | ---: |
| Median CG iterations | 26 | 25 |
| Median measured correction/acceptance time | 0.3583 ms | 0.3966 ms |
| Largest relative solution error to the manufactured reference | 2.5225e-11 | 3.2173e-11 |

The largest assisted relative linear residual was `1.9832e-11`. The maximum relative correction to a learned potential was about 6.78%. The assisted path was slightly slower in this small benchmark despite saving one median iteration. No complete-simulation speedup is established. Performance on a larger iterative field problem, including inference, matrix construction, preconditioning, fallback rates, and data transfer, must be measured separately.

The aggregate result is less favorable than the median iteration comparison:
the 16 baseline solves use **352 CG iterations in total**, while the assisted
solves use **400**. The assisted path uses fewer iterations in eight cases, the
same number in two, and more in six. Recorded summed correction/acceptance times
are **5.0833 ms baseline versus 6.2325 ms assisted**, with inference additional.
These small single-pass timings are not stable performance estimates. They
provide no evidence of acceleration on this benchmark. No separate constitutive
or energy acceptance callback was supplied in this manufactured-system study;
the demonstrated gate is its true linear residual.

## Integration contracts

### Surrogate proposal and physical fallback

```python
from hallcyl.ml_assist import (
    RidgeSurrogate, OutOfDistributionError, correct_linear_system,
)

model = RidgeSurrogate.load('ridge_surrogate.json')
try:
    proposed = model.predict(features)['mean'][0, :number_of_potential_cells]
except OutOfDistributionError:
    proposed = None

phi, checks = correct_linear_system(
    actual_matrix,
    actual_rhs,
    proposed,
    solve=physical_linear_solver,
    relative_tolerance=1e-10,
    physics_acceptance=check_additional_physics_constraints,
)
```

`physical_linear_solver(vector)` must solve `actual_matrix @ x = vector`. For a Krylov implementation, set its absolute correction tolerance consistently with the original physical right-hand side; a tiny correction right-hand side need not be solved to an unrelated, excessively small relative threshold. The wrapper always evaluates the actual original residual after correction. An extra callback can enforce charge/current constraints appropriate to the particular operator. If a returned corrected candidate fails its acceptance test, the wrapper attempts the full solve and then applies the same gate. An exception raised by the correction solver or acceptance callback propagates; automatic recovery from those exceptions is not implemented. The default direct correction is correctness scaffolding and does not imply acceleration.

### Conserved current proposals

```python
result = project_conservative_current(
    faces,
    proposed_face_current_A,
    trusted_boundary_current_A,
    target_cell_net_outflow_A=target,
    maximum_relative_correction=0.25,
)
```

For total quasi-neutral current, `target` is zero. For a charge-continuity constraint, supply `target = -delta_charge_C / dt`. The projection minimizes an interior-current correction weighted by the face metrics, with boundaries fixed. Incompatible net boundary current and cell source totals cause an explicit failure. Its multiplier is a mathematical constraint variable; it is not automatically the physical electric potential. The result explicitly marks constitutive and energy laws as unverified. A full physical solve remains required before accepting it as the field solution.

## Error smoothing, particles, and next steps

The present ML model is not a denoiser, and no learned filter is inserted into particle motion or the default field solve. A smoother output can suppress real azimuthal spokes, drift instabilities, breathing oscillations, hot tails, or wall-impact bursts. A conservation projection can also alter spatial modes while preserving the total inventory. Conservation and smoothness should therefore be treated as separate checks.

For a future particle-moment denoiser, generate paired noisy and higher-statistics references at the same physical state. Hold out full trajectories and operating points. Constrain atom/charge inventories, nonnegative densities, and native face continuity; then measure the changes in azimuthal mode amplitude, phase, growth rate, heat flux, and boundary particle budgets. Compare against an explicit conventional filter and against increasing particle count. Validate the learned component inside the time-evolving solver, where feedback can amplify small prediction errors. Do not train it to hide a failed mesh or timestep study.

For learned flow prediction, start with cell moments and conserved face fluxes before predicting individual particle paths. Include pressure/temperature anisotropy, field orientation and magnetization, relevant spatial neighborhoods, and operating-history information when the target physics requires them. For learned transport closure, use resolved kinetic runs and measured comparisons; do not label the present prescribed-collision-frequency data as learned anomalous transport.

The TSC change documented separately addresses a demonstrated nonsmooth-force
error in the **electrostatic PIC reference** and shows fixed-grid timestep
convergence for that reference case. The coupled xenon hybrid driver still uses
NGP particle moments/field gathering and reports its particle-work versus
face-work defect. The reference's TSC result does not establish convergence of
that hybrid driver. ML cannot establish convergence by itself, recover absent
physics from its own biased training solver, or certify extrapolation to a new
geometry.

## Files and reproducibility

- `src/hallcyl/ml_assist.py`: standalone optional implementation.
- `tests_device/test_ml_assist.py`: seven passing tests covering scaling/serialization, split leakage, OOD rejection, actual Poisson residual correction, physical-gate failure, local current projection, exact boundaries, incompatible sources, and excessive corrections.
- `scripts/study_ml_assist.py`: reproducible generation, splitting, fitting, testing, projection, and correction benchmark.
- `sample_results/v5_ml/ridge_surrogate.json`: fitted model, normalization, empirical residual summaries, and provenance.
- `sample_results/v5_ml/solver_training_data.npz`: all generated inputs/outputs, disjoint split IDs, test predictions, projected currents, and corrected manufactured potentials.
- `sample_results/v5_ml/study_report.json`: complete measured results, timing scope, source hashes, and limitations.
- `docs/ML_INDEPENDENT_REVIEW_V5.md`: independent checks of the saved split,
  normalization, predictions, source hashes, benchmark interpretation and
  future acceptance gates.

```bash
PYTHONPATH=src python -m unittest discover -s tests_device -p test_ml_assist.py -v
PYTHONPATH=src python scripts/study_ml_assist.py
```
