# Cylindrical CNN experiment and handoff — v0.6

## Result and current recommendation

The project now contains a trained, saved, reloadable JAX convolutional neural network that operates on the actual cylindrical Hall-current problem. The complete generation, training, held-out evaluation, physical correction and rejection paths have been executed. **This checkpoint is a working research component, but it is not yet a useful accelerator.**

On 40 held-out states from eight independent prescribed sequences, the median uncorrected potential error increased from **1.95% for the previous-state/axial baseline to 4.21% for the CNN proposal**. The median uncorrected face-current error increased from **27.4% to 432%**. The unchanged physical solver subsequently recovered accepted solutions for every strategy. The CNN's combined range/residual gate used **zero of 40 proposals**. Keep ordinary physical solves as the operational default and retain the checkpoint for a transparent, reproducible research baseline.

These results are recorded in [study_report.json](../sample_results/v6_cnn/study_report.json), [training_report.json](../sample_results/v6_cnn/training_report.json) and [derived_summary.json](../sample_results/v6_cnn/derived_summary.json). The plots are in [cnn_study_figures.pdf](../sample_results/v6_cnn/plots/cnn_study_figures.pdf). No training was repeated or tuned after inspecting the test results.

## What the CNN actually does

The physical current solver first assembles its finite-volume matrix and source from electron density, electron temperature, collision frequency, magnetic field, ion current and electrical boundary conditions. It solves

\[
A(n_e,T_e,\nu,\mathbf B)\,\phi=b.
\]

The Hall conductivity makes this matrix nonsymmetric. The iterative path therefore uses GMRES. The training references are direct solutions of this same operator, including its electrode and insulating-wall boundary treatment. This is not a manufactured Poisson training problem.

The CNN receives a physically available starting potential and the current operator's inputs. It predicts a potential **correction in volts**:

\[
\phi_{\rm proposal}=\phi_{\rm baseline}+f_{\rm CNN}(X).
\]

For the first state of a sequence, the baseline is the declared linear axial voltage profile. For subsequent states, it is the preceding accepted direct physical solution in the same sequence. The current state's reference potential is used only as a training label or evaluation target. No reference electrode current is supplied as an input. Electrode current is an output recovered from the proposed or accepted potential.

Every accepted solution still comes from the actual double-precision physical solve. A prediction can improve its starting guess, but it cannot bypass the true matrix residual or local face-current continuity gate. A lower initial residual alone does not guarantee fewer iterations, accuracy in a different physical regime, or a correctly discretized plasma model.

This particular study uses **previous accepted direct history on prescribed states**. It is not an autonomous time rollout and does not test learned prediction of particle motion, neutral depletion, temperature evolution, coil response or a self-consistent plasma discharge. The integrated device controller is a separate test surface.

## Cylindrical geometry and feature contract

The mesh is a full annulus with native axis order `(r, theta, z)`:

| Property | Value |
|---|---:|
| Radial, angular, axial cells | 4 × 12 × 8 |
| Total cells per state | 384 |
| Inner and outer radii | 0.03 m and 0.05 m |
| Axial length | 0.03 m |
| Angular extent | 2π, periodic |
| Input tensor | `[batch, r, theta, z, 22]` |
| Output correction | `[batch, r, theta, z]`, V |

Cells are not independent training samples. All five related states and all their cells stay in the same sequence group.

`src/hallcyl/cnn_features.py` is the single feature implementation used by the study and the integrated controller. It builds 22 dimensionless channels using the following fixed physical scales before training-only channel normalization:

| Channels | Physical quantity | Fixed divisor / interpretation |
|---|---|---|
| 1 | Electron density | 10¹⁷ m⁻³ |
| 2 | Electron temperature | 10 eV |
| 3 | Collision frequency | 10⁸ s⁻¹ |
| 4–6 | Native magnetic components Br, Bθ, Bz | 0.01 T |
| 7–9 | Native ion-current density components Jr, Jθ, Jz | 100 A m⁻² |
| 10 | Baseline potential relative to cathode | 100 V |
| 11 | Local Jacobi residual correction | `(b − A phi_baseline) / diag(A)`, divided by 100 V |
| 12–13 | Radial and axial position within the channel | Unit interval |
| 14 | Radius | 0.04 m |
| 15 | Radial cell width | 0.005 m |
| 16 | Angular arc width `r dtheta` | 0.01 m |
| 17 | Axial cell width | 0.005 m |
| 18–21 | Cells adjacent to inner wall, outer wall, anode and cathode | Four binary masks |
| 22 | Anode-to-cathode voltage | 100 V |

There is no absolute angular coordinate channel. Adding a constant to both electrode potentials and the baseline leaves the features unchanged. The native vector components describe local cylindrical components; the CNN is not asserted to be a general tensor-equivariant physical operator.

The saved contract binds feature order, original physical units, normalization scales, geometry, axis order, target units and exact source hashes of the physical operator, mesh, constants and feature builder. A different mesh or operator requires an explicitly compatible model. A model does not become resolution independent merely because it uses convolutions.

The runtime APIs are:

```python
from hallcyl.cnn_features import (
    FEATURE_NAMES, FEATURE_UNITS, feature_contract, operator_contract,
    axial_linear_potential, build_cnn_features, validate_cnn_context,
)

baseline = axial_linear_potential(system)  # or previous accepted potential
features = build_cnn_features(
    system, baseline, expected_contract=model.geometry_contract
)
check = validate_cnn_context(
    system,
    feature_spec=model.geometry_contract,
    domain=model.metadata['training_domain'],
)
```

The deployment controller checks the domain before inference. The code above illustrates the independent APIs; callers should perform the range check before spending time constructing prediction inputs.

## Data, split and physical scope

The generation specification was saved before any data were generated. The seed is 20261218. Forty independently parameterized sequences each contain five smoothly varying prescribed states, for 200 states in total:

| Split | Complete groups | States | Use |
|---|---:|---:|---|
| Training | 24 | 120 | Gradient updates, channel normalization and domain ranges |
| Validation | 8 | 40 | Early stopping and checkpoint selection |
| Test | 8 | 40 | Final measurements only |

The test group IDs are `33, 27, 11, 39, 0, 7, 16, 5`. The exact complete split is saved in [study_specification.json](../sample_results/v6_cnn/study_specification.json). No related states appear in different splits, and no test statistics enter normalization or the domain envelope.

The random initial operating parameters span nominal densities 0.7–1.6 × 10¹⁷ m⁻³, temperatures 4–11 eV, collision frequencies 2 × 10⁷–1.8 × 10⁸ s⁻¹, radial magnetic amplitudes 4–14 mT at 4 cm radius, and voltages 60–140 V. Smooth state-to-state drifts are then applied. Density and temperature vary with angular modes 1 or 2, phase and axial location. The radial density gradient, ion-current amplitude, magnetic tilt and azimuthal component also vary. The exact parameters of all groups are saved in [sequence_parameters.json](../sample_results/v6_cnn/sequence_parameters.json).

The analytic magnetic family is `Br ∝ 1/r`, `Btheta ∝ 1/r`, with spatially constant Bz. It satisfies the continuous cylindrical divergence constraint for this family. **These fields are prescribed rather than calculated from coils in this training dataset.** Collision frequency and ion current are also prescribed; they do not come from a time-evolved xenon collision and particle-flow trajectory here. Sequence step has no physical time unit.

The data exercise the actual anisotropic, nonaxisymmetric current operator. They do not validate the framework's magnetic circuit, thermal feedback, ionization rates, wall models, breathing modes, spokes, kinetic fluctuations or hardware power balance. The v5 discretization is unchanged, and the previously identified device-current spatial-convergence issue remains a separate numerical priority.

## Model and training

The model is a genuine pure-JAX neural network with autodifferentiation and Adam updates. It has a pointwise stem, four residual blocks of width 16 and a scalar output head. Each block uses a `(1,3,3)` convolution followed by `(3,1,1)`, so information couples all three cylindrical directions. It uses SiLU nonlinearities, a residual scale of 0.25 and **12,801 trainable parameters**.

Only theta uses circular padding. Radial and axial latent arrays use zero padding; physical masks and metrics are inputs. This padding is a network convention, not an imposed physical sheath boundary condition. The float32 model does not replace the float64 physical operator.

The loss is the sample average of cylindrical-volume-weighted squared potential-correction error divided by `(100 V)²`. Channel means and standard deviations are calculated from training states only. The fit used batch size 8, learning rate 0.001, global gradient clipping at 5, an epoch budget of 120 and patience 40. Initialization and training shuffle seeds are 197 and 4197.

| Training result | Value |
|---|---:|
| Best validation epoch, restored checkpoint | 19 |
| Epochs completed before early stop | 59 |
| Optimizer updates | 885 |
| Initial normalized validation MSE | 0.00150995 |
| Restored normalized validation MSE | 0.000951576 |
| Initial normalized training MSE | 0.00351663 |
| Restored normalized training MSE | 0.00189731 |
| Full fit time | 15.912 s |
| First update compilation plus execution | 0.537 s |
| Initial evaluation compilation plus execution | 0.600 s |

The network fits the chosen training objective and improves validation MSE. That result does not establish useful warm starts: the held-out comparisons below measure that separately. Later training epochs reduce training loss while validation becomes worse, which is why the best validation checkpoint is restored.

The executed environment used JAX 0.12.1 on a Linux CPU. It was not an M1, Metal or GPU performance test.

## Held-out raw predictions

Potential error is the cylindrical-volume-weighted L2 norm of the potential difference divided by the same norm of the direct reference. Current error is the L2 norm of the difference of integrated face currents divided by the norm of the direct face currents. These quantities are not errors in thrust or efficiency.

| Raw, unaccepted field | Median relative potential error | Worst relative potential error | Median relative face-current error | Worst relative face-current error |
|---|---:|---:|---:|---:|
| Previous accepted / axial baseline | 1.954% | 39.302% | 27.405% | 1,495.657% |
| CNN proposal | 4.211% | 37.680% | 432.360% | 1,379.982% |

The worst potential case is group 0, step 0 for both methods. The worst baseline current case is group 5, step 0; the worst CNN current case is group 16, step 0. These cases and all other cases are retained in the report.

The first state of each group is a harder cold start. Across those eight states, the median raw potential error changes from 18.29% to 16.82%, but the median raw current error worsens from 467.8% to 758.4%. Across the 32 continuation states, potential error changes from 1.44% to 3.96%, and current error from 16.38% to 343.88%. A modest improvement to one cold-start potential metric is insufficient to justify deployment.

Electrical output also shows why a plausible potential image is not an acceptable physical answer. The reference anode currents span 0.421–11.063 A and reference terminal powers span 28.58–1,405.44 W within this artificial data family. Before correction, median absolute anode-current error is 1.390 A for the baseline and 2.420 A for the CNN. The CNN's worst raw terminal-power error is 10.12 kW. Those raw values are explicitly unaccepted diagnostics; they never become simulation outputs.

Current depends on potential gradients and the anisotropic conductivity. Potential MSE alone does not strongly control the quantities the current solver needs. The observed failure is consistent with that mismatch, but this experiment does not isolate a single cause; limited independent groups, extrapolation, model receptive field and the mixture of cold and continuation cases can also matter.

## Domain checks and physical correction

The training domain is the observed range of physical summary quantities from training groups alone, padded by 10% of each observed span. It includes density, temperature, collision rate, magnetic magnitude and components, discharge voltage, ion current, radial boundary current and imposed inductive field. Zero fields are not silently allowed arbitrary extrapolation. All range checks and their reasons are recorded.

Fifteen held-out states from three groups are inside this box; 25 states from five groups are rejected. Among the 15 eligible states, median raw potential error is 2.58% for the baseline and 4.35% for the CNN, and median raw current error is 56.4% versus 644.3%. The poor result therefore persists in the range-eligible subset.

The benchmark additionally requires a strictly lower true matrix residual than the baseline. No CNN proposal passes that test, including the 15 eligible states. The integrated controller permits equality at its default residual ratio of 1; no measured case is on that equality boundary, so this policy detail does not affect these results. Domain acceptance is a range check, not a guarantee about spatial patterns or state-family compatibility.

An explicit high-density/high-voltage probe was rejected. A mismatched mesh contract was also rejected. A three-cell angular shift, including the periodic seam, produced exactly shifted features and CNN correction values in this executed CPU check. The feature tests separately exercise gauge invariance, nonfinite inputs and schema mismatches.

All iterative strategies use `rtol=1e-12`, `atol=1e-14`, restart 40, a maximum of 100 restart cycles and the same ILU preconditioner settings. Iteration counts below are inner GMRES callbacks, not restart cycles. ILU construction is included anew for each solve. All strategies must satisfy the unchanged local current gate of 1e-8. Direct recovery is available if the iterative path fails, but **no fallback was needed in this benchmark**.

Across every method, case and timing repeat, the largest corrected potential error against the direct solution is 1.05 × 10⁻¹² and the largest corrected face-current error is 3.12 × 10⁻¹¹. The largest true relative matrix residual is 8.59 × 10⁻¹³ and the largest relative local current residual is 6.27 × 10⁻¹¹. For the unconditional CNN path specifically, corrected potential/current errors are at most 6.31 × 10⁻¹³ / 3.71 × 10⁻¹². Its largest absolute anode-current and terminal-power differences are 7.23 × 10⁻¹¹ A and 7.50 × 10⁻⁹ W.

Terminal-minus-face electrical-work defects are retained for each solve. The maximum absolute defect across all methods is 1.15 × 10⁻⁷ W, compared with 1.84 × 10⁻¹⁰ W for the direct reference. This is an algebraic electrical-work consistency check. It does not establish accuracy of wall heat, electron energy loss or thrust.

## Iterations and honest cost comparison

The strongest simple iterative baseline here is linear extrapolation from the preceding two accepted potentials when that history exists. It falls back to previous/axial history at the beginning of each group. Every method sees the identical assembled current problem.

| Starting strategy | Total inner iterations, 40 states | Sum of per-case median solve/preparation time | Same total including shared assembly |
|---|---:|---:|---:|
| Zero | 291 | 0.1819 s | 0.2714 s |
| Axial linear | 286 | 0.1798 s | 0.2693 s |
| Previous accepted / axial | 270 | 0.1777 s | 0.2672 s |
| Extrapolated / previous | 246 | 0.1754 s | 0.2649 s |
| Unconditional CNN proposal | 284 | 0.2901 s | 0.3796 s |
| Domain/residual-gated CNN | 270 | 0.2223 s | 0.3118 s |
| Direct solve | Not iterative | 0.1524 s | 0.2419 s |

There are three randomized strategy-order timing repeats per case. Totals are sums of the median total per case, not a claimed long-run throughput distribution. Preparation includes guess construction, feature building, prediction/context checking and residual comparisons when performed. Physical costs include ILU setup, the solve, acceptance and current recovery. Shared assembly contributes 0.08947 s across the 40 cases and is shown explicitly in the last column. The gated path checks the domain before inference and skips feature construction/prediction on rejected states.

Cold single-state inference compilation plus execution is another **1.089 s**, reported separately from warm solve timing. This very small mesh favors direct sparse solves; the timing does not establish scaling, M1 performance, GPU performance or whole-device acceleration. The operational conclusion is supported by both iterations and full measured warm cost: the CNN offers no benefit here.

## Artifacts, reproduction and provenance

The result directory includes the full physical states, fixed split IDs, features, reference fields and currents, correction labels, training history, model weights, raw predictions, corrected predictions, domain checks and every per-case timing/physical diagnostic. Arrays use NPZ without pickle. Model metadata and weights use JSON plus NPZ.

For a new environment, install the project's optional ML requirements, then use the following commands from the repository root. Choose a fresh output directory for a new study so the shipped evidence is retained:

```bash
python -m pip install -e '.[cnn,plots]'
python scripts/study_cnn_assist.py --output sample_results/my_new_cnn_study
python scripts/plot_cnn_study.py --input sample_results/my_new_cnn_study
```

The script also supports `--stage generate`, `--stage train` and `--stage evaluate`. Staged loads reject a dataset whose SHA256 differs from the generation report, and evaluation rejects a dataset that differs from the checkpoint's recorded training artifact. Feature and operator source changes also require a new compatible dataset/model contract. Exact timing reproducibility is not expected across hardware or library versions.

There was **one training run and two evaluations of the same checkpoint**. The first evaluation unnecessarily performed CNN inference before the domain rejection in its gated timing path. The second evaluation corrected that ordering to match deployment. It changed no weights, data, split, physical equations, tolerances or model selection. All raw and corrected prediction arrays are bitwise identical between evaluations. The original report and predictions remain available; the measured-source snapshot and revision manifest identify both timings.

After the final measurement, dataset/checkpoint SHA256 rejection guards were added. They were checked using deliberately altered temporary artifacts, without a further fit or evaluation. [provenance_verification.json](../sample_results/v6_cnn/provenance_verification.json) records this post-measurement guard-only source change and the exact measured-source snapshot.

The immutable data and weight digests for this result are:

```text
dataset.npz:
0cb68fc02fd8fce5ef4ce2300c9844e5589dd7a7860406989077c0aae029d0ae
model/weights.npz:
42ba0c46ce7d41473e142399bbe73781e6df74596b991a3e585877dec1f20ab1
```

## Next experiment

The next model should target a quantity that helps the actual solve. A useful candidate is a potential-plus-true-residual or face-current objective, with all terms normalized using training data and physical scales. Another candidate is learning a coarse, slowly varying potential correction while the numerical method resolves the remaining error. Those are proposals for a new experiment, not capabilities already demonstrated by this checkpoint.

Predeclare the new objective and baselines, tune only on training/validation groups, and obtain **fresh final held-out sequences**; the present test groups are now exposed evidence. Compare against previous-state and extrapolated guesses, ILU and direct/coarse-grid methods. Include difficult cold starts, rapid but physically admissible changes, varied azimuthal modes and independent device trajectories. Keep full feature/inference/gate costs and rejected cases in the totals.

Only after a new model shows reliable cost reductions should it become a default solve option. Particle-flow forecasting, PIC-noise filtering and learned transport closures require separate data, conservation constraints and validation. This implementation creates the machinery to test those ideas without confusing a smooth neural output with a physically accepted solution.
