# Results: conservative learned ion-moment predictor (v8)

Pre-registration: `docs/FLOW_MOMENT_PREREG_V8.md` (written before data). Code: `scripts/flow_moment_v8.py`,
`scripts/flow_moment_model_v8.py`. Evidence: `results/flow_moment_v8/` (plan, data hashes, training and
evaluation reports; the 406 MB of snapshots are regenerable and not committed).

## Data
- **Runs:** 34 coupled runs at 3×8×8 (512 steps each, 1 ns). All accepted; none failed.
- **Windows:** 1140 training and 228 validation windows of K = 32 steps; 57 windows in each of the 6 test runs.
- **Labels:** exact face transfers and ionization. Per-cell ion continuity closes to 1e-16.

## Pre-registered outcomes (skill = 1 − Σ error / Σ error of `rate`, test set)
| Arm | Skill vs `rate` | 95% interval (runs × training seeds bootstrap) |
|---|---:|---|
| persistence | 0.450 | [0.438, 0.464] |
| cnn | 0.475 | [0.471, 0.480] |
| dtrn | 0.475 | [0.470, 0.480] |
| dtrn_uniform | 0.472 | [0.467, 0.477] |
| dtrn_noattn | 0.473 | [0.469, 0.479] |

- **Primary, `dtrn` − `cnn`:** −0.0002, interval [−0.0039, +0.0033]. **NOT_SEPARATED.**
- **Field alignment, `dtrn` − `dtrn_uniform`:** +0.0029, interval [−0.0006, +0.0062]. Not separated.
- **Attention, `dtrn` − `dtrn_noattn`:** +0.0011, interval [−0.0029, +0.0049]. Not separated.
- **Parameter counts:** 39.2k–40.5k, matched to within 3%. Every arm conserves inventory exactly (flux form).
- **Twin noise reference:**
  - `rate` error is 1.96× the noise reference. That is expected: it is a noisy past realization predicting a
    noisy future one.
  - Every learned arm sits at **1.02–1.04×** the noise reference, i.e. essentially at the particle-noise floor.

## Post-hoc (added after seeing the results; clearly not pre-registered)
- **Best classical baseline:** `rate` lost to `persistence`, so the strongest classical predictor is
  persistence (no change).
- **Long-window rates:** classical mean-rate baselines over 128 steps and over the whole history scored 0.36
  and 0.41. Both are below persistence.
- **Learned vs persistence:** the skill difference is +0.025 for `cnn` [+0.014, +0.035] and +0.024 for
  `dtrn` [+0.015, +0.035]. That is about 4.5% lower squared error than the best classical predictor.

## Scoring of the written predictions
| Prediction | Belief | Outcome |
|---|---:|---|
| `rate` beats `persistence` | 95% | ✗ (particle noise doubles the rate error) |
| Any learned arm beats `rate` by >10% skill | 35% | ✓ (47%, but mostly by denoising) |
| Primary NOT_SEPARATED | 60% | ✓ |
| DTRN_HELPS | 30% | ✗ |
| Field alignment matters | 25% | ✗ (+0.3% skill, not separated once seed variance is included) |
| Learned errors ≥ 2× noise reference | 70% | ✗ (1.02–1.04×; at the floor) |

## Reading
- **What the models learn:** best epochs were 3–5 for every arm. The models learn the conditional mean of the
  32-step ion exchange quickly, then only fit noise.
- **What limits them:** in this start-up window, the predictable part is small next to particle noise.
  Every learned arm reaches the noise floor, so architecture cannot matter here. That is why the DTRN
  structure (field-aligned rotations, global attention) gives no measurable gain over a local CNN.
- **What is real:** a learned, conservative predictor beats the best classical estimate by a small, clear
  margin (≈4.5% MSE) and is noise-limited.
- **Not shown:** steady-state or long-horizon prediction. The simulator cannot yet reach steady operation
  (~1e5 steps). Testing whether structure matters needs longer horizons, where signal exceeds noise. That in
  turn needs faster heavy-species time-stepping, such as neutral subcycling, before learned acceleration is
  worth revisiting.

## Corrections after the 2026-12-13 code review
- **Bootstrap:** the first version resampled test runs only. The pre-registration specified runs *crossed with
  training seeds*, so the intervals above now resample seeds as well, independently per arm. The primary interval widened
  from [−0.0017, +0.0014] to [−0.0039, +0.0033] and is still NOT_SEPARATED. The field-alignment contrast, first reported
  as "separated, but tiny" ([+0.0023, +0.0037]), is **not separated** under the specified bootstrap.
- **Starting point:** the pre-registration says learned arms "start as `rate`". With a zero-initialized head, the
  softplus ionization term is 0.17·s rather than 0 in cells with no recent ionization, so an untrained arm's error is
  0.992× `rate`, not exactly 1. This has a negligible effect on the results.

## Deviation found in the 2026-12-13 bug sweep
- The pre-registration says the output head starts at zero, "so the arm starts as `rate`". The ionization output is
  S = s·softplus(4(prev_s/s + ds))/4, which is not prev_s at ds = 0 (softplus(x) ≠ x).
- At initialization, a zero-head arm's S inventory is +29.7% over `prev_s` on the first test run, and its skill vs `rate`
  is 0.0079, not 0.
- Every learned arm uses the same parametrization, so the arm contrasts (primary, field alignment, attention) compare
  like with like. The offset is small against the trained skills (~0.47). The results were not retrained; a future
  version should use softplus(softplus⁻¹(prev_s) + ds) so the zero head is exactly `rate`.

## Rerun with the corrected head (2026-12-13, `results/flow_moment_v8b`)
The ionization output was changed to S = (s/4)·softplus(softplus⁻¹(max(4·prev_s/s, 10⁻³)) + 4·ds). At ds = 0
this is `prev_s` wherever prev_s ≥ 2.5×10⁻⁴·s. A zero-output arm now has skill 1e-5 against `rate` (v8:
0.0079) and S inventory +0.04% (v8: +29.7%). The same data, split, seeds and budget were used. Only the
head changed: `scripts/flow_moment_v8.py train --source-head exact_rate`. The v8 results are kept unchanged
in `results/flow_moment_v8`.

| | v8 (softplus head) | v8b (exact `rate` head) |
|---|---|---|
| Skill vs `rate`: persistence | 0.4501 | 0.4501 |
| cnn / dtrn / dtrn_uniform / dtrn_noattn | 0.4747 / 0.4745 / 0.4716 / 0.4734 | 0.4705 / 0.4729 / 0.4708 / 0.4723 |
| Primary dtrn − cnn (95% CI) | −0.0002 [−0.0039, 0.0033] | +0.0025 [−0.0025, 0.0071] |
| Classification | NOT_SEPARATED | NOT_SEPARATED |
| Field alignment dtrn − uniform | +0.0029 [−0.0006, 0.0062] | +0.0021 [−0.0029, 0.0073] |
| Attention dtrn − noattn | +0.0011 [−0.0029, 0.0049] | +0.0006 [−0.0046, 0.0055] |
| Learned − persistence (post hoc) | 0.022–0.025 | 0.020–0.023 |

The pre-registered conclusion is unchanged: the field-aligned DTRN arm is not separated from the CNN.
Every learned arm still beats persistence by about 0.02.
