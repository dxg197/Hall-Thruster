# Pre-registration: learned admissible stabilization closure for `compatible_corner` (v8)

Written 2026-12-12, before any training data, training run or test-family evaluation existed.

## What was looked at before writing this
- **Stabilization sweep:** one exploratory sweep of the global stabilization coefficient (0.05, 0.25, 1, 4, 16)
  on the six named manufactured cases at 3×8×8 and 6×16×16 (scratch probe, not evidence).
  - Errors move by factors of 2–10.
  - The best coefficient differs by case and by metric: flux error vs potential error, from 0.05 to 16.
  - The unmagnetized case is unaffected (κ ∝ σ_A = 0).
- **Consequence:** the six named cases are **not pristine**. They are secondary, disclosed-as-seen tests.
  The primary test is a fresh random manufactured family whose seed is fixed below.

## Hypothesis and mechanism
- **Hypothesis:** in strongly magnetized, wall-bounded and variable-pressure cases, the `compatible_corner` error is
  dominated by how strongly the mimetic stabilization damps the unresolved part of the face force, r = (I − M) w.
  A *local, state-dependent* closure of that term should beat any single global coefficient.
- **Closure form:**
  - The face stabilization current is I_s = diag(1/d) Rᵀ (diag(v) + H) R w, replacing diag(A d κ).
  - v_f = A_f d_f κ_f · exp(s_f), with s_f = 5 tanh(θ·φ_f / 5). Here φ_f are 10 local features: bias, log(1+β),
    b_a² (field along the face normal), their product, wall/terminal adjacency and their β products, and axis.
  - H is skew-symmetric. It couples residuals of faces on different axes that share a corner, with weight
    ω_k · ¼ Σ_shared-corners skew(σ_A)_c[a, b] · √(A_f d_f e^{s_f} A_g d_g e^{s_g}), where k is the third axis.
  - This applies the corner Hall tensor to the unresolved residual, and it is the generator of a field-aligned
    rotation (the DTRN idea, here as an infinitesimal rotation in residual space).
- **Guaranteed by construction (to be tested):**
  1. Stabilization dissipation stays exactly (Rw)ᵀ diag(v) (Rw) ≥ 0, because v > 0 is bounded in
     [e⁻⁵, e⁵]·κ.
  2. The Hall part does exactly zero work, because H is skew.
  3. The audited compatible work identity still closes.
  4. The term vanishes wherever r = 0, so consistency and the asymptotic convergence order are unchanged:
     the closure only rescales an O(h²) term.
  5. The default (no closure) is bit-identical to the current scheme.
- **Not a physical-coefficient retune:** σ, ν, B, n and T are untouched. Only the numerical damping of the unresolved
  residual changes. It stays opt-in, and the defaults stay `legacy` + direct.

## Arms
| Arm | Learned parameters | Description |
|---|---:|---|
| `base` | 0 | Current default, stabilization 1. |
| `const` | 1 | One global log-scale. This is the **strong classical baseline** (a tuned coefficient). |
| `hall_physics` | 0 | `base` + H with ω = 1 (the full corner tensor on the residual; a fixed physics bias). |
| `field` | 10 | Learned dissipative field s_f. |
| `field_hall` | 13 | `field` + learned ω_r, ω_θ, ω_z. |

`boundary_constrained` (a different scheme) is reported only as context.

## Data
- **Random manufactured family:** the existing analytic cases with randomized parameters, seed **20261212**.
  - B direction uniform on the sphere.
  - Hall parameter β ~ logU(0.3, 100); ν ~ logU(1e7, 1e9) s⁻¹; n ~ logU(1e16, 1e18) m⁻³; T ~ U(2, 20) eV.
  - Anode ~ U(20, 60) V; perturbation ~ U(0.5, 4) V; azimuthal mode ∈ {1, 2, 3}; through-current ~ U(500, 2000) A/m².
  - Type: plain 30%, variable state/pressure 35%, insulating wall 35%.
- **Split:** 32 training cases and 8 validation cases (used for early stopping and the L2 choice only), plus
  **24 test cases drawn after training from seed 20261213**.
- **Grids:** training and validation on 3×8×8 and 6×16×16. Test on 3×8×8, 6×16×16 and **9×24×24
  (held-out grid)**. The named cases are also run at 12×32×32 for convergence order.
- **Truth:** the analytic potential and Gauss-integrated exact face currents. They are never from a finer grid.

## Training
- **Loss:** mean over training (case, grid) of ½(log E_flux + log E_pot), plus L2 1e-3·|θ|².
  - E_flux: area·distance-weighted RMS electron-face-current-density error over active faces, relative to the
    exact RMS.
  - E_pot: volume-weighted RMS potential error, relative.
- **Gradients and optimizer:** exact adjoint gradients (checked against finite differences); L-BFGS-B from θ = 0,
  ω = 0; at most 200 iterations.

## Metrics and decision rules (test family)
- **Per-case score:** e = ½(log E_flux + log E_pot) per (case, grid). Arm comparisons use the mean paired
  difference Δ = mean(e_arm − e_ref), with a 95% case-bootstrap interval (2000 resamples). exp(Δ) is the
  geometric-mean error ratio.
- **Primary: `field_hall` vs `const` on 9×24×24 (held-out grid).**
  - HELPS if the interval's upper end < log 0.9 (≥10% geometric-mean error reduction).
  - HURTS if the lower end > 0.
  - NOT_SEPARATED if the interval contains 0.
  - SMALL otherwise.
- **Secondary:**
  - the same contrast at 6×16×16;
  - `const` vs `base`; `field` vs `const`; `field_hall` vs `field`; `hall_physics` vs `base`;
  - per-type breakdown (plain, variable, insulating);
  - flux and potential separately;
  - terminal current error;
  - worst-case ratio (no case may be more than 2× worse than `base`; report the count);
  - named-case convergence order (3→12 grids), which must not degrade;
  - device: anode current on the frozen device state per arm. There is no truth here: report the spread and the
    stabilization-work fraction.
- **Admissibility:** checked on every test solve. Minimum stabilization dissipation ≥ 0, |Hall work| / |total work|
  < 1e-10, compatible identity residual < 1e-8 relative.

## Predictions (written before any results)
| Prediction | Belief |
|---|---:|
| `const` beats `base` (any amount, interval excludes 0) | 60% |
| `field` beats `const` by ≥10% (HELPS-level) at 9×24×24 | 45% |
| Primary `field_hall` vs `const` is HELPS | 35% |
| `hall_physics` beats `base` | 25% |
| `field_hall` beats `field` (interval excludes 0) | 30% |
| Some test case is more than 2× worse than `base` under `field_hall` | 30% |
| The learned gain shrinks from 6×16×16 to 9×24×24 (closure is a coarse-grid fix) | 70% |
| Admissibility checks all pass | 99% |
