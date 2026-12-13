# Results: learned admissible stabilization closure for `compatible_corner` (v8)

Pre-registration: `docs/STABILIZATION_CLOSURE_PREREG_V8.md`. Code: `src/hallcyl/stabilization_closure.py` (opt-in hook via
`compatible_options={'stabilization_closure': ...}`) and `scripts/stabilization_closure_v8.py`. Evidence:
`results/stabilization_closure_v8/` (plan, trained closures and histories, gradient check, 594 evaluation rows
(495 of them compatible-corner solves with a work audit), report).

## Verification of the construction
- **Zero closure:** bit-identical matrix, right-hand side and potential.
- **Constant scale:** a constant scale reproduces the stabilization coefficient exactly.
- **Admissibility, over 495 production solves:**
  - work-identity residual ≤ 8.6e-15 relative;
  - Hall work ≤ 7.6e-19 relative and dissipation ≥ 0 everywhere, **in the total-force (E+P) inner product**,
    where both hold by construction (see the second correction below for the electrical ledger);
  - log-scale bounded in [−5, 5].
- **Training path:** the fast re-solve matches the production solver to 1e-15. The adjoint gradient matches central finite
  differences to ≤ 1e-6, which is the FD noise level.
- **Correction to the pre-registration text ("vanishes where r = 0"):**
  - The residual R w is exactly zero only for fields that depend on z alone.
  - For radial and azimuthal variation, |Rw|/|w| decays like h^1.5 (radial) to h^2 (azimuthal):
    - r: 3.3e-2 → 1.2e-2 → 4.1e-3;
    - cos θ: 1.5e-1 → 3.8e-2 → 9.6e-3 (3×8×8 → 6×16×16 → 12×32×32).
  - So the closure rescales a term that vanishes under refinement, but not one that is zero for every linear field.

## Training (32 training and 8 validation random cases, grids 3×8×8 and 6×16×16)
| Arm | Parameters | Validation loss change vs `base` | Best iteration |
|---|---:|---:|---:|
| `const` | 1 | −0.040 (scale e^0.24 = 1.27) | 3 |
| `field` | 10 | −0.110 | 3 |
| `field_hall` | 13 | −0.156 (ω = 1.17, 1.74, 1.50) | 20 |

## Pre-registered primary outcome (24 fresh test cases, seed 20261213, held-out grid 9×24×24)
**`field_hall` vs `const`:** geometric-mean error ratio 0.961, 95% interval [0.920, 1.011]. **NOT_SEPARATED.**

## Secondary (geometric-mean ratio of ½(log E_flux + log E_pot), 95% case-bootstrap interval)
| Contrast | 3×8×8 | 6×16×16 | 9×24×24 |
|---|---|---|---|
| `field_hall` vs `const` | 0.94 [0.86, 1.03] | 0.95 [0.88, 1.02] | 0.96 [0.92, 1.01] |
| `const` vs `base` | 0.99 [0.97, 1.01] | 1.00 [0.98, 1.02] | 0.97 [0.94, 0.99] |
| `field` vs `const` | 1.00 [0.95, 1.05] | 1.00 [0.95, 1.04] | 0.96 [0.91, 1.00] |
| `field_hall` vs `field` | 0.94 [0.88, 1.01] | 0.95 [0.87, 1.03] | 1.00 [0.95, 1.07] |
| **`hall_physics` vs `base`** (0 learned params) | **0.96 [0.92, 0.99]** | **0.94 [0.92, 0.97]** | **0.96 [0.94, 0.98]** |
| `field_hall` vs `base` | 0.93 [0.86, 1.01] | 0.95 [0.88, 1.02] | 0.93 [0.88, 0.99] |
| `boundary_constrained` vs `base` (context) | 0.63 [0.54, 0.74] | 0.70 [0.55, 0.88] | 0.69 [0.53, 0.91] |
| `field_hall` vs `boundary_constrained` | 1.47 [1.23, 1.78] | 1.36 [1.06, 1.73] | 1.35 [1.03, 1.77] |

- **What improves:** the learned gain is almost all in potential error (`field_hall` vs `base` pot 0.90 [0.84, 0.96] at
  9×24×24). Flux error is unchanged (0.96 [0.89, 1.07]).
- **Worse than 2× `base`:** 1 test case at each grid. It is a variable-pressure case, with flux error up to 2.8× `base`
  (test_17 at 6×16×16: 4.5e-2 vs 1.6e-2).
- **Named cases (disclosed as seen):**
  - `field_hall` lowers potential error strongly on the coarse, magnetized cases (insulating wall 0.29 → 0.10 at 3×8×8;
    β=50 0.043 → 0.015).
  - It raises flux error up to 4× on the coarsest grid (radial 1.6e-2 → 6.6e-2).
  - Convergence order is not degraded; for example radial flux goes from order 0.75 to 2.24, because the coarse error
    is larger.
  - The unmagnetized case is unchanged (σ_A = 0).
- **Device (frozen state, no truth):**
  - The learned arms raise anode current by 4–9% over `base` at every grid (12×32×32: 1.478 → 1.543 A for `field_hall`),
    and raise the stabilization work share from 6.8% to 9.1%.
  - `hall_physics` changes it by < 0.02%.
  - `boundary_constrained` gives 1.90 A, so the scheme-to-scheme spread (~25%) dwarfs any closure effect.
  - This is an extrapolation risk: the device β and gradients lie outside the training family. There is no way to tell
    whether the shift is an improvement.

## Scoring of the written predictions
| Prediction | Belief | Outcome |
|---|---:|---|
| `const` beats `base` | 60% | ✓ only at 9×24×24 (0.97 [0.94, 0.99]); not at the training grids |
| `field` beats `const` by ≥10% at 9×24×24 | 45% | ✗ (0.96, not separated) |
| Primary HELPS | 35% | ✗ (NOT_SEPARATED) |
| `hall_physics` beats `base` | 25% | ✓ (4–6% at every grid; the one robust positive) |
| `field_hall` beats `field` | 30% | ✗ |
| Some case > 2× worse than `base` | 30% | ✓ (one variable-pressure case) |
| Learned gain shrinks from 6×16×16 to 9×24×24 | 70% | mixed (vs `const`: 0.95 → 0.96; vs `base`: 0.95 → 0.93) |
| Admissibility checks pass | 99% | ✓ |

## Conclusions
1. **Admissibility works; the gain does not.** A learned, admissible, consistent closure of the compatible stabilization
   can be built and verified: zero Hall work, non-negative dissipation, an exact work identity, opt-in and bit-identical
   when off. But its accuracy gain over a single tuned coefficient is **not separated** from zero on fresh cases (≈4%).
   It also trades flux accuracy for potential accuracy.
2. **The robust gain is the physics-fixed version.** Applying the corner Hall tensor to the unresolved residual
   (`hall_physics`, ω = 1, no learned parameters) gives a small, robust 4–6% improvement at every grid, and leaves device
   current unchanged. Unlike the DTRN finding (where fixed physics biases did not help), the fixed physics structure is
   the part that transfers here.
3. **The scheme choice matters far more.** The existing `boundary_constrained` scheme beats every compatible-corner arm
   by ~30% on this family. That is ~7× the learned gain.
4. **Recommendation:** keep the closure opt-in and research-only. Do not ship a learned closure as a default. If
   anything is adopted for `compatible_corner`, it should be `hall_physics`, after a device-level check. `legacy` + direct
   remain the defaults.

## Correction after the 2026-12-13 code review
- **Terminal-current contrast:** terminal current error is exact to roundoff (~1e-13) in the plain cases. Log-ratios
  of those values were noise and dominated the pre-registered terminal-current secondary, which first read 0.71
  [0.48, 1.00] at 9×24×24.
- **Fix:** the metric is now floored at 1e-10. `field_hall` vs `base` terminal current is then 0.88 [0.67, 1.06],
  0.95 [0.84, 1.07] and 1.03 [0.91, 1.25] at 3×8×8, 6×16×16 and 9×24×24: **not separated** at any grid.
- **Unaffected:** no other number in this document changes.
- **`boundary_constrained` context after the azimuthal-field guard:** 10 of the 24 test cases have an azimuthal Hall
  parameter above 2.5. The guard added after the review now refuses those cases for `boundary_constrained`.
  - On the 14 remaining cases, `boundary_constrained` vs `base` is 0.62, 0.60 and 0.59 at the three grids.
  - So the "~30% more accurate" context claim holds, and is ~40% on cases inside the guard's range.
  - All closure-study numbers were computed with `compatible_corner` operator v1, before the wall-cell weight fix (v2).

## Second correction (2026-12-13 bug sweep): Hall work in the electrical ledger
- The admissibility gates above evaluate uᵀHu and uᵀdiag(v)u with u the stabilized total force (E+P). The skew Hall
  part is zero there for any input, so that gate cannot fail.
- The audited electrical work pairs the stabilization current with the emf, which excludes pressure. There the Hall
  part does work wherever the pressure force is unresolved, as the physical Hall tensor does. On the 10 variable-pressure
  test cases at 3×8×8 it reaches **6.3e-4** of total work for `field_hall` and **1.3e-4** for `hall_physics` (signed:
  +17 W / −10 W). The pre-registered "< 1e-10" Hall-work gate is therefore met only in the force inner product.
- The force-inner-product dissipation also overstates the electrical stabilization work: 872 W vs 369 W on the worst
  case. No stored row has negative electrical stabilization work.
- `work_audit` now reports both splits (`closure_*_force_W` and `closure_*_electrical_W`, which sum to
  `stabilization_work_W`). The accuracy conclusions (primary contrast not separated; `hall_physics` SMALL) are unchanged:
  they never used these terms.
