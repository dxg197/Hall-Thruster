# Claude Code assignment: Hall thruster CNN v0.6

## Starting state

Work from the complete `hall_thruster_framework_v6` archive. Read
`docs/FINAL_CNN_HANDOFF_V6.md`, `docs/CNN_CORE_V6.md`,
`docs/CNN_EXPERIMENT_V6.md`, `docs/CNN_INTEGRATION_V6.md`,
`docs/CNN_INDEPENDENT_REVIEW_V6.md` and the current-solver document.

The user requires a conventional annular xenon thruster, full nonaxisymmetric
native cylindrical coordinates, current-derived magnetic fields with moving-charge
feedback, thermal/material/feed/power dynamics, M1-first operation and GPU growth.
Preserve those requirements. The shipped source is a development framework with
unresolved numerical and physical limitations, not a validated thruster product.

The JAX CNN is implemented and trained. It has 12,801 parameters and predicts a
potential correction for the actual nonsymmetric Hall-current matrix. It uses
angular circular padding, factorized 3D residual convolutions, explicit geometry,
training-only volume-weighted normalization, and physical correction/fallback.
The direct physical solver remains default. The CNN model is opt-in.

## Evidence you must preserve

- There are 200 synthetic states in 40 groups, split 24/8/8 groups into
  120/40/40 training/validation/test states. Every group contains five related
  prescribed snapshots. These are not kinetic trajectories or measured hardware.
- Best weights are validation epoch 19. Training ran once, stopping at epoch 59.
  The final test set is exposed now and cannot be reused as untouched validation
  of an improved model.
- Raw median potential error is 4.21% versus 1.95% for previous/axial history;
  raw median face-current relative error is 432.36% versus 27.40%.
- None of 40 proposals improves the true initial residual; 15 pass the range
  envelope. The checked controller selects zero. All corrected results meet
  the original physical tolerances.
- Unconditional CNN/previous/extrapolated ILU-GMRES total iterations are
  284/270/246. The CNN does not accelerate the measured solve. Timing includes
  physical assembly in one total and separates it in another.
- The first benchmark had a timing-order issue: inference ran before an
  out-of-range rejection. Only benchmark ordering was corrected, using the same
  weights/data; both reports and revision provenance remain in the archive.
- The device current-grid refinement remains unresolved: finest tested pair
  differs by 10.35%. V6 does not change this discretization.
- The matched-mesh, eight-step coupled comparison completes 17 closure calls;
  all 17 reject the synthetic training envelope before inference. This validates
  loading, rejection and ordinary physical continuation, not successful learned
  proposals inside coupled operation. The separate current benchmark performs
  actual CNN inference and physical correction on all 40 held-out states.

## First reproducibility check

Install a clean Python environment and run the full suites with JAX enabled.
Replay the saved model in a copy of its evidence directory. Verify the model,
dataset, feature and operator hashes and recorded split identities. Run the
short direct/GMRES/CNN coupled comparison. Read every rejection/fallback count.
Check the original current/energy ledgers, not only the CNN loss.

```bash
python -m pip install -e '.[cnn,plots]'
export JAX_PLATFORMS=cpu
python scripts/verify_release.py
python scripts/study_cnn_device.py --output outputs/reproduced_device
```

## Work package 1: improve physical spatial accuracy

Address full-Hall transverse derivative reconstruction at insulating radial
walls and electrode intersections. Begin from the existing boundary audit;
it did not establish a zero-radial-electric-field bug. Retain ion current,
pressure and the entire conductivity tensor in the normal-current boundary
condition. Use the same accepted face currents for electrical work.

Compare a boundary-constrained higher-order method and an anisotropy-aware
conservative multipoint flux approach as appropriate. Demonstrate manufactured
full-PDE convergence including tilted fields, reversals and strong anisotropy.
Repeat the frozen-state device refinement and directional refinements. Report
potential, current, power and boundary flux norms. Passing a linear residual
alone cannot close this task. A changed numerical operator invalidates the
old trained model contract; retrain/revalidate under a new identity.

## Work package 2: align learning with solver usefulness

Keep the current model as the baseline. Implement a differentiable objective
combining cylindrical-volume potential error with properly normalized actual
current-equation residual and, where justified, face-current/terminal-work
error. Do not train on reference terminal-current boundary conditions. Confirm
the sparse/dense differentiable operator against the physical CPU operator and
check the objective's gradients with meaningful finite differences.

Design weighting and scaling from training/validation only. Record whether
the objective overweights easy local errors and misses expensive global modes.
Consider learning a coarse correction after ordinary smoothing, or a bounded
step with an explicit physical line search whose cost is included. Treat
additional physics/metric constraints as testable hypotheses.

Generate a new independent final holdout, with seeds/groups fixed before
selection. Retain the v6 test solely as an exploratory regression dataset.
Compare zero, axial, previous, extrapolated, Jacobi/ILU, direct and any suitable
conventional multigrid/recycling baseline. Use identical physical tolerances.
Report aggregate and worst-case error, iterations, matvecs, accepted proposals,
domain rejections, direct fallbacks and end-to-end cost including transfers.
Separate first-state and continuation cases and avoid selecting a winner on
the median alone. No relaxed physical tolerance may be counted as acceleration.

## Work package 3: representative data and coupled rollouts

Record complete assembled closure states from accepted device runs: density,
temperature, collision rate, native B and ion cell/face currents, boundary
terms, source geometry, electrode values, mesh, ordinary baseline, reference
solution, residual/current/work status, and source identities. Current-step
labels are targets/evaluation only. Track how every case was generated and
whether its spatial/temporal/particle errors are controlled.

Split complete operating runs, random seeds and geometries. Include independent
magnetic profiles, voltage/feed steps, current limits and wall/cathode regimes.
Keep the training envelope fitted from training states alone. Do not edit its
ranges after inspecting deployment rejections. A scalar envelope is a screening
tool, not uncertainty calibration. Validate a future model in full autonomous
coupled trajectories with all current, particle and energy ledgers active.

## Work package 4: M1 and GPU deployment

Start with a float64 CPU physical reference and float32 CNN. Test the exact
convolution operations on M1/Metal separately; its experimental support and
float64 limitations mean the full physical solve cannot simply be assumed to
move unchanged. Record machine/OS/versions/cores, compile and warm timings,
transfer costs, memory, preconditioner setup and full-driver bottlenecks.

Do not optimize a 384-cell CNN in isolation and call it thruster acceleration.
Profile larger meaningful grids only after their numerical accuracy and
runtime are controlled. If another solver or backend wins, retain it as the
default and keep the learned model optional.

## Work package 5: future physical ML

After trustworthy data exist, prioritize conservative flow moments and face
fluxes, then a constrained electron-transport closure, then uncertainty/noise
estimation and adaptive effort. No such model is trained in v6. Do not smooth
away azimuthal modes, phase, growth rates, energetic tails or intermittent
wall impacts. Preserve raw fields and compare classical sampling/filtering
methods. Validate multi-step inventories, current, power and spectra.

## Completion criteria for the next handoff

Deliver a complete source ZIP with every runtime import, driver/config, data,
weight file, dependency declaration, source/data manifest, executed logs and
reproduction instructions. Include an updated plain-language report and
developer assignment. Clearly distinguish implemented, executed, calibrated
and proposed features. Keep negative results and failed cases.

The minimum useful improvement is a reproducible gain on a fresh held-out
problem at equal physical accuracy, with honest full cost and acceptable worst
cases. If that does not occur, report the result and retain the strongest
ordinary solver. Never present a prettier potential or smaller training loss
as evidence of accurate current, faster solving or validated thruster operation.
