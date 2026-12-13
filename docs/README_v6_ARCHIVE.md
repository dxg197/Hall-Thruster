# Hall thruster cylindrical CNN framework v0.6

Native full-angle `(r, theta, z)` xenon Hall multiphysics with an implemented,
trained JAX CNN and checked integration into the actual Hall-current solver.

**The first CNN model does not improve the held-out solves.** It remains optional;
the physical direct solve is the default. The framework is uncalibrated, and the
previous fixed-state current refinement still has a 10.35% finest-pair difference.
Read `docs/FINAL_CNN_HANDOFF_V6.md` and `CLAUDE_CODE_ASSIGNMENT.md` first.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cnn,plots]'
export JAX_PLATFORMS=cpu
python scripts/verify_release.py
python -m hallcyl device-run --config configs_device/quick_device.json --output outputs/quick
python -m hallcyl device-run --config configs_device/cnn_device_smoke.json --current-solver cnn --cnn-model sample_results/v6_cnn/model --output outputs/cnn
```

The CPU physical baseline uses NumPy/SciPy without JAX. The optional CNN uses
float32 JAX; physical acceptance remains float64. Recorded runs used Linux CPU.
No M1, Metal or discrete-GPU speed is claimed. A selected CNN mode with a missing
or incompatible model records rejection and uses the physical baseline.

## CNN scope

The model has 22 inputs, 16 hidden channels, four factorized 3D residual blocks,
and 12,801 parameters. Only angle wraps. Its potential correction must pass the
model/context, training-range and true-residual screens, then the original
physical solve and face-current checks. It does not predict particle flow,
denoise PIC moments or replace electron transport physics.

The first experiment uses 40 groups of five synthetic prescribed states, split
120/40/40 cases by whole groups. Median raw potential error is 4.21% versus 1.95%
for the previous/axial guess. Raw median face-current error is 432.36%. Zero of
40 proposals pass the quality gate. ILU-GMRES iterations total 284 from the
unconditional CNN, 270 from previous/axial and 246 from extrapolated history.
All corrected solves pass physical acceptance. Complete negative evidence,
weights and training histories are retained; no test-driven retuning occurred.

```bash
python scripts/study_cnn_assist.py --output outputs/new_cnn_study
python scripts/study_cnn_device.py --output outputs/device_comparison
```

Use a fresh output directory to preserve release evidence. The shipped model
is bound to the exact 4×12×8 mesh/geometry and current-operator source. Real
coil/core/particle states can reject its synthetic operating envelope even on
the same mesh. Rejection and fallback are visible in `current_solver_trace.json`.

## Physics branches

`hallcyl device-run` retains open Xe/Xe+ particles, fluid electrons, current-driven
coil and plasma/return sources, nonlinear magnetostatics, walls, feed, power,
cathode and wear. `hallcyl em-run` is the separate compatible full-Maxwell
particle/circuit reference. `hallcyl run` includes the separate TSC electrostatic
reference. The old `hallthruster` and Cartesian examples are historical.

The archive contains all runtime source/data, new model/dataset, tests, evidence
and handoffs. Historical v1-v5 reports remain historical; v6 governs active
development. See `THIRD_PARTY_NOTICES.md` and the SHA-256 source manifest.
