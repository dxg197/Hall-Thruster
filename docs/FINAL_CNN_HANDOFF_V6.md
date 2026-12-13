# Hall thruster CNN handoff

## Development release 0.6

12 December 2026. Conventional annular xenon thruster; native full-angle cylindrical coordinates; Mac M1 first, larger GPUs later.

**The CNN is implemented, trained, connected to the actual Hall-current solver, and available as an optional mode in the coupled device driver. Its first trained model does not improve the held-out solves. The physical correction and rejection checks work, and the direct solver remains the default.** This release supplies the source, saved weights, complete training data and split IDs, numerical results, tests, reproduction commands, and the next development assignment.

This is the active handoff. Version 0.5 and earlier documents remain in the archive as historical evidence. The underlying thruster remains a research framework with unresolved current-grid sensitivity and uncalibrated hardware/material inputs. Adding a learned starting guess does not establish physical operating accuracy.

## 1. What the project does

Xenon enters a ring-shaped channel. Some atoms become positively charged ions, which the electric field accelerates toward the exit. The magnetic field changes electron transport and therefore changes current, heating, and ionization. The moving plasma contributes current to the magnetic calculation. Particle impacts transfer heat and momentum to ceramic surfaces, and the surface model estimates sputtering and recession. Feed, supply, cathode, coil, core, and wall states interact with these plasma calculations.

The active spatial coordinates are radius, angle, and axial distance. The full circumference is present. Particle positions, native vector components, potential, current, density, and temperature can vary around the channel. The CNN also retains all three spatial directions. An axisymmetric winding does not impose an axisymmetric plasma solution. Physical rotating spokes are not established merely by allowing angular variation; their mechanism, spatial scales, and time evolution still need adequate resolution and electron physics.

The practical device model is hybrid. Weighted computational particles represent neutral Xe and Xe+ ions. Electrons are a quasineutral, inertialess fluid with a temperature and a transport closure. The code therefore does not follow an individual electron population in the device branch. It solves total current continuity to obtain potential, advances electron energy, moves heavy particles, handles reactions and boundaries, and updates slower hardware/material states.

Magnetic field strength is calculated from coil current, plasma current, current-return geometry, and magnetic materials. The winding supply has finite voltage/current/power limits, resistance and temperature. Plasma currents feed a closed current graph, so their later magnetic contribution reflects moving-charge feedback. The nonlinear core calculation is part of the magnetostatic update. The device still omits induction and reciprocal plasma/core back-EMF; a separate compatible full-Maxwell particle/circuit reference exercises those mechanisms in a simpler closed problem.

The new CNN helps only with the starting potential for the electron-current solve. It receives the current physical state and suggests a correction. The numerical solver decides whether the proposal is useful and computes the accepted physical solution. Its present role does not alter particle trajectories, magnetic fields, collisions, thermal properties or anomalous transport laws directly.

## 2. Physics retained from the multiphysics framework

| Area | Active behavior and principal approximation |
|---|---|
| Heavy particles | Native 3D Xe/Xe+ motion, weighted particles, open axial and absorbing radial surfaces; NGP moments and field gathering in the device |
| Electrons | Quasineutral inertialess Maxwellian current/energy fields; full Hall electrical conductivity and prescribed anomalous collision rate |
| Xenon reactions | Electron-impact ionization, effective excitation loss, elastic momentum collision rate, resonant charge exchange; no Xe2+ or evolved metastables |
| Electric boundaries | Electrode potentials, classical floating radial sheath, constant secondary-emission yield; fixed 2 eV axial electron-energy boundaries |
| Current feedback | Conserved face currents drive a closed plasma/collector/return path graph; illustrative lead geometry and finite source regularization |
| Magnetic materials | Finite 200-turn coil fixture, nonlinear reversible core law and exterior magnetic domain; generic uncalibrated material, no hysteresis or eddy-current evolution |
| Heat | Spatial ceramic-wall conduction, radiation/contact loss, particle/sheath heat, coil resistive heating; limited temperature feedback in default surface laws |
| Hardware | Gas inventory and valve response; discharge capacitance and supply limits; cathode heater/keeper, emission capacity and cooling |
| Wear | Impact energy/angle, fluence, sputtering and recession maps; fixed main-run geometry and a separate uniform-annulus conservative restart |

The package retains the complete source and evidence for all nine areas. Existing component tests do not imply equal physical completeness or experimental validation. In particular, all absorbed xenon is removed at the material surface; neutral recycling and desorption are absent. Cathode demand above capacity stops the run rather than producing a resolved capacity-limited attachment. Electron-heavy thermal equilibration, general off-diagonal electron heat transport, and a kinetic electron distribution remain absent.

Runtime xenon data and their upstream license/provenance are included. Electron rates are evaluated within the documented 0–100 eV Maxwellian-temperature range. The charge-exchange fit uses a documented endpoint-extension policy outside its nominal 1–300 eV laboratory-energy interval, with counted uses. These are explicit approximations, not learned corrections. Preserve their counters and range checks.

## 3. What was implemented for the CNN

### A trainable cylindrical network

`src/hallcyl/cnn.py` contains the actual trainable JAX network. It has 22 input channels, a 16-channel embedding, four residual blocks, and one scalar output. Each block applies a 1×3×3 angular/axial convolution followed by a 3×1×1 radial convolution. This factorization couples all three spatial directions while keeping the first model small. The final 1×1×1 head predicts a potential correction in volts. There are 12,801 trainable parameters.

Angular padding is circular. Radial and axial latent features use zero padding. That padding is a neural convention, not a physical zero-potential or insulating boundary condition. The real operator supplies electrode/wall conditions and the feature set includes boundary masks. All strides are one, with no pooling. A zero-initialized output head begins with an ordinary zero correction; training then updates the embedding, convolution filters and head.

The implementation uses [JAX convolution primitives](https://docs.jax.dev/en/latest/_autosummary/jax.lax.conv_general_dilated.html), automatic differentiation, JIT compilation and an explicit Adam optimizer. It has no mandatory Flax or Optax dependency. JAX loads lazily. The original NumPy/SciPy physical simulation can run without JAX; model inference and training require the optional dependency.

The physical size of an angular cell changes with radius. Radius, radial/axial cell widths, angular arc width and boundary position are therefore input channels, and the training loss uses cylindrical cell volumes. These choices help the model represent the domain; they do not prove mesh independence or make a convolution a conservative differential operator. The shipped model rejects a different grid or geometry. Tests establish discrete angular-shift behavior when all physical input fields rotate together, not arbitrary continuous rotational or vector-transport invariance.

### Inputs and target

The 22 dimensionless channels represent electron density, temperature, collision frequency, three native magnetic components, three native ion-current components, baseline potential relative to the cathode, a local residual-based voltage estimate, radial/axial channel fractions, radius, three cell widths, four boundary masks, and discharge voltage. Fixed declared physical scales precede learned normalization. There is no absolute-angle feature and no current-step reference solution in the inputs.

The residual channel is computed from the actual matrix as `(b - A*phi_base)/diag(A)`. It is a cheap local estimate available before solving, not a reference answer. Training-only volume-weighted means and standard deviations are saved and held fixed for validation, test and deployment.

The supervised label is `delta_phi = phi_reference - phi_base`, in volts. The first state of a prescribed sequence uses an axial-linear baseline; later states use the previous accepted physical reference. The network internally scales the target by 100 V and restores volts on output. Its first objective is volume-weighted potential mean-squared error. This objective does not enforce small current error or low solver iteration count, which the experiment exposes directly.

### The actual Hall-current equation

`src/hallcyl/open_transport.py` now exposes `ElectronCurrentSystem` and `HybridElectronCurrent.assemble`. They provide the unchanged physical matrix, right-hand side, conductivity tensors, electrode/wall terms and face-current recovery. The conserved equation is divergence of total ion-plus-electron current equal to zero, with cylindrical metric factors. It is the device's current-continuity equation; Debye-scale space charge is still unresolved.

The Hall matrix is generally nonsymmetric. The iterative option therefore uses GMRES. The [SciPy GMRES interface](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.gmres.html) distinguishes its monitored preconditioned residual from convergence of the original equation. This implementation independently checks the original residual and face-current continuity after iteration. The direct default reproduces the archived v0.5 potential and all face currents bitwise in the retained parity test.

The acceptance requirements are `norm(A*phi - b) <= max(atol, rtol*norm(b))` and the original relative face-current continuity threshold of 1e-8. The experiment uses rtol 1e-12 and atol 1e-14 A. The same potential recovers electric fields, constitutive face currents, terminal current and work. No reference terminal current is supplied to repair the prediction.

## 4. How a CNN proposal enters a device calculation

1. Assemble the ordinary physical current problem from particles, temperature, magnetic field and electrode potentials.
2. Choose the ordinary baseline: previous accepted closure-call potential, axial-linear potential or zero. Inner supply iterations count as closure calls; this cache is not necessarily the previous physical timestep.
3. If the baseline already meets both physical acceptance criteria, retain it and skip inference.
4. Check the saved model's feature names/units, exact mesh/geometry and numerical-source hashes. Check the physical summary against the envelope derived from training cases only.
5. For an allowed state, build features and evaluate the CNN. Reject a missing model, incompatible dependency/context, malformed shape, nonfinite output or inference exception, with a recorded reason.
6. Compare the candidate's true initial equation residual with the ordinary baseline. Use the candidate only when it is no worse, or satisfies a configured stricter ratio. A lower initial residual is not a guarantee of fewer GMRES steps.
7. Solve and recover the physical result at the unchanged tolerance. If GMRES fails or its result fails either physical gate, use the checked direct fallback. If the physical fallback fails, propagate the failure.

Only an accepted physical result becomes the next baseline. No neural output can bypass the current equation, energy recovery or boundary closure. Every closure call records its baseline, domain reasons, proposal size/residual, selection, timings and physical solver diagnostics in `current_solver_trace.json`. Aggregate counts and model fingerprints appear in `metadata.json`.

The domain check is a training-only scalar range box with declared 10% range padding. It detects schema and simple operating-range mismatches. Passing it does not establish familiar spatial patterns, calibrated uncertainty or physical accuracy. The source/geometry binding intentionally rejects silent transfer to a modified operator or different channel. Do not widen its ranges to force the model into a new regime.

## 5. Training and held-out evaluation

The first experiment uses 200 prescribed-state snapshots in 40 independent sequence groups on a 4×12×8 annular mesh. Each group contains five related states. Twenty-four groups supply 120 training states, eight groups supply 40 validation states, and eight groups supply 40 final test states. The statistically independent test unit is a sequence group, not each cell or each adjacent snapshot.

Density, temperature, collision frequency, voltage, ion flow, magnetic magnitude/tilt, angular mode, phase and gradual parameter changes vary across sequences. The synthetic magnetic family has Br proportional to 1/r, Btheta proportional to 1/r, and constant Bz in each state. It is a prescribed divergence-free field family, not a dataset generated by the complete coil/core/particle trajectory. The synthetic states do not evolve particles, wall heat, hardware or erosion.

The split, architecture, epoch budget, optimizer and comparison strategies were fixed before fitting. Only training samples determine normalization and the operating envelope. Validation chooses the best epoch; the final test is not used for training or selection. Independent audits recomputed normalization, verified disjoint groups and exact baseline/label identities, checked dataset hashes and reloaded the saved model.

Training ran for 59 epochs and 885 optimizer updates before early stopping. The restored weights are from epoch 19. Normalized validation MSE, with potential error divided by 100 V before squaring, fell from 0.0015100 to 0.0009516; the recorded fit took 15.91 seconds including its stated compilation costs on Linux CPU. This establishes working training, not useful held-out acceleration.

### Raw proposals are insufficient

| Metric over all 40 test states | Previous/axial baseline | Raw CNN proposal |
|---|---:|---:|
| Median potential relative volume-weighted L2 error | 1.954% | 4.211% |
| Worst potential relative error | 39.30% | 37.68% |
| Median face-current relative L2 error | 27.40% | 432.36% |
| Worst face-current relative error | 1495.7% | 1380.0% |

Potential error is weighted by physical cell volume. Current error is the algebraic L2 error of oriented face currents in amperes; it is not a volume-weighted current-density norm. These are raw starting guesses, not accepted simulation outputs. Differentiation and strongly anisotropic transport can turn a modest potential error into a large current error.

Fifteen of 40 test states pass the scalar domain envelope. Zero of 40 CNN candidates improve the original initial equation residual, even before that domain check. Consequently zero proposals are selected by the combined deployment gates. This failure is not explained solely by an overly narrow domain box. The model's potential-only training objective is poorly aligned with useful current-solver assistance in this experiment.

### Equal-tolerance solver comparison

| Strategy | Total GMRES iterations | Total time with assembly | Time after assembly |
|---|---:|---:|---:|
| Zero start | 291 | 0.2714 s | 0.1819 s |
| Axial-linear start | 286 | 0.2693 s | 0.1798 s |
| Previous/axial start | 270 | 0.2672 s | 0.1777 s |
| Extrapolated history | 246 | 0.2649 s | 0.1754 s |
| Unconditional CNN plus correction | 284 | 0.3796 s | 0.2901 s |
| Checked CNN mode | 270 | 0.3118 s | 0.2223 s |
| Direct solve | 0 | 0.2419 s | 0.1524 s |

Times are sums of per-case median costs from three randomized strategy-order repetitions over the 40 states. They include feature construction/inference where attempted, checks, preconditioner setup, solve and recovery; the first time column also includes the same measured physical assembly for every strategy. Cold single-state CNN compilation/execution is separately recorded at 1.0886 seconds. Training and data generation are separate offline costs. These small Linux CPU timings do not establish full-device or M1/GPU speed.

The unconditional CNN uses 5.19% more iterations and 42.1% more measured time including assembly than the previous/axial baseline. The checked CNN mode rejects all proposals, reproduces the ordinary iteration count and adds screening cost. Direct solving is the fastest measured choice for this small problem. No acceleration is claimed.

All corrected strategies pass the original physical acceptance criteria. For unconditional CNN correction, the maximum potential error against the direct reference is 6.301e-13, the maximum face-current relative error is 3.709e-12, and the maximum true relative equation residual is 4.476e-13. These errors measure agreement with the same discrete operator, not the continuum thruster or experiment.

Every strategy receives the same previously accepted direct history in this controlled experiment. This isolates the current-solve question; it is not an autonomous particle trajectory forecast. The first benchmark timing evaluated the CNN before rejecting an out-of-domain input. That ordering was corrected to match deployment, and the benchmark alone was repeated with identical weights, data, splits and physical tolerances. The original report, predictions and explicit timing-revision record are retained. No model was retrained after exposing the final test.

Staged dataset/checkpoint hash guards were added after the final timing run. The exact measured-source snapshot and a provenance-update record are retained; this later integrity check does not change the model or recorded numerical results.

The first test set is now public development evidence. Any changed architecture, loss or state family must receive a new untouched final holdout. Repeatedly choosing changes that improve this released test set would turn it into training information.

## 6. Coupled-device integration result

The actual coil/core/particle/thermal/supply driver was run with direct, ordinary GMRES and checked CNN modes using the same seed and physical inputs. Each run uses a 4×12×8 grid, 8 steps of 1.0e-09 s, and a total duration of 8.0e-09 s. These are short startup integration checks.

The CNN-mode run completes 17 accepted current-closure calls. Its status counts are: 17 outside_training_domain. It selects 0 learned proposals. The envelope remains unchanged from training; it is allowed to reject this different source family instead of silently extrapolating into the real coil/core/particle state.

All 17 domain checks result in rejection before neural-network inference. This driver test exercises model loading, rejection and ordinary physical continuation. It does not demonstrate successful learned proposals during coupled operation. The separate held-out current-matrix study executes inference and physical correction on all 40 states for diagnostics.

The final CNN-mode potential differs from the direct run by 1.150e-13 in relative volume-weighted L2, and electron temperature by 1.384e-13. The largest current-history difference is 9.980e-11 A. Maximum true relative equation residual is 3.393e-13; maximum relative face-current residual is 3.791e-11. There are 0 direct fallback calls in the CNN mode. Domain rejection selects the ordinary iterative guess; it is distinct from a failed iterative solve requiring direct fallback.

Atom-balance residual is 2.068e-16 relative. The particle/face ion-work mismatch is -9.201e-09 J and remains explicitly reported; the energy audit does not erase it. Unexplained material/plasma residual after accounting for that mismatch is -3.025e-17 J. Supply partition mismatch is 2.249e-19 J.

One cold full execution per mode was recorded. Its timing includes large shared particle and magnetic work and is not a statistically useful speed comparison. Raw fields, particle arrays, histories, configs and every solver decision are in `sample_results/v6_device_comparison`. These executions establish integrated behavior and fallback visibility. They do not establish steady discharge, thrust accuracy, wall thermal equilibrium, erosion lifetime or a useful CNN acceleration.

## 7. Verification and remaining accuracy limits

The final release verification records **225 passing tests and 0 skips** with optional JAX CPU tests enabled. The checks cover physical identities, existing reference branches, real current-operator parity, GMRES preconditioners and false-success rejection, learned training, angular seams, model serialization/corruption, geometry/operator/unit binding, domain and inference failures, proposal overflow, physical failure propagation, and a short coupled-mode comparison.

Independent audits checked leakage, normalization, target/baseline consistency, exact reference/feature reconstruction and model replay. The final source and archived runtime installation are verified separately. Passing tests demonstrates the tested contracts and numerical identities; it is not a physical calibration.

The strongest unresolved numerical issue remains the v0.5 fixed-state current refinement. With density, temperature, geometry and external field fixed, currents on meshes 3×8×8, 6×16×16, 9×24×24 and 12×32×32 are approximately 5.029792, 2.551577, 2.040448 and 1.849106 A. The last two differ by 10.35% relative to the finer result. This study contains no stochastic particles, evolving state or CNN, so those mechanisms cannot explain the difference.

The current discretization has not been changed in v0.6. Conductivity anisotropy and near-wall/terminal reconstruction require further work. The existing audit did not establish the previously suspected zero-radial-field bug. A correct next change should improve the boundary-constrained, full-Hall flux construction and show convergence on manufactured and fixed-state device tests. A smaller algebraic residual or a smooth learned potential cannot repair truncation error.

The CNN adds its own approximations: fixed small architecture, fixed mesh/geometry, prescribed synthetic state family, supervised potential-only loss, finite training coverage, float32 prediction, and an uncalibrated scalar range envelope. The float64 physical solve provides final numerical acceptance. There is no trained particle-flow predictor, denoiser, transport closure or uncertainty estimator in this release.

## 8. Run on an M1 first

Use a Python 3.12 environment and CPU execution for the initial numerical reference. The recorded runs used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and JAX 0.12.1 on Linux CPU. M1, Metal and discrete GPUs were not tested here. Package minimum versions declare supported API intent, not a tested compatibility matrix for every release.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cnn,plots]'
export JAX_PLATFORMS=cpu
python scripts/verify_release.py
python -m hallcyl device-run \
  --config configs_device/quick_device.json \
  --output outputs/quick --progress
```

The original physical baseline needs only NumPy/SciPy. Installing `.[cnn]` adds JAX. The saved model contains all inference weights and normalization; no training is required merely to load it. Run commands from the extracted project root so relative configuration/model paths resolve as shown.

```bash
python -m hallcyl device-run \
  --config configs_device/cnn_device_smoke.json \
  --current-solver cnn \
  --cnn-model sample_results/v6_cnn/model \
  --output outputs/cnn --progress
python scripts/study_cnn_assist.py --stage evaluate \
  --output sample_results/v6_cnn
python scripts/study_cnn_assist.py --output outputs/new_cnn_study
python scripts/study_cnn_device.py --output outputs/device_comparison
```

The evaluate command replays the saved model and updates its evaluation files; copy the supplied evidence directory before experimenting if the original timings must remain intact. A fresh output directory preserves the release evidence for an all-stage reproduction. Staged reloads verify dataset/model/operator provenance before reuse. Training uses a seed and saved configuration, but bitwise training reproduction across hardware/JAX versions is not promised.

The device defaults to `electron_solver="direct"`. CLI `--current-solver` selects direct, gmres or cnn; `--current-preconditioner` selects none, jacobi or ilu. `--cnn-model` only supplies a path; use the explicit cnn mode to activate it. Missing JAX/model files or a mismatched model are visible rejections, after which the physical baseline continues. A physical solver failure still raises.

The CNN itself uses float32, while the current solver uses float64. [Apple's JAX Metal documentation](https://developer.apple.com/metal/jax/) describes an experimental backend with dtype limitations, including unavailable float64 support. Do not promise whole-solver GPU acceleration from the CNN's use of JAX. Benchmark CPU first; then test the exact convolution operations on Metal and measure feature transfer, compilation, inference and physical correction together. Larger GPU experiments also need a verified plan for moving the sparse physical operator, particles and other bottlenecks.

## 9. Next development priorities

| Order | Work and acceptance evidence |
|---|---|
| 1 | Resolve physical current-grid sensitivity. Improve full-Hall boundary flux reconstruction; repeat manufactured, anisotropic and fixed-state device refinements with declared error norms. Keep this ahead of physical flow-surrogate claims. |
| 2 | Replace potential-only training with an operator-aware objective. Combine supervised potential error with normalized true residual and face-current/terminal-work measures. Verify gradients and zero-correction behavior. Use fresh held-out groups. |
| 3 | Target errors ordinary solvers leave expensive. Compare a learned coarse correction or a CNN proposal after inexpensive conventional smoothing. Keep ILU, extrapolation and direct baselines; measure equal-tolerance total cost. |
| 4 | Acquire representative coupled snapshots. Save complete accepted closure states, including exact ion face currents, real coil/core field, boundary terms and known history. Split by full operating run, seed and geometry. Label numerical resolution quality explicitly. |
| 5 | Validate deployment coverage and long rollouts. Preserve raw proposals, gates and fallback costs; test source reversals, feed changes, cathode limits, thermal drift and changing field profiles without widening the training envelope after inspecting failures. |
| 6 | Measure M1 and larger-GPU cost. Separate compilation, transfers, setup, correction and full-device work. Require a practically useful net benefit without loosening acceptance or altering physical observables. |
| 7 | Develop a conservative flow-moment predictor. Predict densities, momentum/energy moments and face fluxes with the native geometry; enforce inventory and power ledgers and evaluate multi-step stability on resolved reference data. |
| 8 | Investigate learned electron transport. Constrain nonnegative dissipation and distinguish the Hall part; train with kinetic subproblems and measurements, then validate complete coupled operation. |
| 9 | Investigate noise estimation and adaptive effort. Use aligned frozen-state resampling or controlled ensembles; preserve real azimuthal spectra/phase and compare classical estimators. Prefer targeted particles/refinement where uncertainty demands it. |

For priority 2, an initial proposal is a weighted sum of cylindrical-volume potential error, normalized `A*phi - b`, and face-current error. Weights and normalization must be selected on training/validation only. A discrete residual objective can still be a poor proxy for expensive error components or iteration count; priority 3 tests that distinction. An alternative is a bounded learned step with a physical residual-minimizing line search. Any step coefficient and the cost of evaluating it must be reported, and a zero step must remain a valid rejection.

The finite network's receptive field is local, while the potential problem is globally coupled. Adding more channels alone may not address that mismatch. A coarse-grid branch, multiscale CNN or learned coarse space is a testable next architecture after the objective and conventional baselines are sound. Each grid/source-family transfer needs evidence; geometric input channels do not supply that evidence automatically.

For later flow prediction, begin with useful distributions and moments rather than exact long-time macroparticle paths. Particle birth, loss, splitting, collision randomness and instability phase make individual trajectories fragile labels. Suitable observables include exit ion energy/angle distributions, ionization location, current spectra, wall heat/impact distributions and momentum flux. Do not advertise thrust or efficiency accuracy without defining all mass, pressure, momentum and power terms and validating them.

A learned denoiser must retain raw moments and corrections. Check particle inventory, charge continuity, current, heat, and angle/time mode spectra. Two independently evolved turbulent trajectories need not be phase-aligned, so one is not automatically a pointwise ground truth for the other. Numerical truncation error, physical discrepancy, particle sampling noise and real plasma fluctuations require separate evidence.

[Marks and Jorns' Hall transport study](https://thomasmarks.space/files/marks_jorns_2023_psst_challenges.pdf) illustrates why matching an inferred transport profile alone can fail once the closure is coupled back into a Hall simulation. For learned physical closures, evaluate current, ion acceleration, temperature, ionization, spectra, power and wall loads together. Solver-assistance acceptance is a narrower numerical claim.

## 10. Source map and release contents

| Path | Responsibility |
|---|---|
| `src/hallcyl/cnn.py` | Network, optimizer and saved-model format |
| `src/hallcyl/cnn_features.py` | Features, source/geometry identity, range gate |
| `src/hallcyl/cnn_solver.py` | Proposal selection, correction and trace |
| `src/hallcyl/open_transport.py` | Physical matrix, currents, work and acceptance |
| `src/hallcyl/device.py` | Coupled plasma, hardware and material driver |
| `scripts/study_cnn_assist.py` | Data, training and held-out solve benchmark |
| `scripts/study_cnn_device.py` | Three-mode coupled startup comparison |
| `sample_results/v6_cnn` | Dataset, weights, predictions and provenance |
| `sample_results/v6_device_comparison` | Integration fields, particles, histories and traces |
| `tests_device/test_cnn*.py` | Network, feature and deployment tests |
| `sample_results/verification` | Test/source logs and archived runtime checks |
| `docs/CNN_*_V6.md` | Architecture, experiment, integration and audit |

The source archive contains all runtime modules, drivers, configuration, xenon data, license/provenance notices, CNN files and reproduction scripts. Dependencies are installed separately. The manifest lists every included file and hash. JSON/NPZ model loading uses no pickle and checks weight identity, shape, dtype and finite values.

The saved model supports inference. Adam moments are not saved for exact optimizer continuation; configuration, seeds, history and data identity support a new fit. The accompanying developer assignment gives the next implementation sequence and acceptance gates. Preserve original experiments and identify subsequent changes explicitly.
