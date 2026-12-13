# CNN deployment in the coupled driver

Version 0.6 adds optional current-solver assistance to the native cylindrical xenon driver. The default remains the original direct solve. No trained output is directly accepted as a potential, current, heat source or particle force.

## Call sequence

The physical closure assembles its ordinary full-Hall current matrix and electrode/wall terms. `CurrentSolveController` chooses zero, an axial-linear potential, or the previous accepted closure-call potential as its ordinary starting guess. A previous closure call can be an inner discharge-supply iteration within the same timestep; it does not necessarily mean a previous physical timestep.

In CNN mode the controller first checks whether the ordinary guess already satisfies both the original linear residual and physical face-current continuity criteria. Otherwise it loads the optional model and checks its feature names, dimensionless units, exact geometry and numerical source identity. The training-only scalar envelope must accept the current physical state. A rejected state never triggers inference.

For an allowed state, the feature builder uses the physical state, geometry, electrode values, supplied baseline and actual equation residual. The model returns a potential correction in volts. The controller selects it only if the true unpreconditioned equation residual is no greater than the baseline residual (or the stricter configured ratio). This gate is a quality screen, not proof that GMRES will take fewer steps.

The selected guess goes through GMRES with the ordinary preconditioner, original float64 physical residual/continuity checks and field/current/work recovery. Invalid proposals, missing optional dependencies or incompatible models revert to the ordinary guess. Iterative failures use the checked direct fallback. If the physical direct solve fails, its exception propagates. A failed solve cannot become a learned accepted field or the next cached baseline.

## Run commands

Run from the extracted project root. Install the optional JAX extra only when using or training the model:

```bash
python -m pip install -e '.[cnn,plots]'
python -m hallcyl device-run --config configs_device/cnn_device_smoke.json --output outputs/direct
python -m hallcyl device-run --config configs_device/cnn_device_smoke.json --current-solver gmres --output outputs/gmres
python -m hallcyl device-run --config configs_device/cnn_device_smoke.json --current-solver cnn --cnn-model sample_results/v6_cnn/model --output outputs/cnn
python scripts/study_cnn_device.py --output outputs/cnn_device_comparison
```

The shipped model is bound to a 4×12×8 mesh with inner/outer radii 0.03/0.05 m and length 0.03 m. Selecting another mesh intentionally rejects this model. The synthetic training family may also reject states produced by the actual coil/material/particle model even on the matching mesh. Do not broaden the stored envelope to manufacture a deployment success. Use a new, independently evaluated training set for a new regime.

`--cnn-model` supplies a model directory; use `--current-solver cnn` to activate the optional mode. Providing a model path alone does not change the direct default. A missing model in an explicitly selected CNN mode is reported as unavailable and the physical baseline still runs.

## Configuration

| Device field | Default and meaning |
|---|---|
| `electron_solver` | `direct`; alternatives `gmres` and `cnn` |
| `electron_initial_guess` | `previous`; alternatives `axial` and `zero` |
| `electron_solver_rtol` | `1e-10`, original unpreconditioned residual tolerance |
| `electron_solver_atol` | `1e-14` A |
| `electron_solver_maxiter` | 50 GMRES restart cycles, not 50 inner iterations |
| `electron_solver_restart` | 40 inner iterations per restart |
| `electron_preconditioner` | `jacobi`; alternatives `none` and `ilu` |
| `cnn_model_directory` | Optional directory containing both saved model files |
| `cnn_maximum_proposal_residual_ratio` | 1.0; accepts only a ratio in (0,1] |

The reference CNN study and short comparison configuration use the stricter `rtol=1e-12`, `atol=1e-14`, ILU and 100 restart cycles. Solver comparisons must retain identical settings. Changing the tolerance is not a learned speedup.

## Outputs and timing

`metadata.json` contains aggregate solver counts, model fingerprints, errors, status counts, feature/inference time and total controller time. `current_solver_trace.json` contains one record per closure call: baseline identity, range reasons, raw proposal residual and size, acceptance decision, individual timings, physical current residual and the full linear-solver diagnostic record. Histories and result arrays retain the physical driver output.

The controller timer includes model loading on its first call, metadata checks, proposals, correction and recovery. `model_load_seconds` is a component of that first total and must not be added twice. Matrix assembly occurs before the controller and is separately recorded by `ElectronCurrentSystem` and the linear-solver metadata. Failed feature/inference phases retain their elapsed time; nonfinite diagnostics are represented as null with a rejection reason so a safe fallback remains serializable. The physical fallback's cost remains included.

The full-device comparison records one cold execution of each mode with identical seeds and physical inputs. Its timing is an integration observation, not a reliable speed comparison. The controlled current-matrix study instead randomizes strategy order for three repetitions and reports sums of per-case median costs. All training, JIT compilation, transfer and physical preparation costs have their stated scopes; no whole-simulation acceleration claim follows from a solver-only timing.

## Limits that remain active

The model is an ordinary trained scalar-field proposal on a fixed cylindrical grid. It does not learn kinetic particle flow, anomalous mobility, a collision operator, magnetic material response or thermal transport. It does not remove PIC noise, enforce Maxwell's equations internally or repair the unresolved spatial accuracy of the existing current discretization. A scalar range envelope is not calibrated uncertainty and cannot recognize every new spatial pattern.

The direct physical closure remains the reference until a future model demonstrates useful improvement on fresh held-out states, actual coupled runs and the target hardware at equal physical accuracy. Preserve the negative first CNN experiment, its trained weights and raw errors as part of that evidence.
