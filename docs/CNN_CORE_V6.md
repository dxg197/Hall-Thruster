# Cylindrical residual CNN: implemented core, version 0.6

## Purpose and scope

`src/hallcyl/cnn.py` implements a real trainable convolutional neural network in JAX. The network operates on arrays whose spatial axes are **radius, angle, and axial position**. It returns a scalar correction on that same cylindrical mesh. The current integration uses that correction to propose a starting potential for the actual electron-current solver.

The CNN is optional. Importing `hallcyl.cnn` does not import JAX; JAX is required when training or executing the network. The baseline physical simulation still uses NumPy/SciPy. This core has no Flax, Optax, pretrained remote weight, or pickle dependency. Its training uses JAX convolution, automatic differentiation, and a small explicit Adam implementation.

The learned output is a proposal. The CNN does not itself enforce the constitutive current law, continuity, boundary currents, energy balance, or physical accuracy. Those responsibilities remain with the checked numerical solver. Likewise, reducing the algebraic residual of a coarse discretization does not establish its spatial convergence. The v0.5 current-grid limitation is not removed by adding this model.

## Architecture

Inputs have shape `[batch, nr, ntheta, nz, features]`. Output corrections have shape `[batch, nr, ntheta, nz]`.

The initial configuration uses 16 internal channels and four residual blocks. A learned 1×1×1 embedding maps the physical feature channels to the internal channels. Each block applies a 1×3×3 angular/axial convolution and then a 3×1×1 radial convolution, with SiLU nonlinearities and a residual connection scaled by 0.25. The final learned 1×1×1 head returns a scalar field. All spatial strides are one; no pooling or downsampling is used.

These factorized operations couple all three spatial dimensions. Radial slices are not independent images. For C input channels, width W and B blocks, the parameter count is:

`C*W + W + B*(12*W*W + 2*W) + W + 1`.

The scalar output head starts at zero. An untrained initialized model therefore proposes zero correction, while gradients through the head are nonzero. Subsequent optimizer updates train the embedding and convolution kernels as well as the output head. `model.parameter_count` reports the exact instantiated count.

All model parameters and operations use float32 explicitly, including when another part of an application enables JAX float64 globally. The physical correction and its independent residual checks should retain the physical solver's float64 reference. The implemented tests and reported executions use Linux CPU; no M1/Metal/GPU timing or compatibility result is implied.

## Cylindrical boundaries and symmetries

Only the angular direction receives circular padding. An angular neighborhood crossing the last/first array index is continuous. The radial and axial latent arrays receive zero padding. This is a neural-network padding convention, **not** a zero-field or zero-normal-derivative physical boundary condition. The feature builder provides physical boundary information and masks, and the numerical current solver enforces the actual electrode/wall conditions.

The physical distance between angular samples is `r*dtheta`, so shared array-index kernels do not by themselves define a metric-correct cylindrical differential operator. Radius, cell widths, wall distances, and relevant metrics belong in the feature schema. Volume-weighted training accounts for cylindrical cell volume. Neither measure proves transfer to another mesh or geometry; the saved model rejects an incompatible spatial shape, and the application must validate any intended transfer separately.

Circular stride-one operations and position-independent feature normalization preserve the tested discrete angular-shift relation when all input fields shift together. This is not a guarantee of arbitrary continuous rotational symmetry, Cartesian vector covariance, or a physical vector average. Native cylindrical vector components may be input channels. If a later layer explicitly implements physical vector averaging or differentiation, it must handle the basis change consistently. Do not rotate plasma inputs alone while leaving asymmetric hardware masks or source fields unchanged.

## Training interface

```python
from hallcyl.cnn import CNNConfig, CylindricalResidualCNN

model = CylindricalResidualCNN(
    CNNConfig(width=16, blocks=4, seed=197, residual_scale=0.25),
    feature_names=feature_names,
    feature_units=feature_units,
    geometry_contract=geometry_contract,
    operator_contract=operator_contract,
    metadata={"data_provenance": "declared synthetic state family"},
)

report = model.fit(
    train_X, train_delta_phi_V,
    validation_X, validation_delta_phi_V,
    cell_volumes_m3,
    epochs=120,
    batch_size=8,
    learning_rate=1e-3,
    seed=197,
    patience=40,
    normalize_features=True,
    target_scale=100.0,
    training_groups=train_group_ids,
    validation_groups=validation_group_ids,
    progress=lambda row: print(row),
    log_every=10,
)
```

The target in this example is in volts. The scale of 100 V is used internally to condition the learning problem; `predict` returns volts. Fixed physical scaling of input channels belongs in the feature builder. If `normalize_features=True`, the network additionally computes one mean and standard deviation per channel using **training samples only**, weighted by the actual cell volumes. Those statistics are fixed for validation, test, and inference. It does not independently rescale each frame, which could erase important absolute operating information. Channels with standard deviation below 1e-6 use scale one to avoid amplifying roundoff.

The objective is the sample-average, volume-weighted squared correction error divided by `target_scale**2`. This is a supervised regression objective, not a conservation law. The physical correction solver supplies the acceptance gate afterward.

Adam uses beta1=0.9, beta2=0.999 and epsilon=1e-8. The default gradient norm limit is five; unclipped gradient norms are recorded. A fixed random seed determines minibatch order. Incomplete minibatches are padded to the chosen shape and the added examples receive zero loss weight, so padding does not change their statistical contribution.

Validation selects the best epoch, including the initial zero-output model if training does not improve validation. The best weights are restored before returning. Early stopping uses the number of epochs since the best validation loss. Final-test data are not accepted by `fit`; group IDs are checked for overlap when supplied. The caller remains responsible for meaningful groups and for keeping its test cases untouched during architecture selection.

`model.training_report` records the configuration, parameter count, group counts, initial and restored losses, complete epoch history, seeds, optimizer settings, maximum gradient norm, source hash, JAX version/backend/devices, and elapsed times. Timing separates normalization, initial evaluation compilation/execution, and the first optimizer update's compilation/execution; total fitting time includes all of them. The report does not claim model acceleration from a reduced loss.

## Inference, contracts, and saved models

```python
delta_phi_V = model.predict(
    case_features,
    feature_names=feature_names,
    feature_units=feature_units,
    geometry_contract=geometry_contract,
    operator_contract=operator_contract,
)

model.save("outputs/cnn_model", metadata={"case_data_hash": data_hash})

loaded = CylindricalResidualCNN.load(
    "outputs/cnn_model",
    expected_feature_names=feature_names,
    expected_feature_units=feature_units,
    expected_geometry_contract=geometry_contract,
    expected_operator_contract=operator_contract,
)
```

The directory contains `model.json` and `weights.npz`. Together they preserve all inference weights, feature normalization, output scale, architecture, feature names and units, spatial shape, geometry/operator contracts, training report, and caller metadata. The weights have a recorded SHA-256 hash. Loading uses `allow_pickle=False` and checks format, filenames, hash, array inventory, parameter shapes, float32 dtype, finite values, positive normalization scales, and parameter count. Supplied expected contracts must match exactly.

Bare arrays cannot carry proof of their physical units or column meaning. The low-level `predict(X)` convenience form checks array shape, finiteness, and model state, but does not infer the caller's physical schema. **Deployment must pass the explicit feature/unit/geometry/operator context**, or validate it at a surrounding application boundary. Operating-state-family and input-envelope checks belong to that application. A feature range check is not an uncertainty certificate or a guarantee of accuracy within the range.

Inference is deterministic: there is no dropout or random sampling. It JIT-compiles a pure forward function, blocks until the result is ready, copies the scalar field to NumPy, restores the target units, and checks finite output. A benchmark must include feature preparation, contract/array checks, device transfer, inference, correction solve, and fallback cost as appropriate. Initial JIT compilation must either be included or reported separately with an explicit warm-run measurement.

The saved inference model does not contain Adam moment state, so it is not an exact optimizer-continuation checkpoint. Seeds, configuration, source/data provenance, and training history support reproducibility, but bitwise reproduction across JAX versions or different hardware is not promised. The portable weights are sufficient for checked inference.

## Focused verification

`tests_device/test_cnn.py` includes eight focused tests. The executed CPU suite passed in approximately 3.3 seconds, including a 100-epoch small manufactured training task. Tests cover:

- Rejection of invalid architecture, names, and units without importing JAX.
- Explicit feature, unit, geometry, operator, spatial-shape, and finite-input checks.
- Weight-hash corruption and nonfinite parameter rejection.
- An impulse crossing the angular seam, with no radial or axial wraparound.
- The zero initial correction and finite, nonzero output-head gradients.
- Discrete angular-shift equivariance and exact saved-model prediction roundtrip.
- Actual training improvement on an untouched manufactured test subset, with independently checked training-only normalization.
- Rejection of overlapping training and validation groups.

The manufactured learning task tests whether gradients and training work; it is not Hall-thruster validation. The separate executed current-operator study must establish the model's errors, physical correction requirements, actual timing, fallback behavior, and remaining limitations.

```bash
python -m unittest discover -s tests_device -p test_cnn.py -v
```

Without JAX installed, the five numerical/training tests are explicitly skipped and the three pure model-contract tests still run. Install the project's optional JAX extra to execute the full suite.
