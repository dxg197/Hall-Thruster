# Public Hall-current operator and checked iterative solve

## Purpose and scope

Version 0.6 exposes the **actual assembled electron-current equation** for numerical and CNN starting-guess experiments. The prior ML experiment corrected a manufactured Poisson system; the new interface permits experiments on the non-symmetric magnetized Hall-current matrix used by the hybrid device.

The physical discretization is unchanged. The operator identifier is `cylindrical_hall_current_v5_discretization_v1`. Potential and every oriented face-current value reproduce the saved v0.5 `3×8×8` fixed-state case bitwise in the recorded regression test. That preserves prior numerical evidence, including its unresolved spatial accuracy. This refactor does not correct that discretization error, resolve electron space charge, add induction, or validate a hardware operating point.

## API

```python
from hallcyl.open_transport import HybridElectronCurrent

solver = HybridElectronCurrent(mesh)
system = solver.assemble(
    ne_m3, temperature_eV, collision_frequency_s_1,
    B_rtheta_z_T, ion_current_rtheta_z_A_m2,
    anode_V, cathode_V=0.0,
    ion_face_current_A=trajectory_face_currents,
)

result = solver.solve_assembled(
    system,
    initial_guess=potential_proposal_V,
    linear_solver='gmres',
    rtol=1e-12,
    atol=1e-14,
    maxiter=200,
    restart=40,
    preconditioner='jacobi',
    fallback_direct=True,
)
```

`solver.solve(...)` retains the original physical arguments and a direct solve by default. It now accepts the same optional linear-solver controls and internally calls `assemble` and `solve_assembled`.

`ElectronCurrentSystem` stores the geometry, faces, sparse matrix, right-hand side, potential-to-face-current operator, boundary/source terms, conductivity, and copied physical-state arrays. Its primary fields are:

- `matrix`: the actual sparse CSC electrical operator.
- `rhs`: its one-dimensional right-hand side.
- `mesh`, `faces`: native cylindrical geometry and oriented face topology.
- `ne_m3`, `temperature_eV`, `collision_frequency_s_1`, `B_T`, and `ion_current_rtheta_z_A_m2`: copied input state.
- `anode_V`, `cathode_V`: supplied electrode potentials.
- `flux_operator`, `total_constant_A`: total current is `-flux_operator @ phi + total_constant_A`.
- `ion_face_current_A`, `radial_total_current_A`: the supplied physical current information.
- `conductivity_S_m`, `face_conductivity_S_m`: the unchanged constitutive tensors.
- `assembly_seconds`, `operator_version`: timing and discretization identity.

Cell potentials use C-order flattening of `(r, theta, z)`. Both the three-dimensional mesh shape and a flat cell vector are accepted for a potential proposal. Input arrays are copied at assembly, so subsequent changes to the caller's arrays do not alter the assembled state. The public system itself is mutable; do not mutate it during a solve or comparison.

## Diagnostic proposals versus accepted results

```python
unaccepted_face_currents = system.face_currents_from_potential(proposal)
unpreconditioned_residual = system.residual(proposal)
checks = solver.assess_candidate(system, proposal, rtol=1e-12, atol=1e-14)
```

The first two methods expose raw diagnostics. They do not turn a CNN proposal into an accepted physical state. No reference potential or reference boundary current is needed for them: face currents follow from the supplied physical equation and the proposed potential.

`recover_result(system, phi, linear_metadata=None, rtol=..., atol=...)` accepts a field only after both gates pass:

1. The true original linear residual satisfies `||A phi - b||₂ <= max(atol, rtol * ||b||₂)`.
2. The maximum absolute local face-current divergence, normalized by the maximum absolute face current, is at most `1e-8`, preserving the prior physical-current acceptance condition.

Both conditions are checked using unpreconditioned physical quantities. A GMRES success code or a small internal preconditioned residual alone is insufficient. Finite values and matching array shapes are required. A user requesting a loose linear tolerance does not loosen the separate current-continuity gate.

After acceptance, `recover_result` computes the same electric field, electron current, electron/ion face work, terminal power, and cell power distribution as the earlier direct implementation. All accepted currents and work come from the same physical face-current calculation. An unaccepted learned current is never used to supply terminal current or electrical work.

## Iterative solver and fallback

The Hall conductivity contributes a skew part, and the assembled matrix is generally non-symmetric. The iterative path therefore uses restarted **GMRES**, not conjugate gradient.

The supported preconditioners are:

- `none`: no preconditioner.
- `jacobi`: inverse matrix diagonal.
- `ilu`: SciPy incomplete LU, with configurable `ilu_drop_tol` and `ilu_fill_factor`.

Preconditioner construction is included in the recorded solver cost. A factorization is not silently reused after physical coefficients change. The current interface builds it for each `solve_assembled` invocation. Benchmarking a cached factorization requires an explicit, separately verified cache policy.

With `fallback_direct=True`, an invalid proposal, iterative-solver failure, preconditioner exception, or failed acceptance check triggers a direct solve of the same physical matrix. The reason is recorded. The fallback result must pass the same two gates. A failed direct solve raises; it cannot produce an accepted learned state. With fallback disabled, such failures propagate instead. Invalid solver settings or invalid physical inputs raise before attempting a fallback.

The default driver path remains direct unless the caller explicitly selects iteration. Supplying an initial guess to the direct path does not change its solution; that guess is not used.

## Diagnostics and timing

The returned `ElectronCurrentResult` has `metadata['linear_solver']` containing:

| Field | Meaning |
| --- | --- |
| `requested_solver`, `accepted_solver` | Requested method and the method that supplied the accepted result |
| `iterations` | Number of inner GMRES callbacks across all restart cycles |
| `matvec_count` | Instrumented GMRES matrix applications; excludes subsequent acceptance/recovery checks |
| `setup_seconds` | Preconditioner construction time, including a failed attempt |
| `solve_seconds` | Main direct solve or iterative attempt time |
| `fallback_seconds` | Additional direct-solve time after a failed iterative attempt |
| `recovery_seconds` | Final physical validation and reconstruction time |
| `total_seconds`, `elapsed_seconds` | Full solver path including guess handling, setup, iteration/fallback, checks, and recovery; excludes assembly |
| `assembly_seconds` | Time spent assembling the physical state and equation |
| `used_fallback`, `fallback_used` | Equivalent explicit fallback flags |
| `fallback_reason` | Exception or failed-acceptance explanation, or null |
| `initial_guess_supplied`, `initial_guess_used`, `initial_guess_valid` | Whether the proposal existed, was used, and passed input validation |
| `true_absolute_residual_l2` | Actual final unpreconditioned residual norm |
| `true_relative_residual_l2`, `relative_residual` | Residual norm divided by RHS norm, with a small denominator guard |
| `relative_current_residual` | Final physical local-current constraint residual |
| `gmres_info` | SciPy status when an iterative result was returned |

`maxiter` counts GMRES restart cycles; `restart` sets their maximum Krylov length. They must not be mistaken for the reported inner iteration count.

In strongly anisotropic cases, a chosen linear tolerance may be too loose to satisfy the separate local-current gate. If that causes routine fallback, tighten the same requested tolerance for every benchmark method rather than relaxing continuity for the learned method. The benchmark should report fallback rates and count all inference, setup, correction, and recovery time. Matrix assembly may be reported separately when it is identical across methods.

## Verification

Eleven new focused tests in `tests_device/test_current_system.py` pass, alongside all six existing focused electron-transport tests. The new tests cover:

- Bitwise direct potential and face-current parity against a saved v0.5 state.
- Independence of assembled snapshots from caller mutation.
- GMRES/direct agreement on an actual non-symmetric Hall matrix with each preconditioner.
- Physical wall-current and terminal/work consistency after iterative recovery.
- Rejection of unaccepted raw proposals.
- A local-current failure despite a deliberately loose linear tolerance.
- Nonfinite and incorrectly shaped proposal fallback.
- A deliberately false GMRES success result.
- Iterative and preconditioner exceptions.
- Rejection when the direct fallback itself returns a nonfinite result.
- Prescribed induction work and invalid physical/solver inputs.

```bash
PYTHONPATH=src python -m unittest discover \
  -s tests_device -p test_current_system.py -v
PYTHONPATH=src python -m unittest discover \
  -s tests_device -p test_open_transport.py -v
```

These tests establish interface behavior and preservation of the stated discrete physics. They do not demonstrate spatial convergence, neural-model generalization, M1 speed, GPU speed, or end-to-end simulation acceleration.
