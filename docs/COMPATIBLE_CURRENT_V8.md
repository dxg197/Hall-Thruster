# Work-compatible corner-flux current reconstruction (v8 development, opt-in)

Status: implemented, tested and studied as a **third, opt-in** reconstruction,
`compatible_corner`. Defaults are unchanged (`legacy`, direct solve). The new
scheme is not promoted to the default: it improves device-current grid
stability and cell/face work consistency substantially, but it is less
accurate than `boundary_constrained` on several manufactured potentials, and
its device current still depends on a numerical stabilization coefficient at
the grids tested. No converged-current, heating or hardware claim is made.

```python
solver = HybridElectronCurrent(mesh, reconstruction="compatible_corner")
# optional numerical settings (defaults shown):
solver = HybridElectronCurrent(mesh, reconstruction="compatible_corner",
    compatible_options={"stabilization": 1.0, "terminal_tangential": "adjacent",
                        "wall_extrapolation": False})
result = solver.solve(n_e, T_e, nu, B, J_i, anode_V)
result.metadata["compatible_work_audit"]   # exact work identity terms
```

CLI: `python -m hallcyl device-run --config ... --current-reconstruction compatible_corner`.

## 1. Diagnosis of the v7 cell/face work mismatch

Assignment step 1 reproduced the v7 results exactly on Apple M1. The
original and boundary-constrained device currents and work mismatches are
identical to the v7 records (1.849106 A / −21.98% and 1.895092 A / −31.59% at
12×32×32). `scripts/study_compatible_v8.py` then splits the paired electron
face work of those two schemes by tensor part. At 12×32×32:

| Term (W) | legacy | boundary_constrained |
|---|---:|---:|
| Face, symmetric normal–normal `σ_aa g_a²` | 10 290.7 | 10 152.2 |
| Face, symmetric off-diagonal `σ_ab g_a ⟨g_b⟩` | −10 114.5 | −9 971.3 |
| Face, Hall (skew) | 0.61 | 0.63 |
| **Paired electron work** | **176.86** | **181.46** |
| Cell constitutive work | 137.98 | 124.13 |

The Hall part is negligible. The paired work is the small difference of two
~10 kW symmetric terms. The parallel conductivity along the tilted magnetic
field is up to about 2 500 times the perpendicular one. The potential is
nearly constant along field lines, so `σ_∥ (b·∇φ)²` is small. The v5–v7
stencil, however, evaluates the normal gradient compactly (two points) and
the transverse gradient by averaging four neighbouring faces. That small
inconsistency, multiplied by `σ_∥`, produces:

* a large disagreement between the face-current work and the cell work,
  which uses averaged gradients in every direction; and
* spurious cross-field current. This explains why the device current falls
  so slowly with refinement.

The v7 independent review correctly located most of the defect in the
interior, but did not identify this mechanism.

## 2. Scheme

* **One discrete gradient per mesh vertex (corner).** It is assembled from
  the compact normal gradients of the faces touching that vertex. Corner
  dual volumes use exact cylindrical measures, and θ stays fully periodic.
* **Corner flux.** The anisotropic part `σ_A = σ − σ_⊥ I` (parallel excess
  plus the complete Hall tensor) acts at corners.
* **Compact flux.** The isotropic perpendicular part `σ_⊥` uses the compact
  two-point face flux.
* **Conservative face current.** This is the adjoint of the corner gradient:
  `I_f = (1/d_f) Σ_c w_cf W_c q_a(c) + A_f σ_⊥ F_n + I_ion`, plus the stability
  term below. Charge continuity, the exact particle-crossing ion face
  currents, the prescribed wall currents and the closed current graph are
  used exactly as before.
* **Hourglass stability.** A pure corner gradient cannot see modes that
  alternate in sign along two or more directions. A mimetic-type stability
  term penalizes only the part of the compact face force that the corner
  gradient misses, `r = (I − M) w`. That term is O(h²) for smooth fields,
  conservative and dissipative (`rᵀVκr ≥ 0`), with `κ = γ σ_A,nn` and γ = 1
  by default.
* **Walls.** Current-specified radial walls eliminate the unknown radial
  corner derivative using the full-tensor total-current condition, including
  pressure, ion current and the prescribed wall current, as v7 does.
* **Electrodes.** At terminal corners the tangential gradient uses the same
  weights for gradient and flux (`adjacent`). The alternative `zero`, the
  exact constant-plane condition, makes the symmetric operator part
  indefinite at high Hall parameter, so it is opt-in only.
* **Cell field for the particle push.** This is the mean of the cell's eight
  corner fields.

### Exact identity (no rescaling)

```
Σ_c W_c (−g_c)·q_A,c + compact work + stabilization work
    = paired electrostatic face work + boundary-corner work
```

The identity holds to roundoff (at most 8e-13 W in absolute value over all 31 compatible study solves).
The Hall tensor does exactly zero work at every corner (`E·σ_H·E = 0`). The
symmetric part of the assembled matrix is positive definite, which is
checked by eigenvalues at a Hall parameter of about 120. These properties
satisfy the assignment's discrete requirements: `F·σ_s·F ≥ 0` and
`F·σ_H·F = 0`.

## 3. Evidence (`results/v8_study`, M1 CPU, unchanged inputs and tolerances)

All 93 study solves (72 manufactured, 21 device) pass the production
true-residual, local-current and paired-work gates. Source hashes did not
change during the runs. `results/v8_study/run_all.sh` regenerates everything.
The figure is `results/v8_study/compatible_v8_evidence.png`.

### Frozen device state (anode current / cell − paired electron work)

| Grid | legacy | boundary_constrained | compatible_corner |
|---|---:|---:|---:|
| 3×8×8 | 5.0298 A / −15.31% | 4.4562 A / −75.01% | 1.3889 A / +38.86% |
| 6×16×16 | 2.5516 A / −29.95% | 2.4656 A / −52.05% | 1.5184 A / −8.89% |
| 9×24×24 | 2.0404 A / −26.49% | 2.0528 A / −39.03% | 1.4952 A / −9.15% |
| 12×32×32 | 1.8491 A / −21.98% | 1.8951 A / −31.59% | 1.4785 A / −7.38% |
| 6×16×32 | 2.1647 A / −11.00% | 2.0864 A / −41.69% | 1.4860 A / −4.25% |
| 12×16×16 | 2.2053 A / −39.29% | 2.2630 A / −45.58% | 1.5093 A / −14.99% |
| 12×16×32 | 1.8425 A / −21.72% | 1.8877 A / −31.37% | 1.4575 A / −10.17% |

* **Grid sensitivity.** The current change between the finest pair is
  **1.13%**, versus 10.35% (legacy) and 8.32% (boundary_constrained).
  Directional refinements: radial 0.6%, axial 3.6%, azimuthal 1.4%. The
  corresponding legacy changes are 15.7% and 19.7% for radial and axial.
* **Work mismatch.** The finest-grid cell − paired work mismatch is
  **−7.38%**, versus −21.98% and −31.59%. The remaining gap is accounted
  for: the stabilization work is 9.47 W (6.8% of paired work), and the
  wall-corner term is −0.26 W.
* **Lower current.** The device current is about 20% lower than in both v7
  schemes. That is consistent with less spurious cross-field transport, but
  it is **not** a validated operating current.

### Manufactured continuum problems (12×32×32)

| Case | Potential RMS error (V): legacy / BC / compatible | Electron-current error: legacy / BC / compatible |
|---|---|---|
| Unmagnetized | 0.0035 / 0.0035 / 0.0035 | 0.043% / 0.043% / 0.043% |
| Radial B | 0.0028 / 0.0028 / **0.0255** | 0.229% / 0.229% / 0.255% |
| Tilted | 0.142 / 0.049 / 0.064 | 1.00% / 0.24% / 0.30% |
| Tilted, β=50 | 0.302 / 0.081 / 0.215 | 0.97% / 0.21% / 0.38% |
| Variable n, Te | 1.575 / 0.707 / 1.211 | 1.95% / 0.78% / 1.20% |
| Insulating wall | 1.094 / 0.209 / **1.161** | 3.04% / 0.49% / 1.56% |

The insulating-wall terminal-current error is 23.66% / 4.91% / **4.43%**. The
unfavourable results stay in the record:

* **Worse potential than boundary_constrained.** The compatible scheme is
  less accurate than boundary_constrained on every magnetized manufactured
  potential.
* **Mesh-aligned field.** It is 9× worse than legacy for the radial field,
  because averaging over four faces widens the stencil in the aligned
  direction.
* **Error type.** Its potential errors are smooth, constant along field
  lines, and converge at about first to second order. They are not
  oscillations.

### Sensitivity to numerical options (frozen device)

| Grid | γ = 0.25 | γ = 1 (default) | γ = 4 | terminal `zero` |
|---|---:|---:|---:|---:|
| 6×16×16 | 1.4242 A | 1.5184 A | 1.6166 A | 1.5704 A |
| 9×24×24 | 1.4293 A | 1.4952 A | 1.5904 A | 1.5265 A |
| 12×32×32 | 1.4301 A | 1.4785 A | 1.5523 A | 1.5005 A |

The spread from γ shrinks with refinement (13% → 11% → 8.5%) but still
exceeds the grid change. The device current is therefore **not yet
independent of the numerical stabilization**. The stability term adds
cross-field transport that is not aligned with the field, which is the next
target to fix.

## 4. Coupled check

`configs_device/compatible_current_v8.json` is the v7 16 × 1 ns boundary
configuration with `compatible_corner`. It runs with particles, the 200-turn
winding, the nonlinear core, closed returns and thermal boundaries. Output is
in `results/v8_coupled/compatible_fixed2`.

| Quantity | Result |
|---|---|
| Final current | 1.4496 A |
| Electron temperature over the run | 3.06–8.20 eV |
| Maximum relative current residual | 2.8e-13 |
| Terminal minus face work | −1.9e-11 W |
| Atom-balance residual | 2.4e-16 |
| Particle/face-work defect | −5.4e-9 J (retained) |

This is an integration check, not steady operation.

## 5. Recommended next steps

1. Replace the isotropic stability weight with a field-aligned (parallel)
   stability term, or use a mixed / mimetic finite-difference inner product
   whose stability part does not add cross-field transport. Then repeat the
   γ sensitivity study. Acceptance means a γ-independent current to within
   the grid change.
2. Restore compact accuracy for mesh-aligned field components, for example
   by treating `b_n²σ_∥` compactly when `|b_t| ≪ |b_n|`, without breaking the
   work identity.
3. Make the boundary corner state second order (log/linear extrapolation of
   n, ν and B to wall and terminal corners).
4. Only then reconsider the default, the anode sheath closure, and new CNN
   data, as v7 already directs.

## 6. Other fixes in this revision

* **Portable parity test.**
  `tests_device/test_current_system.py::test_direct_matches_saved_v5_field_and_face_currents_bitwise`
  required bit-identical results to Linux-generated arrays. It fails on Apple
  M1 because SuperLU/BLAS rounding differs by about 8e-14 relative. It now
  requires agreement to 1e-12 relative, which still catches any operator
  change, and has been renamed to `..._to_roundoff`.
* **Corner diagnostics.** The face-local "constitutive current defect"
  diagnostics do not apply to the corner-flux current. They now report
  `None` instead of misleading values.
* **Known gate limitation, not changed.** The relative local-continuity gate
  divides by the largest face current. An exactly zero-current equilibrium
  (for example, Boltzmann balance with no ion flow) can therefore never be
  accepted. The existing tests avoid this by adding a through-current; the
  new tests do the same.
