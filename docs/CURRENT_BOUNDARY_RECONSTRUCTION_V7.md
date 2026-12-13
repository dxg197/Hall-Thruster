# Current reconstruction at walls and electrodes, v7

## Status and use

The new reconstruction is implemented and tested as an explicit option. The default remains `legacy`, which reproduces the saved v5/v6 electrical operator and preserves the earlier comparison evidence.

```python
solver = HybridElectronCurrent(mesh, reconstruction="boundary_constrained")
system = solver.assemble(n_e, T_e, nu_e, B_rtheta_z, J_i_rtheta_z, anode_V,
                         ion_face_current_A=trajectory_ion_current,
                         radial_total_current_A=wall_current)
result = solver.solve_assembled(system)

# Actual physical derivative used in the conductivity equation:
grad_phi_faces = system.face_potential_gradient(result.potential_V)
pressure_faces = system.pressure_force_V_m
```

The ion-face and wall-current arguments are optional. An explicitly supplied ion-face current takes precedence over interpolation from the cell ion-current vector. Without a specified wall-current array, the total radial electrical current is zero. All face currents use the mesh's oriented **+r, +theta, +z** directions; the inner wall's +r direction points into the plasma. The arrays store current in amperes, not current density.

The new scheme is a conservative, cell-centered, multipoint reconstruction on the existing cylindrical mesh. It is not a named MPFA-O implementation and has no general monotonicity or coercivity proof for arbitrary Hall tensors. Its operators are sparse NumPy/SciPy CPU operators; this change does not make the electrical solve a JAX or GPU kernel.

## Why the boundary needed attention

The earlier scheme correctly set the **total current** through each radial face. It did not set the radial electric field to zero. Its recovery of the radial gradient at a cell next to the wall, however, used only the nearest interior face gradient. That gives a first-order boundary reconstruction. The earlier axial electrode derivative used the potential difference from the electrode to the first cell center, which is also first order at the electrode.

This matters when the magnetic field is tilted. A radial electric field, an axial electric field, an electron pressure gradient, and ion flow can all contribute to the same normal wall current through the full conductivity tensor. A zero net wall current therefore does not imply a zero radial electric field. Large conductivity anisotropy can amplify comparatively small gradient errors into a substantial terminal-current error.

## Equations that remain authoritative

With electron temperature measured in electronvolts, define

\[
\mathbf F=-\nabla\phi+\mathbf E_{\rm ind}
             +T_e\nabla\ln n_e+\nabla T_e,
\qquad
\mathbf j_{\rm tot}=\boldsymbol\sigma\mathbf F+\mathbf j_i.
\]

The tensor retains both its dissipative symmetric part and its Hall skew part. For a positive density and collision frequency, its radial diagonal entry is positive. At a radial face the specified current density is \(j_w=I_w/A_f\), so the boundary derivative is obtained from

\[
\sigma_{rr}\,\partial_r\phi
=\boldsymbol\sigma_r\cdot
   (\mathbf E_{\rm ind}+T_e\nabla\ln n_e+\nabla T_e)
 +(I_i-I_w)/A_f
 -\sigma_{r\theta}\,r^{-1}\partial_\theta\phi
 -\sigma_{rz}\,\partial_z\phi.
\]

The pressure, ion-current, prescribed wall-current, and imposed inductive-field terms all enter this relation. There is no substitution of a guessed wall electric field and no fitted wall current. The derivative is eliminated algebraically before the current system is assembled.

The finite-volume incidence operator still enforces one current balance per cell:

\[
\mathcal B\,\mathbf I_{\rm tot}=0.
\]

Each internal face has one current shared by its two neighboring cells. Acceptance still requires the actual matrix residual and local face-current continuity to meet their thresholds. Passing those tests proves a solve of the selected discrete equations; it does not prove spatial convergence or experimental accuracy.

## Reconstruction choices

| Quantity | `legacy` | `boundary_constrained` |
|---|---|---|
| Radial total-current face value | Specified directly | Specified directly and also satisfied by the reconstructed constitutive gradient |
| Near-wall radial cell derivative | Nearest interior slope | Average of the constrained wall derivative and adjacent interior derivative |
| Axial electrode normal derivative | Electrode-to-first-center difference | Quadratic through the electrode potential and the first two cell potentials |
| Potential gradient tangent to an electrode | Zero for its constant potential | Zero for its constant potential |
| Pressure derivatives at axial electrodes | Zero normal derivatives of `ln(n)` and `Te` | One-sided quadratic extrapolation from interior `ln(n)` and `Te` |
| Boundary density and collision frequency | Adjacent cell values | Positive logarithmic extrapolation to the physical face |
| Boundary magnetic field and cell-derived ion current | Adjacent cell vector | Linear extrapolation to the physical face, in its cylindrical basis |
| Boundary electron-temperature face value | Adjacent cell value | Linear extrapolation, with a counted fallback if it would be negative |
| Force recovery | Legacy cell gradient | Cell gradient built from the same constrained physical normal derivatives |
| Face work | Incidence-compatible potential differences | Same compatible differences, with a reconstructed radial wall trace for radial ports |

For cell spacing \(h\), the new anode derivative is

\[
\left.\partial_z\phi\right|_a
=\frac{-\tfrac83\phi_a+3\phi_0-\tfrac13\phi_1}{h}.
\]

The cathode formula is its reflected counterpart. These formulas differentiate a quadratic exactly. Interior normal derivatives remain the existing centered differences. Transverse derivatives are constructed from cell gradients and extrapolated to an open boundary using the first two cell centers.

Free scalar derivatives use a one-sided quadratic through three interior centers. The minimum two-cell radial mesh uses a linear fit for this part. Positivity-preserving logarithmic extrapolation of `n` and `nu` is second-order consistent for a smooth positive field. It does not bound a large extrapolation when neighboring values are poorly resolved. The temperature fallback replaces only a negative **reconstructed face value** with its adjacent cell value. It does not clip stored temperature or add electron energy. Its count is available at

```python
system.reconstruction_diagnostics[
    "temperature_boundary_extrapolation_fallback_faces"
]
```

and in the recovered result's `metadata["reconstruction_diagnostics"]`. Such a fallback reduces local interpolation accuracy and should be investigated if it occurs frequently.

## Force reconstruction and power accounting are separate operators

`faces.D` is intentionally unchanged. Its potential differences form the incidence-compatible electrical work ledger and are also used by the preexisting thermal transport operator. Replacing it with a higher-order derivative multiplied by a nominal distance would break the exact potential-drop identity.

The actual conductivity gradient is instead exposed as `system.face_potential_gradient(phi)`. The cell electric force uses the corresponding normal derivatives. The electron cell current is evaluated from the cell conductivity and the recovered electric and pressure forces. As in the rest of the hybrid model, this cell current and the finite-volume face current are different spatial representations of the same continuum quantity.

For a radial wall, two adjacent cell potentials and the constrained wall derivative give a quadratic estimate of the wall potential. At the inner wall,

\[
\phi_w=\tfrac98\phi_0-\tfrac18\phi_1
        -\tfrac38\Delta r\,\left.\partial_r\phi\right|_w.
\]

The derivative term changes sign at the outer wall. This trace permits a nonzero prescribed radial current to carry explicitly accounted electrical power. The identity checked in v7 is

\[
P_a-P_c+P_{\rm radial}+P_{\rm imposed\ induction}
 =\sum_f I_{{\rm tot},f}\,\mathcal E_f
\]

up to the accepted continuity/roundoff error. The radial term is positive for power entering the plasma. `terminal_power_W` continues to denote only the two axial electrode powers; the radial contribution is in `metadata["radial_port_electrical_power_W"]`.

Useful diagnostics are:

| Metadata field | Interpretation |
|---|---|
| `max_radial_constitutive_current_defect_A` | Difference between the full reconstructed conductivity/pressure/ion current and the imposed radial current |
| `max_active_face_constitutive_current_defect_A` | Difference between the constitutive expression and the accepted nonradial face currents |
| `terminal_plus_radial_plus_induction_minus_face_work_W` | Complete electrical port/work residual |
| `cell_constitutive_minus_face_electron_work_W` | Difference between cell-quadrature electron `j.E` and the face electrical work representation |
| `radial_potential_work_omitted` | True only when the legacy scheme is used with a nonzero prescribed radial port current |

The legacy radial constitutive defect can be large because its radial wall-normal derivative is deliberately absent from the gradient operator. This diagnostic does not show a failure of its imposed face-current boundary condition or its accepted current continuity. The new scheme makes the physical reconstructed gradient satisfy that boundary relation as well.

The port/work identity does **not** establish exact particle-force/work equivalence. The device's ion-particle work versus ion-face work defect must still be monitored. The local cell-quadrature work difference is reported rather than forcibly canceled with an energy correction.

## Evidence and limits

The boundary-specific tests in `tests_device/test_boundary_reconstruction.py` check:

1. An exact quadratic terminal potential with a tilted magnetic field and an independently inverted electron momentum matrix used to construct a known ion source.
2. Boltzmann electron equilibrium with a nonzero terminal pressure gradient.
3. The full radial current constraint with pressure, ions, a nonzero prescribed wall current, and an imposed inductive field.
4. Electrical port/work balance and invariance of fields/currents/work under a common potential offset.
5. The minimum supported radial mesh, explicit legacy selection, rejection of a mismatched assembled system, and a counted temperature-face fallback without mutation of stored state.

The existing current-system suite still includes bitwise agreement between the legacy calculation and the saved v5 state. The independent v7 studies compare both schemes against continuum manufactured cases and the same cached magnetic field. They do not feed the new scheme a reference potential or tune a wall current to a finest-grid result.

The final evidence is recorded in `sample_results/v7_boundaries/standard/manufactured_report.json`, `device_report.json`, `constitutive_consistency.json`, and `recovery_work_audit.json`. The comparison interpretation and source hashes belong to `docs/BOUNDARY_VALIDATION_V7.md` and those reports.

The frozen device-state current sequence for the new scheme was approximately 4.4562, 2.4656, 2.0528, and 1.8951 A on 3×8×8, 6×16×16, 9×24×24, and 12×32×32 grids. The last current change falls from the legacy 10.35% to 8.32%. That is a measured improvement, but the sequence is **not converged** and neither scheme's finest value is a physical reference current.

The separate recovery audit also finds an adverse tradeoff. On the 12×32×32 frozen state, the new cell-quadrature electron `j.E` is 57.32 W below its paired electron face work, or 30.25% of axial terminal power. The legacy difference is 38.87 W, or 21.02%. These are spatial reconstruction/coupling discrepancies, even though the conservative face port/work residual is tiny. Improved face-current verification therefore does not justify treating the cell force, cell current, and thermal-work coupling as converged. This unresolved discrepancy is an additional reason to retain the explicit opt-in scheme and continue a compatible force/current/work study.

The reproducible regional audit `scripts/audit_current_work_regions.py` writes `sample_results/v7_boundaries/standard/recovery_work_regions.json` from the saved accepted potentials, with input/source hashes and no additional PDE solve. For the new scheme, the signed discrepancy is −5.304 W in the first/last axial cell planes, −4.896 W in the first/last radial cell shells excluding those planes, and −47.122 W in the remaining interior. The legacy values are −2.347, +9.077, and −45.604 W. Thus most of the discrepancy persists in the interior; part of the smaller legacy global discrepancy comes from cancellation by its wall-adjacent contribution. These signed regional values localize a representation mismatch, not independently known physical heating error. A full-stencil compatible force/current/work treatment is needed beyond a boundary-only correction.

Evaluating the new gradients directly on a smooth known potential produces errors approaching second order at radial walls, axial electrodes, and interior faces. Solving the complete highly anisotropic PDE on the available grids does not show uniformly second-order potential convergence. In particular, tilted-field and variable-pressure cases remain sensitive to the mesh. The current stencil, anisotropy amplification, corner behavior, boundary state extrapolation, and field representation must be separated in further studies. A second-order local polynomial is not a global convergence certificate.

Physical approximations also remain:

- Electrons are an inertialess quasineutral fluid with scalar temperature and isotropic pressure. The current boundary is applied at the fluid boundary, not through a resolved kinetic sheath.
- A zero radial total current represents an imposed net current condition. It does not evolve dielectric surface charge, secondary-electron emission, magnetic presheaths, or the electron energy distribution.
- The extrapolated `n`/`Te` pressure closure is distinct from the energy solver's reservoir/inflow temperature condition. A coupled sheath/energy/current boundary model remains a physical upgrade.
- The imposed induction option accounts for an externally supplied electric field. It does not turn the magnetostatic device model into a self-consistent electromagnetic solve.
- A centered linear full-Hall reconstruction is not guaranteed to be monotone for arbitrary anisotropy and unresolved gradients. There is no result here that justifies using ML to smooth away a current residual or a missing physical instability.

The existing trained CNN checkpoint is tied to its operator, feature definition, and source hashes. This numerical change invalidates that binding. Any retraining or acceptance study must explicitly identify the reconstruction scheme, preserve the same residual/continuity gates, and measure benefit on independent states.

## Reference context

The electron-fluid closure follows the standard generalized-Ohm-law/current-conservation modeling approach; the boundary formulas above are derived for this code and validated by its own tests. Relevant primary model documentation is the [University of Michigan PEPL HallThruster.jl physics model](https://um-pepl.github.io/HallThruster.jl/dev/explanation/physics/), especially its electron and sheath sections. That documentation also makes clear that quasineutral electron-fluid equations do not resolve a plasma sheath and require boundary/sheath approximations. It does not validate the present three-dimensional reconstruction or the thruster hardware model.
