# Initial electron-current spatial sensitivity

**This result prevents a predictive spatial-accuracy claim for the current development driver.** The anode current decreases from 11.72 A on a 2×8×4 plasma mesh to 1.849 A on a 12×32×32 mesh. The last refinement still changes the current by 10.35% relative to the finer value. The finest result is a measured sensitivity point, not an estimate of the true current.

**Release gate: no claim of a spatially converged operating current.** The development archive can preserve these results as evidence of the unresolved numerical limitation; they do not qualify it for predictive thruster performance claims.

## Controlled problem

This is a prescribed initial electron-current closure, with no particle sampling, time integration, reactions, temperature evolution, learned model, or plasma self magnetic field. The geometry is the same annular channel on every mesh: 30–50 mm radius, 30 mm length, full 2π angle. Only the plasma transport mesh changes.

The magnetic field is calculated once from the current development configuration: a finite 200-turn rectangular winding pack, 2 A winding current, and the illustrative nonlinear U-shaped core at 293.15 K. Its exterior cylindrical mesh is **16×8×20** over 5–85 mm radius and 0–80 mm axial position. The native physical components `(Br, Btheta, Bz)` are cached in `external_field_16x8x20.npz`, then interpolated with periodic angular padding to each plasma mesh. Plasma coordinates use the same +20 mm axial offset into this exterior domain. This isolates plasma-grid sensitivity; it does not establish convergence of the magnetic mesh or accuracy of the illustrative coil/core design.

Every plasma mesh receives the same analytic state:

- Ion density: `1e17 * (1 + 0.15*cos(theta))` m⁻³.
- Neutral density: `5e18 * (1 + 0.15*cos(theta))` m⁻³.
- Electron temperature: exactly 8 eV, held unchanged.
- Collision frequency: `max(nn*k_elastic(8 eV) + 0.02*e*abs(B)/me, 1e5)` s⁻¹, using the same packaged xenon Maxwellian rate table.
- Ion current: `Ji_z = e*ni*1000` A m⁻², with zero radial and angular components.
- Boundary values: anode 100 V; cathode 0 V; prescribed zero total radial current; periodic angle.

The present transport operator evaluates conductivity from the interpolated physical state at each face, retains the Hall tensor, and uses the same face fluxes for current conservation and electrical work. The prescribed ion current is divergence free and contributes 0.08053 A to the terminal current.

## Measured refinement

The current change column uses `abs(I_fine-I_previous)/abs(I_fine)`. Potential RMS is the volume-weighted RMS of the absolute potential with the terminal reference fixed at 0 V. Small changes in this single RMS measure must not be confused with small changes in the potential field.

| Plasma mesh `(nr, ntheta, nz)` | Anode current (A) | Potential RMS (V) | Current change from previous mesh |
|---|---:|---:|---:|
| 2×8×4 | 11.720739 | 68.006355 | — |
| 3×8×8 | 5.029792 | 69.918429 | 133.03% |
| 6×16×16 | 2.551577 | 69.671169 | 97.12% |
| 9×24×24 | 2.040448 | 68.632687 | 25.05% |
| 12×32×32 | 1.849106 | 67.790686 | 10.35% |

The last pair's potential difference, evaluated at the previous mesh's centers, has a volume-weighted RMS of **2.798 V**, or **4.129%** of the interpolated finer potential. No convergence order or extrapolated current is claimed: these meshes do not yet demonstrate a sufficiently established asymptotic range.

All five solves satisfy the algebraic current equation to relative residual at most **6.84×10⁻¹³**. The terminal-versus-face electrical work mismatch is at most **2.36×10⁻¹⁰ W**. Electron temperature remains exactly 8 eV. These are useful conservation checks, but they do not establish spatial accuracy. A solver can satisfy an inaccurate discretization to high precision.

## Which direction matters?

The additional four cases hold the angular mesh fixed at 16 cells:

| Radial cells | Axial cells | Anode current (A) | Potential RMS (V) |
|---:|---:|---:|---:|
| 6 | 16 | 2.551577 | 69.671169 |
| 6 | 32 | 2.164683 | 71.341849 |
| 12 | 16 | 2.205305 | 67.317938 |
| 12 | 32 | 1.842462 | 67.806750 |

At 12 radial and 32 axial cells, doubling the angle from 16 to 32 cells changes the current from 1.842462 A to 1.849106 A, only **0.36%** relative to the latter. Independent radial or axial refinement at fixed angle changes current by roughly 14–18%, depending on the comparison and denominator. Radial and axial resolution dominate this particular initial state. This does not establish angular convergence for a transient with spokes or particle noise.

## Boundary and anisotropy diagnosis

The cell Hall parameter is approximately **41.5–46.9**. The corresponding parallel-to-perpendicular dissipative conductivity ratio reaches **2197**. On the finest grid the anode's axial conductivity ranges from **0.142 to 24.68 S/m**, and the local normal current density ranges from approximately **−3.57 to +21.62 kA/m²**. The terminal current is strongly concentrated in radius; its local peaks change substantially as the mesh is refined. Meanwhile, the volume RMS magnetic field changes by only about 0.35% between the coarsest and finest plasma sampling. A nearly unchanged global magnetic RMS therefore does not imply that field orientation, boundary currents, or transport accuracy are resolved.

We specifically checked a suspected boundary defect: the radial boundary rows of the normal-gradient operator `D` are zero, but **those rows are excluded from `cell_average`**. Wall-adjacent cell and transverse-face radial derivatives instead use the nearest interior radial derivative. Setting the boundary total flux directly does not impose zero radial electric field in the adjacent cells. The radial boundary's unused diagnostic gradient must not be interpreted as a separately imposed electrostatic Neumann condition.

`radial_boundary_audit.json` records a targeted manufactured flux audit. Its smooth analytic potential has constant terminal values and exactly zero radial current at both walls for a tilted magnetic conductivity, while the physical radial electric field at the walls reaches approximately 1.5 kV/m. The reconstructed wall-adjacent radial field is nonzero. The relative error in active-face currents decreases from **11.72% → 5.95% → 2.42%** on 3×8×8, 6×16×16, and 12×32×32 meshes. This supports consistency for that smooth flux test. It is not a full PDE solution convergence test or proof that the operator is adequate for the device.

The current reconstruction uses only the nearest interior radial slope at the wall, so the wall-adjacent transverse derivative is locally first order. Strong anisotropy can magnify this truncation error, and oblique field lines meet mixed insulating/equipotential boundaries. These are credible causes of the measured sensitivity. The audit did **not** identify a proven zero-radial-field implementation bug, and no operator was changed in this study.

A concrete next numerical task is to assess a boundary-constrained higher-order gradient or an anisotropy-aware conservative multipoint flux formulation. If using a ghost/face gradient, determine the radial electric field from the full normal-current condition—including ion current, pressure, and Hall terms—and use that same reconstruction consistently in neighboring transverse fluxes. Verify manufactured fluxes and full PDE solutions, then repeat this fixed-state current study before claiming spatial accuracy. Compatible work ledgers and tiny linear residuals should remain acceptance conditions; they cannot substitute for refinement evidence. ML smoothing or a surrogate cannot remove this unmeasured discretization bias or establish convergence.

## Reproduction and evidence

From the project root:

```sh
PYTHONPATH=src python scripts/study_initial_current_spatial.py --include-finest
PYTHONPATH=src python scripts/study_initial_current_spatial.py --diagnostic-levels
PYTHONPATH=src python scripts/audit_radial_boundary_gradient.py
python scripts/plot_initial_current_spatial.py
```

The cached magnetic field is reused unless `--rebuild-field` is explicitly supplied. `report.json` and `diagnostic_report.json` contain the full measurements, residuals, work identities, and source hashes. The plasma `.npz` files preserve the potential, native E/B components, prescribed state, conservative face currents, face conductivity, positions, and boundary masks. `external_field_metadata.json` records the coil/core configuration and magnetic solver metadata. `initial_current_spatial.png` and `.pdf` visualize the measurements. `radial_boundary_audit.json` documents the independent flux consistency check.

The diagnostic-level command, nonmonotone-mesh comparison guard, and expanded source-hash inventory were added to the script after the main five-grid dataset was collected. They do not change the magnetic calculation, constitutive physics, or five-grid solution path. Both study reports record unchanged physics-source hashes during their respective runs; no device or transport implementation was edited for this study. `source_and_artifact_hashes.json` records the final reproducible script snapshot and hashes of all study artifacts.
