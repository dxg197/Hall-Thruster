# Independent review of v7 boundary current and energy consistency

## Finding that controls the interpretation

The new radial-current constraint, terminal-gradient reconstruction, and
radial trace work are algebraically consistent in the reviewed code. The
tests exercise useful limiting cases and the work ledger keeps boundary
exchanges visible. These results support an **opt-in research
discretization**.

They do not establish converged electric force or local electron heating.
On the finest retained frozen-device mesh, the cell constitutive electron
work is **124.134 W**, while the paired electron face work is **181.456 W**.
The discrepancy is **−57.322 W**, or **−31.590% of paired electron work**
and **−30.248% of terminal power**. The corresponding legacy discrepancy is
−21.980% of paired electron work. Thus the boundary change improves specific
boundary-current tests but does not improve every numerical work diagnostic.

This is a **mismatch between numerical reconstructions**, not a measured
31.590% error against known physical heating. Neither reconstruction becomes
the true continuum heating merely because it satisfies an accounting
identity. The discrepancy remains a blocking issue for a claim of converged
force/heating coupling or predictive device performance.

No production code was changed during this review. The reproducible audit
is `scripts/audit_cell_work_v7.py`; its final source-matched output is
`sample_results/v7_boundaries/standard/independent_cell_work_audit.json`.

## What was reviewed and independently checked

The review covered `BoundaryConstrainedReconstruction`,
`HybridElectronCurrent.assemble`, `recover_result`, the thermal-boundary
integration, the v7 current and energy tests, `study_device_boundaries_v7.py`,
and `energy_audit.py`.

The independent work audit reads accepted saved cell electric fields,
potentials, and face currents. It does not solve another potential problem.
It obtains conductivity by inverting the dimensional 3×3 electron momentum
matrix, independently of the production conductivity formula. It uses the
production scalar-gradient reconstruction deliberately, so it checks the
meaning of the reported cell constitutive diagnostic rather than silently
substituting a different field model.

The audit covers both schemes at four frozen-device resolutions and both
schemes for all six manufactured cases at the finest resolution: 20 cases.
It checks source snapshots and NPZ hashes against the accepted case records.
Sources were unchanged during the audit. Comparison with the separately
generated production-recovery audit agrees in the cell-minus-face
discrepancy to **1.14×10⁻¹³ W** over the eight common device cases. Rebuilt
paired and normal-gradient work agree with the saved study records to
**9.67×10⁻¹³ W** or better.

Reproduce from the project root:

```bash
PYTHONPATH=src python -m scripts.audit_cell_work_v7
```

The JSON contains absolute powers, both normalization denominators,
source/NPZ/record hashes, environment information, and the comparison with
`recovery_work_audit.json`. It refuses changed case sources or mismatched
NPZ hashes instead of silently mixing generations of results.

## Correctly implemented boundary relationships

### Radial current and electric field

A floating or insulating radial boundary prescribes total normal current,
not a zero radial electric field. The new reconstruction uses the full
normal row of the conductivity tensor, the pressure force, any prescribed
inductive field, and ion current to eliminate the radial potential
derivative. In the code’s oriented-face convention,

```text
sigma_rr * d_r(phi)
  = sigma_r · (pressure + E_ind)
    + (I_ion - I_wall)/area
    - sigma_rtheta * d_theta(phi)
    - sigma_rz * d_z(phi)
```

The signs match `J_e = sigma * (-grad(phi) + pressure + E_ind)` and
`I_total = I_e + I_ion`. The tangential gradients at radial faces are
independent of the eliminated radial normal derivative, so the local
elimination does not omit a hidden radial self-coupling. The final
constitutive wall-current residual is checked independently of overwriting
the exported boundary face current.

### Electrode planes and wall trace

Constant-potential axial planes have zero tangential potential derivative.
The quadratic one-sided normal derivative has the correct coefficients for
the wall value and the first two cell centers. The radial trace

```text
phi_wall = (9/8)*phi_first - (1/8)*phi_second
           - side*(3/8)*dr*radial_gradient_at_wall
```

is exact for a quadratic radial potential with the specified derivative.
Here `side=+1` at the inner wall and `side=-1` at the outer wall. This is a
**plasma-side numerical trace**, not a solved electrode/material potential
or a sheath drop.

### Electrical work signs

Interior face work uses the oriented difference of cell potentials.
Terminal faces use the electrode-to-cell or cell-to-electrode drop. Radial
faces use the reconstructed trace-to-cell drop. With accepted discrete
current continuity, these terms telescope to

```text
paired electron work + paired ion work
  = axial terminal power + radial port power + prescribed inductive work
```

The nonzero-radial-port and gauge-shift tests exercise this extended
identity. In the main floating-wall device runs, total radial current is
zero, so radial electron and ion electrical work cancel in the sum, while
their separate contributions can remain nonzero.

The legacy metadata field `terminal_minus_face_work_W` omits radial and
inductive input terms by definition. For a general current problem, the
appropriate full identity is
`terminal_plus_radial_plus_induction_minus_face_work_W`. A nonzero value of
the shorter field under driven radial ports is not by itself a sign error.

## Three work quantities that must not be conflated

1. **Paired face work** multiplies conservative face current by the
   incidence-compatible potential difference. It is the source used by the
   electron-energy update and the electrical work accounting.
2. **Cell constitutive electron work** computes the volume sum of
   `sigma_cell*(E_cell + pressure_cell) dot E_cell`. The cell electric field
   is also the field used by the current device’s particle force gather.
3. **Normal-gradient face work** multiplies total face current by the
   reconstructed physical normal potential gradient times face distance.
   Its boundary reconstruction differs from the paired potential drop.

The third comparison can be small while the second differs greatly from
the first. The retained frozen-device numbers demonstrate this directly.

| Mesh | Scheme | Cell electron work, W | Paired electron work, W | Cell-minus-paired / paired electron | Cell-minus-paired / terminal | Normal-gradient-minus-paired total / terminal |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 3×8×8 | legacy | 419.170 | 494.926 | −15.306% | −15.061% | 0.0000% |
| 3×8×8 | boundary constrained | 109.352 | 437.570 | −75.009% | −73.654% | −1.8360% |
| 6×16×16 | legacy | 173.101 | 247.104 | −29.948% | −29.003% | 0.0000% |
| 6×16×16 | boundary constrained | 114.358 | 238.504 | −52.052% | −50.352% | −0.9137% |
| 9×24×24 | legacy | 144.072 | 195.991 | −26.491% | −25.445% | 0.0000% |
| 9×24×24 | boundary constrained | 120.260 | 197.229 | −39.026% | −37.495% | −0.6292% |
| 12×32×32 | legacy | 137.983 | 176.857 | −21.980% | −21.023% | 0.0000% |
| 12×32×32 | boundary constrained | 124.134 | 181.456 | −31.590% | −30.248% | −0.4731% |

All fractional entries use the absolute value of the specified denominator.
Near-zero legacy values in the last column are an identity of the
two-point normal derivative used there; they do not show that the cell
force or constitutive heating has converged.

The gap is present in production recovery metadata as
`cell_constitutive_minus_face_electron_work_W`. A direct production solve
on the smallest frozen grid also confirmed the independent reconstruction:
−328.2181879859613 W cell-minus-face electron work, with 437.5701014297691 W
paired electron work, 8.0534181490042 W paired ion work, and
445.623519578792 W terminal work. Those separate definitions explain the
difference between electron-normalized and terminal-normalized percentages.

## Is the gap confined to device boundaries?

No. It is smaller in the smooth manufactured tests, but it is not absent.
At 12×32×32, the signed cell-minus-paired discrepancy as a percentage of
paired **electron** work is:

| Manufactured case | Legacy | Boundary constrained |
| --- | ---: | ---: |
| Unmagnetized | −0.0063% | −0.0263% |
| Radial magnetic field | −0.0245% | −1.3467% |
| Tilted magnetic field | +0.0056% | −0.1991% |
| Tilted, Hall parameter 50 | +0.0084% | −0.2048% |
| Tilted with variable pressure | +0.1283% | −0.2374% |
| Tilted insulating wall | −2.7302% | −1.9217% |

These tests have artificial signed ion currents, so electron and ion work
can strongly cancel in the terminal total. Reporting only a terminal
normalization would obscure that distinction.

The separately reproduced localization in
`sample_results/v7_boundaries/standard/recovery_work_regions.json` further
shows that most of the frozen-device discrepancy is outside the first
boundary-adjacent cells:

| Disjoint region at 12×32×32 | Legacy gap, W | Boundary-constrained gap, W |
| --- | ---: | ---: |
| First/last axial planes | −2.347 | −5.304 |
| First/last radial shells, excluding axial planes | +9.077 | −4.896 |
| Remaining interior cells | −45.604 | −47.122 |
| Total | −38.874 | −57.322 |

The smaller legacy total partly reflects cancellation between its radial
shell contribution and its interior deficit. The new scheme’s larger net
gap therefore does not establish that its continuum solution is worse by
the same amount. Conversely, correcting the boundary constitutive current
does not fix the existing bulk field/current/work compatibility problem.

The device state combines strongly anisotropic transport with spatially
varying field and conductivity. Those conditions amplify sensitivity to
interpolation, gradient reconstruction, and cancellation. This is an
inference from the comparison, not a completed attribution study. The
regional calculation locates discrepancies between operators; it does not
prove a unique error mechanism. Future work should test compatible field
gather, conservative current deposition, and constitutive reconstruction
together, keeping the physical power definition fixed.

## Corner and pressure-closure limitations

The mesh has face-centered boundary conditions and no separate unknown at
the exact radial/axial intersection. Constant electrode potential and
specified radial current meet there as mixed boundary conditions. A
second-order one-sided stencil for smooth fields does not by itself imply
second-order global convergence at all such intersections or in unresolved
layers. The manufactured and fixed-state studies remain the evidence for
observed convergence. No new blanket global second-order claim is
warranted.

The new tests cover a quadratic terminal potential with a tilted tensor,
an axial Boltzmann pressure equilibrium, a full pressure/ion/inductive wall
constraint, nonzero radial port work, a gauge shift, and the minimum
two-cell radial mesh. They do not constitute an independent kinetic sheath
or physical corner benchmark.

The current pressure force uses extrapolated interior density and
temperature. A thermal terminal can simultaneously use a distinct
fixed-temperature plasma reservoir. These are separate boundary closures;
they are not yet one shared sheath-edge plasma state. A future anode sheath
model must relate collected charge, pressure, energy flux, and potential
drop consistently.

Positive density and collision frequency use logarithmic extrapolation.
This preserves positive face values for positive finite inputs, but it is
not an upper-bound limiter for noisy or steep PIC-derived profiles.
Temperature extrapolation falls back to the adjacent cell when the linear
face value would be negative. The final code reports the fallback count in
`temperature_boundary_extrapolation_fallback_faces`; this is a local order
reduction, not a change to stored cell energy. Smooth-field convergence
claims must not be transferred to cases where these fallbacks are active
without checking them.

## Coupled study energy review

No double-count was found in `study_device_boundaries_v7.py` or its use of
`audit_device_energy_history` under the current floating-wall device model:

- Net axial electron boundary energies enter the plasma/material balance
  once. The new advective/conductive component entries are diagnostic
  decompositions and are not added again.
- Radial electron energy is an internal transfer to the wall exchange.
  The combined balance uses the resulting wall material heat and erosion
  outputs, not both the radial electron flux and those outputs.
- Ionization energy is retained in stored or outgoing particle internal
  energy; the diagnostic ionization gain is not added a second time to the
  combined budget.
- Wall heat is a transfer into the separate solid model. Its later stored
  thermal energy is not added again to this control-volume balance.
- Cathode thermal emission, attachment gap, supply, coil/core, and plenum
  budgets remain separate. The attachment gap is not silently supplied as
  an additional plasma source or subtracted from the computed state.

The study’s acceptance criterion subtracts the *measured numerical ion
particle/face work defect* from the combined residual to diagnose the
remaining unexplained part. This does not repair particle work or certify
energy-conserving particle coupling. A short study can therefore satisfy
its bookkeeping criteria with a substantial identified coupling defect or
cell-versus-face work mismatch. The handoff should state that meaning
whenever it reports that these cases passed.

The final coupled-study script includes `source_unchanged_during_study` in
its `all_passed` expression. A changed-source run therefore fails the final
gate and needs a new reproducible run before being used as final evidence.

The current device uses zero total radial current and no imposed induction.
If a future device driver activates driven radial electrical ports or
prescribed inductive work, its combined audit must add those input terms;
the current generic current-solver tests include these terms, but the
present device balance is scoped to its existing ports.

## Acceptance boundary for this handoff

The evidence supports the implemented boundary-current constraints,
explicit thermal reservoirs, signed component ledger, and a useful
comparison against the preserved legacy scheme. It does not support claims
that current calculations are now fully converged, local heating is
accurate to the smaller 0.473% normal-gradient diagnostic, the particle and
fluid electric work are identical, or the terminal sheaths are resolved.

The next numerical priority is reducing and explaining the cell/face/particle
work mismatch with compatible operators and convergence evidence. The next
boundary physics priority remains a shared anode sheath potential, current,
and heat-flux closure. Neither priority should be bypassed by smoothing a
field or by training a CNN to match a terminal current while those
relationships remain unresolved.
