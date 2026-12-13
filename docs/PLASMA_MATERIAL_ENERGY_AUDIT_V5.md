# Independent plasma and material-transfer energy audit

`src/hallcyl/energy_audit.py` reconstructs the energy balance from the exported history. It checks the electron, heavy-particle, ionization, boundary and material-transfer ledgers together. It does not erase the measured particle/face work mismatch, and it does not claim conservation of the complete electromagnetic or hardware system.

## Control boundary and signs

The stored state inside this audit is:

- Electron internal energy, `electron_energy_J`.
- Kinetic energy of the surviving Xe and Xe+ particles, `heavy_kinetic_energy_J`.
- Ionization energy carried by surviving Xe+, `ionization_stored_energy_J`. Ground-state neutral Xe is the chosen zero for this internal-energy contribution.

The solid walls, absorbed particles, exhaust, electrical terminals, incoming feed and external excitation losses are outside this control boundary. A transfer into a wall is counted when the particle/electron energy leaves the plasma, even if the separate thermal solver applies the accumulated heating later.

All axial electron-energy fluxes are signed **outward**. Electron inflow from the cathode therefore normally appears as a negative value. Keep that sign; taking its absolute value breaks the balance.

## Combined identity

Define the cumulative residual

\[
\begin{aligned}
R={}&\Delta U_e+\Delta K_h+\Delta I_{\rm Xe^+}\\
&+E_{e,a}^{\rm out}+E_{e,c}^{\rm out}\\
&+K_a^{\rm out}+K_c^{\rm out}+I_a^{\rm out}+I_c^{\rm out}\\
&+Q_{\rm wall}+E_{\rm erosion}+E_{\rm excitation}\\
&-K_{\rm feed}^{\rm in}-W_{\rm terminal}.
\end{aligned}
\]

Here `a` denotes the absorbing anode plane, `c` the open exhaust/cathode plane, and `h` both heavy species. `Q_wall` is the heat transferred to the two radial material walls. `E_erosion` is the surface binding-energy cost plus kinetic energy assigned to removed target atoms.

The partitioned implementation should satisfy

\[
R=W_{\rm particles}-W_{i,\rm faces}+\epsilon_{\rm accounting}.
\]

`W_particles` is the measured kinetic-energy change produced by the actual particle push. `W_i,faces` is the ion electrical work formed with the face charge-transfer ledger and the newly solved electrical potential. Their difference is retained as a numerical coupling defect. The particle force uses a lagged, nearest-cell field; the face work uses a different spatial/time pairing. A small unexplained accounting remainder does not make this coupling defect zero.

### Exported columns used

| Role | History columns |
|---|---|
| Stored state | `electron_energy_J`, `heavy_kinetic_energy_J`, `ionization_stored_energy_J` |
| Axial electron transfer | `electron_anode_energy_out_J`, `electron_cathode_energy_out_J` |
| Axial heavy kinetic transfer | `anode_heavy_kinetic_J`, `exhaust_kinetic_J` |
| Axial ion internal-energy transfer | `anode_ionization_J`, `exhaust_ionization_J` |
| Radial material transfers | `wall_heat_J`, `wall_erosion_energy_J` |
| Excitation sink | `excitation_loss_J` |
| Inputs | `injected_kinetic_J`, `terminal_work_J` |
| Expected coupling defect | `particle_field_work_J` minus `ion_face_work_J` |

The audit subtracts the first row of each cumulative transfer, so it can audit a recorded segment without assuming that every accumulator starts at zero. Missing ledger columns are errors; unavailable terms are never silently replaced by zero.

## Why the terms close

The heavy-particle push obeys

\[
\Delta K_h=W_{\rm particles}+K_{\rm feed}^{\rm in}
-K_r^{\rm out}-K_a^{\rm out}-K_c^{\rm out}+\epsilon_K.
\]

The radial contribution includes both neutral and ion kinetic energy. The open particle boundary removes the actual weighted particle after its first hit and records its energy. There is no wrapping at an axial boundary or reflected particle in this branch.

Ionization consumes electron energy and increases the ion's tracked internal energy by the same amount:

\[
\Delta I_{\rm Xe^+}=L_{\rm ionization}
-I_r^{\rm out}-I_a^{\rm out}-I_c^{\rm out}+\epsilon_I.
\]

Partial ionization preserves weighted heavy kinetic energy because the neutral and newly created ion retain the same physical velocity. Resonant charge exchange swaps charge labels for equal-weight portions; it preserves heavy kinetic energy and the total number of singly charged ions. Its global internal-energy sum is consequently unchanged, up to floating-point accumulation.

The electron energy operator obeys

\[
\Delta U_e=W_e-L_{\rm ionization}-E_{\rm excitation}
-E_{e,r}^{\rm out}-E_{e,a}^{\rm out}-E_{e,c}^{\rm out}+\epsilon_e.
\]

The floating-wall exchange and material model obey

\[
Q_{\rm wall}+E_{\rm erosion}
=K_r^{\rm out}+I_r^{\rm out}+E_{e,r}^{\rm out}
+\epsilon_{\rm surface}-\epsilon_{\rm exchange}.
\]

This equation includes the ion acceleration through an unresolved sheath. The electron-energy sink at the sheath edge supplies that acceleration plus primary-electron heat minus emitted-secondary energy. Absorbed Xe+ recombines, and its tracked ionization energy is deposited once. Absorbed neutral kinetic energy is also deposited once. The current implementation assigns the full recombination energy to wall heat; a radiative or escaping fraction would require an explicit extra loss term.

Finally, the compatible electrical face ledger gives

\[
W_e+W_{i,\rm faces}=W_{\rm terminal}+\epsilon_{\rm faces}
\]

for the current branch's zero net radial current and electrostatic field. Adding the four balances gives the stated combined identity. The residual contains local solver, particle, reaction and accumulation roundoff, together with any genuinely missing transfer.

The audit also checks the electron balance and electrical face-work balance separately. When the history includes local residual accumulators, it compares their expected signed sum with the unexplained remainder.

## Terms that must not be added a second time

`electron_radial_energy_out_J` is an internal transfer in the combined plasma/material expression: it is already represented in `wall_heat_J + wall_erosion_energy_J`. Adding it again double counts the sheath and electron wall loss.

`ionization_storage_gain_J` is also internal. It is debited from electron energy and credited to the tracked ion internal energy. Only the excitation loss remains an external sink in this model.

The wall's later stored thermal energy, contact loss and radiated energy belong to a **separate solid ledger**. Adding those while retaining `wall_heat_J` would count the same plasma-to-solid transfer twice. If the control boundary is enlarged to include the solid, replace that transfer by the solid's stored-energy change and its actual outgoing losses.

The supply input, output-capacitor storage, coil input and magnetic energy are also outside this audit. The plasma uses terminal work; the supply separately checks how its source and capacitor provided that work. The quasistatic magnetic refresh omits induction and reciprocal back-EMF in this hybrid branch, so its field energy cannot simply be appended to create a valid global conservation claim.

The cathode boundary's prescribed electron temperature and the thermal cathode's emission temperature are different reduced descriptions. Their attachment/conditioning energy gap is reported separately. The isothermal plenum reservoir is likewise a separate feed-energy ledger.

## Absorbing neutral walls: conservative accounting, limited physics

The current radial particle boundary is an absorber for Xe neutrals. It removes their weighted inventory from the plasma and deposits all their incident kinetic energy into wall heat. Absorbed ions are removed and recombined, but no neutral is reintroduced. The atom ledger records these as boundary losses; it does not claim that xenon atoms are destroyed.

This is a material-boundary approximation. Reflection, thermal accommodation, surface residence, desorption and neutral recycling are absent. In a model with diffuse thermal re-emission, wall heating must use **incoming minus outgoing** kinetic energy, and the returned xenon population must reenter the particle inventory. Treating a reflected/re-emitted neutral as an additional injected source while retaining full absorbed heat would create energy and/or double count mass. The current absorber can therefore change the predicted neutral residence and ionization supply even when its accounting closes exactly.

## Running the independent audit

```bash
PYTHONPATH=src python -c 'from hallcyl.energy_audit import audit_device_output_directory; audit_device_output_directory("outputs/device_v5")'
```

This reads the completed `history.csv` and writes `energy_audit.json`. The report contains the input-history hash, final and maximum residuals, a stated normalization, the measured coupling defect and explicit limits on the claim.

### Shipped 0.4-microsecond reference run

The final 200-step reference in `sample_results/device_v5/` was independently audited after completion. It uses the finite winding pack, material core, closed current graph and 1.25 mm source quadrature.

| Audit quantity | Result |
|---|---:|
| Combined residual `R` | `8.707714423784397e-8 J` |
| Measured particle/face work defect | `8.707714423644636e-8 J` |
| Final unexplained difference | `1.3976043629695956e-18 J` |
| Maximum normalized unexplained remainder | `6.919723117970309e-15` |
| Coupling defect / terminal work | `0.0004314529`, or about `0.0431%` |
| Final electron-budget residual | `-4.607859233063394e-19 J` |
| Final compatible face-work residual | `1.8431436932253575e-18 J` |

These numbers demonstrate that the explicit energy transfers account for the run's measured numerical defect. They do not validate the approximation choices, establish long-time stability, or prove full electromagnetic/hardware energy conservation. The exact audited history has SHA-256 `d842595bb4aef75e4ebd923109e0bfc366ccad7a6f075f808cfc44754623a98f`.

The tests in `tests_device/test_energy_audit.py` construct a real one-step case with Xe and Xe+ crossing both radial and both axial boundaries. They call the open particle pusher, fluid current/energy operators and sputtering surface model with nonzero secondary emission. The measured balance closes to the particle/face work mismatch. Deliberately omitting anode ion internal energy or absorbed neutral heat produces the corresponding detectable error. These are numerical-accounting tests, not validation of the absorbing-wall physics or of an operating thruster.
