# Hall thruster simulator: user guide

This guide is for readers who are comfortable with a computer and basic physics, but who are not plasma
physicists. It explains what the simulator models, how to run it, what each setting does, and how to read
the results.

> **Read this first.** The simulator is a research framework, not a design tool. Its material, coil and
> plasma-transport properties are generic and uncalibrated, and the default runs cover only the first
> microseconds after start-up. Use it to explore trends, check that the numerics are working, and learn
> how a Hall thruster behaves. Don't quote its thrust or efficiency as predictions for real hardware.

---

## 1. What is a Hall thruster?

A Hall thruster is an electric rocket engine used on satellites. It makes thrust by throwing xenon ions
out of the back at about 10–20 km/s, roughly ten times faster than chemical rocket exhaust. The result is
very little thrust (millinewtons, the weight of a few paper clips), but the engine uses very little
propellant, so it can run for months.

The thruster is a ring-shaped channel (an *annulus*) between two ceramic walls:

```
            outer wall
   anode  ┌───────────────────────┐
   (+100 V)│  xenon gas  →  ions → │  →  exhaust (plume)
   gas in  │   e⁻ ← trapped e⁻ ←   │  ←  electrons from the cathode
           └───────────────────────┘
            inner wall
   z = 0 (anode)               z = L (exit)
```

1. **Gas in.** Neutral xenon atoms enter at the closed end, through the *anode* (the positive electrode).
2. **Electrons in.** A *cathode* outside the exit emits electrons. They are attracted toward the anode.
3. **Magnetic trap.** A coil and an iron core create a mostly *radial* magnetic field across the channel.
   Electrons are light, so the field forces them into tight spirals and they drift around the ring (the
   *Hall current*) instead of flowing straight to the anode. Ions are about 240,000 times heavier and
   are barely affected.
4. **Ionization.** The trapped, energetic electrons collide with xenon atoms and knock off an electron,
   making a positive ion (Xe⁺).
5. **Acceleration.** Because electrons cross the field only slowly, a strong *axial electric field*
   builds up. It accelerates the ions out of the exit. The outgoing ions push back on the thruster, and
   that push is the thrust.
6. **Neutralization.** Some cathode electrons join the exhaust, so the spacecraft does not charge up.

Key words used throughout:

| Term | Meaning |
|---|---|
| **Plasma** | Gas in which some atoms have lost electrons, so it contains free ions and electrons. It conducts electricity. |
| **Neutral** | An ordinary, un-ionized xenon atom. |
| **Quasineutral** | The ion and electron densities are almost equal everywhere, so the plasma has no large net charge. |
| **eV (electron-volt)** | An energy unit. As a temperature, 1 eV ≈ 11,600 K. Electrons in a thruster are typically at 5–50 eV. |
| **Discharge voltage** | The voltage between anode and cathode. It sets the maximum energy an ion can gain (100 V → at most 100 eV). |
| **Anode current** | The electrical current the power supply delivers. Voltage × current = input power. |
| **Thrust** | Force on the thruster, in newtons (N) or millinewtons (mN). |
| **Specific impulse (Isp)** | Fuel efficiency: thrust divided by the propellant weight flow, in seconds. Higher is better. |
| **Sheath** | A thin layer at a wall where the plasma's charge balance breaks down. It slows electrons and speeds up ions on their way into the wall. |
| **Anomalous transport** | Electrons cross the magnetic field faster than simple collision theory predicts. Nobody has a first-principles model for this, so codes use an adjustable factor. |

---

## 2. What the simulator calculates

The simulator models the full ring in three dimensions, using cylindrical coordinates: radius *r*, angle
*θ* around the ring, and axial distance *z* from the anode. The default channel has an inner radius of
30 mm, an outer radius of 50 mm and a length of 30 mm. It is cut into a grid of cells:
*nr* × *nθ* × *nz*.

Time advances in small steps, typically 2 nanoseconds. Each step updates these coupled pieces:

| Component | How it is modelled | Plain-language description |
|---|---|---|
| **Xenon atoms and ions** | Kinetic *macro-particles* | Each computer particle stands for many real atoms (about 10⁹). Particles move under electric and magnetic forces, hit walls, and leave through the exit or the anode. |
| **Ionization and excitation** | Collision rates from tabulated cross sections | Electrons turn atoms into ions, or excite them so they glow. Each event takes energy from the electrons. |
| **Charge exchange (CEX)** | Monte-Carlo pairing of ions with atoms | A fast ion grabs an electron from a slow atom. The result is a fast atom and a slow ion. |
| **Electrons** | A fluid (density, temperature, current), not particles | Electrons are too light and fast to track one by one. The code solves for the electric potential that makes the current flow continuously, using the magnetized conductivity, which differs strongly along and across the field. |
| **Electron energy** | Heat equation with sources and losses | Electrons are heated by the electric field and cooled by ionization, excitation, walls and the electrodes. |
| **Wall sheaths** | Floating-wall model | Sets how much electron energy and current the ceramic walls absorb (see `wall_sheath_current`). |
| **Magnetic field** | Magnetostatics: coil, nonlinear iron core and plasma currents | Recomputed every few steps (`magnetic_refresh_every`). |
| **Walls** | Heat conduction and sputter erosion | Ion impacts heat the walls and slowly wear them away (erosion depth is reported). |
| **Hardware** | Gas feed and plenum, power supply with limits, cathode, coil circuit and coil heating | Lumped models that make the run behave like a connected system. |

The code keeps an **energy, mass and momentum ledger** for every step, and it reports any imbalance
(*residuals*) instead of hiding it. A small residual means the bookkeeping is consistent; it does not
mean the physics is right.

### Acceptance gates

Every electron solve is checked independently: does current flow continuously in every cell, and do the
anode and cathode currents balance? A failed check stops the run with an error instead of producing a
quietly wrong number. **An error message is the simulator working as intended.** It usually means the
time step is too large or an input is outside the model's range.

---

## 3. Installing and starting

You need Python 3.11 or newer.

```bash
python -m pip install -e ".[plots]"
python -m hallcyl gui --open          # opens the GUI at http://127.0.0.1:8770
```

The GUI only accepts connections from your own computer. To use another port, add `--port 8780`. Stop the
server with Ctrl-C in its terminal.

---

## 4. The GUI

The page has three tabs.

### 4.1 Device run (the main simulator)

This tab runs the full coupled thruster model.

1. Edit the settings (section 5 explains each one). Leave a field alone to keep its default.
2. Press **Run**. The run happens in the background, and a progress counter shows the step number.
3. When it finishes, the results appear below.

The GUI limits runs to at most 4096 cells and 2000 steps, and at most 512 particles per cell. Larger runs
need the command line (section 6). On a laptop, a 16-step run on the default grid takes about 15–60 s, and
the 200-step default takes several minutes.

**Other inputs (JSON overrides).** This box accepts the same settings as JSON text, for example
`{"anomalous_collision_fraction": 0.03}`. It only accepts the settings listed in section 5.

#### Results panel

| Display | What it means |
|---|---|
| **Final anode current (A)** | The discharge current at the last step. |
| **T_e range (final)** | The lowest and highest electron temperature in the channel, in eV. |
| **Thrust (momentum balance, 2nd-half mean)** | Thrust averaged over the second half of the run. It is computed from the momentum carried out by ions and neutrals, the change of momentum stored in the channel, and the electron pressure at the exit. The first half is left out because it is the start-up transient. |
| **Specific impulse** | Thrust ÷ (gas mass flow × g₀), in seconds. |
| **Thrust/power (mN/kW)** | How much thrust each kilowatt buys. Real thrusters reach about 50–70 mN/kW. |
| **Relative atom-balance residual** | Bookkeeping check: atoms in − atoms out − change in atoms stored. It should be tiny (about 1e-15). |
| **Particle/face-work defect (J)** | The difference between the energy given to ions as particles and as seen by the electron solver. It is a known approximation and is reported, not corrected. |
| **Thrust components** | Thrust split into exhaust ions, exhaust neutrals, channel momentum change and exit electron pressure. |
| **History chart** | Any recorded quantity plotted against time. Pick it from the menu (see the list below). |
| **Forces, reactions and plume** | The axial force budget: magnetic (J×B) force, electric force on ions and electrons, pressure and drag. It also shows a far-field plume estimate: where exhausted ions would go if they flew straight. This is not a simulated plume. |
| **Maps** | Final potential, electron temperature and ion density. Each is shown as an r–z cut (anode on the left, inner wall at the bottom) and as an r–θ ring at mid-channel. |

Useful history quantities:

| Name | Meaning |
|---|---|
| `anode_current_A`, `terminal_power_W` | Discharge current and electrical power. |
| `neutral_atoms`, `ion_atoms`, `ionized_atoms` | How much xenon is in the channel, and how much has been ionized. |
| `electron_temperature_min_eV` / `_max_eV` | Electron temperature range. |
| `magnetic_B_rms_T` | Typical magnetic field strength, in tesla (0.01–0.03 T is typical). |
| `wall_temperature_max_K`, `wall_recession_max_m` | Wall heating and erosion. |
| `thrust_step_N`, `thrust_running_mean_N` | Thrust per step and its running average. |
| `specific_impulse_running_s` | Specific impulse over time: impulse delivered since the start ÷ (propellant injected so far × g₀). It is 0 at step 0 and includes the start-up transient, so it differs from the second-half value in the results tiles. |
| `force_*_z_N` | The axial force budget terms. |
| `*_residual*` | Bookkeeping checks; they should be near zero. |

Each run is saved under `results/gui_runs/<date-time-id>/`. A finished run can be reopened from its
address (`#job=<id>`).

### 4.2 Current lab

This tab solves only the electron-current problem: one solve, no time stepping and no particles. It is
fast and lets you see how the numerical method behaves.

- **State.** `frozen_device` is a plasma state saved from a device run. The other options are
  *manufactured* problems with a known exact answer, so you can measure the error directly:
  - `unmagnetized`: no magnetic field;
  - `radial`: a purely radial field, like a real thruster;
  - `tilted`, `tilted_variable_pressure`, `tilted_insulating_wall`: harder cases where the field is
    tilted relative to the grid.
- **Grid.** Number of cells (nr × nθ × nz). Finer grids are more accurate and slower.
- **Reconstructions.** Different numerical methods for computing the electron current from the potential
  (see `electron_current_reconstruction` below). Tick several to compare them side by side.
- **Slice / Map.** Choose which cut and which quantity to display: potential, current density, or electric
  work. On manufactured states you can also show the error against the exact answer.

The results table shows anode current, error measures, the largest *Hall parameter* (how strongly the
electrons are magnetized), and whether each solve passed its acceptance gates.

### 4.3 Convergence study

This tab browses saved grid-refinement studies from `scripts/study_boundaries_v7.py`. Pick a case and a
metric to see how the error shrinks as the grid is refined. A method that converges shows a steady
downward slope.

---

## 5. Settings reference (Device run)

Defaults are shown in brackets.

### Grid and time

| Setting | What it does | Guidance |
|---|---|---|
| `nr` [3], `ntheta` [8], `nz` [8] | Cells across the channel, around the ring, and along the axis. | More cells give more detail but slower runs, and they need a smaller time step. `ntheta` must be at least 3. |
| `steps` [200] | Number of time steps. | Run time is `steps × dt_s`. 200 × 2 ns = 0.4 µs, far shorter than the roughly 100 µs a real thruster needs to settle. Default runs show start-up behaviour only. |
| `dt_s` [2e-9] | Time step, in seconds. | Smaller is more accurate and more stable, but slower. If a run stops with "reduce timestep" or "Electron energy would be negative", halve this. It must not exceed `wall_sheath_averaging_time_s`. |
| `seed` [197] | Random-number seed. | The same seed gives the same result. Change it to see how much results vary from statistical noise alone. |

### Operating point

| Setting | What it does | Guidance |
|---|---|---|
| `discharge_voltage_V` [100] | Voltage between anode and cathode. | Higher voltage gives faster ions (higher Isp) and more power. Real thrusters run at 200–800 V. The power supply also has current and power limits (30 A, 3000 W, CLI only). |
| `coil_initial_current_A` [2.0] | Starting current in the magnet coil (maximum 5 A). | More coil current gives a stronger magnetic field and better-trapped electrons, so usually a lower discharge current. Too strong a field can make the plasma unstable in real devices. |
| `anomalous_collision_fraction` [0.02] | The adjustable "anomalous transport" factor: how easily electrons cross the magnetic field, beyond ordinary collisions. | **This is the most influential uncertain parameter.** Larger values let more electron current through: more current and power, and usually lower efficiency. Real codes calibrate it against experiments; here it is not calibrated. |

### Particles and statistics

| Setting | What it does | Guidance |
|---|---|---|
| `ion_particles_per_cell` [64], `neutral_particles_per_cell` [128] | Number of computer particles per cell at the start. | More particles give less statistical noise and slower runs. Noise falls roughly as 1/√(particles). |
| `cex_every` [5] | Run the charge-exchange collision step every N steps. | 1 is most accurate; larger values are faster. |

### Electrons

| Setting | What it does | Guidance |
|---|---|---|
| `electron_current_reconstruction` [legacy] | Numerical method for the electron current. | `legacy` is the original method. `boundary_constrained` handles walls better. `compatible_corner` (new) conserves energy exactly and is more accurate when the field is tilted relative to the grid. It is slower. |
| `electron_anode_conduction`, `electron_cathode_conduction` [fixed_temperature] | How electron heat behaves at each electrode. | `fixed_temperature` holds the electrode-side electron temperature fixed, and heat can conduct in or out. `zero_flux` blocks conductive heat flow (an insulating limit). |
| `electron_anode_inflow_temperature_eV`, `electron_cathode_inflow_temperature_eV` [2.0] | Temperature of electrons entering from each electrode. | Cathode electrons typically enter at a few eV. |
| `wall_sheath_current` [bohm] | How the ceramic walls take up current and electron energy. | `bohm` (default) is the classical textbook sheath and the most robust. `time_averaged` uses the ion flux actually hitting the walls, averaged over `wall_sheath_averaging_time_s`. It is only meaningful for long runs with many wall hits; the run metadata reports `wall_sheath_average_resolved`. `per_step` reproduces the old v0.7 behaviour, which is noisy and depends on the time step. |
| `wall_sheath_averaging_time_s` [1e-6] | Averaging time for `time_averaged` (otherwise unused). | Must be at least `dt_s`. |
| `particle_field_basis` [cylindrical] | How particles read the electric and magnetic fields from the grid. | `cylindrical` (default) is exact for ring-symmetric fields. `cartesian_v7` reproduces the old v0.7 method, which wrongly pushes particles sideways on coarse rings. |

### Update intervals

| Setting | What it does | Guidance |
|---|---|---|
| `magnetic_refresh_every` [20] | Recompute the magnetic field every N steps. | The field changes slowly, so large values are fine. |
| `thermal_update_every` [20] | Update wall temperatures every N steps. | Walls heat slowly, so large values are fine. |

More settings are available on the command line: geometry, gas flow (default 5 mg/s), coil and core
design, wall materials and the solver options. They are listed with defaults in `DeviceConfig` in
`src/hallcyl/device.py` and in the example files in `configs_device/`.

---

## 6. Command-line runs

The command line has no size limits and writes the full output:

```bash
python -m hallcyl device-run --config configs_device/quick_device.json --output results/my_first_run --progress
```

- `--config` is a JSON file of settings, starting from the examples in `configs_device/`. Any setting not
  in the file keeps its default.
- `--output` must be a new directory.
- `--progress` prints one line per 10% of the run.
- Optional solver flags: `--current-solver direct|gmres|cnn`, `--current-preconditioner ...` and
  `--current-reconstruction ...`.

The output directory contains:

| File | Contents |
|---|---|
| `metadata.json` | Settings used, totals, maxima, thrust breakdown, solver statistics and the list of model approximations. |
| `history.csv` | One row per step with every history quantity. Opens in a spreadsheet. |
| `result.npz` | Final 3-D fields and particles (NumPy format). |
| `current_solver_trace.json` | Details of every electron solve. |

Example configs:

| File | Use |
|---|---|
| `quick_device.json` | A tiny, fast run (2×4×4 cells, 24 steps) to check that everything works. |
| `boundary_current_v7.json` | The standard 16-step reference run. |
| `compatible_current_v8.json` | The same run with the `compatible_corner` electron method. |
| `device_reference.json` | The full default configuration: 3×8×8 cells, 200 steps. |

---

## 7. How to experiment sensibly

- **Change one thing at a time** and compare against a baseline run with the same seed.
- **Check the noise first.** Repeat a run with two or three different seeds. A difference smaller than
  the seed-to-seed spread means nothing.
- **Check convergence.** Halve `dt_s`, or double the grid or the particle count. If the answer changes a
  lot, the run was not resolved.
- **Expect start-up transients.** Short runs are dominated by the initial conditions. For example, thrust
  in the first microsecond reflects the initial plasma, not a steady operating point.
- **Trends are more trustworthy than absolute values.** "More coil current lowers the discharge current"
  is a reasonable thing to explore. "This thruster makes 9.2 mN" is not a validated statement.

Typical things to try:

| Experiment | What to vary | What to watch |
|---|---|---|
| Magnetic trapping | `coil_initial_current_A` 1 → 4 A | `anode_current_A`, `magnetic_B_rms_T`, thrust/power |
| Voltage | `discharge_voltage_V` 100 → 300 V | Isp, `terminal_power_W`, the potential map |
| Anomalous transport sensitivity | `anomalous_collision_fraction` 0.01 → 0.05 | Current, power, electron temperature |
| Numerical method | `electron_current_reconstruction` | Same run with different methods; differences show numerical error |
| Statistical noise | `seed`, `ion_particles_per_cell` | Spread of thrust and current |

---

## 8. Troubleshooting

| Message | Meaning and fix |
|---|---|
| `Electron energy would be negative in cell ...` | Energy losses in one cell exceeded its stored energy within one step, usually where the plasma is very thin. Reduce `dt_s`. |
| `Rejected by acceptance gates` | The electron solve did not meet its accuracy checks. Reduce `dt_s` or change the grid. |
| `... must be of type int / float`, `... must be positive` | An input has the wrong type or range. Fix the value. |
| `wall_sheath_averaging_time_s must be at least dt_s` | Your time step is longer than the sheath averaging time. Use a smaller `dt_s`. |
| `Not settable from the GUI (use the CLI)` | That setting is only available through a config file on the command line. |
| `GUI device runs are limited to ...` | The run is too large for the GUI. Use the command line. |
| `CEX probability exceeds resolution limit` | Too many charge-exchange collisions per collision step. Reduce `dt_s` or `cex_every` (the collision interval is `cex_every × dt_s`). |
| `Electron temperature exceeds packaged reaction-data range` | Electrons above 100 eV are outside the collision data. The operating point is outside the model's range. |

---

## 9. Where to learn more

- `README.md` summarizes the features and the evidence for each one.
- `CHANGELOG_V8.md` lists every change, with measured results and known limitations.
- `docs/COMPATIBLE_CURRENT_V8.md` covers the energy-conserving electron method.
- `docs/FINAL_BOUNDARY_HANDOFF_V7.md` and `docs/README_V7.md` describe the scientific state and the
  remaining approximations.
- An introductory textbook treatment of Hall thrusters is Goebel and Katz, *Fundamentals of Electric
  Propulsion: Ion and Hall Thrusters* (JPL Space Science and Technology Series), which is freely
  available online from JPL.
