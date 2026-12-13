# Kinetic xenon model and integration contract, version 5

## What this component adds

`src/hallcyl/xenon.py` supplies kinetic neutral xenon and singly charged xenon ions for the open, full-circumference cylindrical hybrid branch. Both species move in three spatial dimensions. Their positions are stored as `(r, theta, z)` and their physical velocity components as `(v_r, v_theta, v_z)`. There is no Cartesian particle state or Cartesian mesh. Electron density, temperature, current, and energy are supplied by the separate electron-fluid component.

The implemented capabilities are weighted particle moments; ion acceleration by the supplied electric and magnetic fields; exact native force-free trajectories within a split mover; first-hit absorption at the inner wall, outer wall, anode plane, and exhaust plane; trajectory-derived ion face currents; electron-impact ionization with an explicit energy budget; resonant charge exchange; and a conservative equal-weight heavy-particle elastic-scattering primitive. These capabilities make a coupled device calculation possible. They do not establish a validated Hall-thruster discharge, cathode, plume, or wall material model.

## Particle and grid representation

`XenonParticles(position_rtheta_z, velocity_rtheta_z_m_s, weights_atoms, charge_state)` validates finite arrays of shapes `(N, 3)`, `(N, 3)`, `(N,)`, and `(N,)`. A positive macro weight is the number of physical xenon atoms represented. `charge_state` is zero for Xe or one for Xe+. Unsupported ion charge states fail explicitly. Both states use the existing xenon atomic mass; electron mass and ionization recoil are neglected in the heavy-particle dynamics.

The class offers `empty`, `copy`, `subset`, `concatenate`, and `from_injection`. `from_injection` converts the existing native neutral-injection sampler's result into neutral particles. `atoms`, `heavy_mass_kg`, `charge_C`, `kinetic_energy_J`, and `ionization_energy_J` expose extensive budgets. `momentum_reference_basis_kg_m_s` expresses total physical momentum in the fixed orthonormal basis at theta zero solely to audit conservation; it does not change particle coordinates.

`moments(mesh)` deposits by nearest grid point, which here means the containing finite-volume cell. It divides by the cylindrical volume rather than a Cartesian volume. Theta is periodic over the complete circumference; radial and axial coordinates are bounded. Exact boundary endpoints use the containing interior cell convention until their explicit removal. The returned arrays are:

| Key | Shape | Meaning |
| --- | --- | --- |
| `n_neutral_m3`, `n_ion_m3` | `mesh.shape` | Physical number densities |
| `neutral_atoms_cells`, `ion_atoms_cells` | `mesh.shape` | Weighted particle counts |
| `ion_current_A_m2` | `mesh.shape + (3,)` | Instantaneous ion charge-velocity moment in the cell's physical cylindrical basis |
| `kinetic_energy_J_cells` | `mesh.shape` | Total heavy-particle kinetic energy per cell |
| `neutral_kinetic_energy_J_cells`, `ion_kinetic_energy_J_cells` | `mesh.shape` | Species kinetic energies per cell |
| `ionization_energy_J_cells` | `mesh.shape` | Ionization energy carried by Xe+ |

The moment function does not add a density floor, neutral background, smoothing, or particle source. A density floor used to condition an electron equation must remain distinguishable from this measured particle inventory. Vector deposition and field gathering rotate physical vector components between the particle angle and the cell-center angle. Treating vector components at different angles as components in one common basis would produce an avoidable error.

## Mover, first-hit boundaries, and conservative ion current

The entry point is:

```python
survivors, boundary_events, diagnostics = push_open(
    particles, mesh, electric_rtheta_z_V_m, magnetic_rtheta_z_T,
    dt_s, max_cell_crossing=0.5,
)
```

The cell field arrays have shape `mesh.shape + (3,)` and physical cylindrical components. The algorithm applies a Boris half step, an exact native force-free drift, and another Boris half step using the endpoint fields. For initial radius `r`, velocity components `vr, vt`, and flight duration `tau`, the drift is

\[
r' = \sqrt{(r+v_r\tau)^2+(v_\theta\tau)^2},\qquad
\Delta\theta=\operatorname{atan2}(v_\theta\tau,r+v_r\tau),\qquad
z'=z+v_z\tau.
\]

The velocity basis is advanced consistently, preserving physical speed and axial angular momentum during the drift. Radial boundary times come from the quadratic trajectory; an orbit that passes into the central hole is therefore detected even if an eventual endpoint could lie in the annulus again. Axial times are linear. For a split orbit that reaches a surface, a bounded root solve shortens the force impulse and drift to its first-hit time. A constant axial electric-field test checks both the accelerated hit time and the impact energy against the analytic solution.

The four heavy-particle boundaries absorb. Nothing wraps in `z`, reflects off a radial wall, or returns from the exhaust implicitly. The native event object contains the index in the input particle batch, boundary code, time within the step, impact position and velocity, represented atoms, charge state, weighted impact kinetic energy, weighted ionization energy, and incidence cosine. Codes zero through three mean `inner_wall`, `outer_wall`, `anode`, and `exhaust`. `boundary_events.summary()` supplies count, mass, charge, energy, and axial-momentum budgets for each boundary. A downstream wall model can use these actual impact events to compute heating, recombination, recycling, and erosion. It must not charge ionization energy to a wall twice.

The transit guard requires the nominal half-kicked orbit to cross no more than the requested fraction of a cell in each coordinate estimate. An unresolved step raises an error rather than silently clipping a trajectory. This is a useful motion guard, not a complete accuracy guarantee for strong, rapidly varying fields. Spatial and temporal refinement are still required.

### Face-current contract

`ion_current_A_m2` is a diagnostic instantaneous moment. The current used for exact finite-volume ion continuity is derived from actual crossings of the NGP cell faces by the accepted drift. The routine enumerates radial quadratic roots, azimuthal ray crossings, and axial plane crossings, including the exterior absorption event. For an angular face separated from the starting angle by `delta`, its possible crossing time is

\[
t = \frac{r\sin\delta}{v_\theta\cos\delta-v_r\sin\delta}.
\]

The accepted time interval and direction disambiguate the root. Simultaneous corner crossings use deterministic radial, angular, then axial ordering. Their intermediate zero-duration cell changes cancel in the continuity identity.

The diagnostics return **charge transferred during the step**, in coulombs, oriented in the positive coordinate directions:

| Key | Shape | Face convention |
| --- | --- | --- |
| `charge_transfer_r_C` | `(nr + 1, ntheta, nz)` | Entry `i` lies on radial edge `i`; entry zero and the last entry are physical boundaries |
| `charge_transfer_theta_C` | `(nr, ntheta, nz)` | Entry `j` is the interface from angular cell `j` to `j+1`, with periodic wrap |
| `charge_transfer_z_C` | `(nr, ntheta, nz + 1)` | Entry `k` lies on axial edge `k`; entry zero is the anode and the last entry is the exhaust |

Divide by `dt_s` to obtain integrated face currents in amperes, and by the corresponding physical face area as well if a current density is required. With these exact indexing conventions, before reaction and injection sources,

```python
divergence_C = (
    Qr[1:] - Qr[:-1]
    + Qtheta - np.roll(Qtheta, 1, axis=1)
    + Qz[:, :, 1:] - Qz[:, :, :-1]
)
continuity_residual_C = Qion_after - Qion_before + divergence_C
```

is zero to floating-point accumulation error. `continuity_residual_C_cells` and `max_continuity_residual_C` report this check. Ionization adds its explicit positive ion source after this identity; externally injected charged particles require their own injection face current. Current from moving neutral xenon is zero.

`field_work_J` is the measured change in all particles' kinetic energy, including particles that reach a boundary. `field_work_J_cells` assigns each particle's work to its initial cell. The latter is a low-order spatial assignment. The following extensive particle identity is checked:

\[
K_\mathrm{survivors}+K_\mathrm{boundary}-K_\mathrm{initial}-W_\mathrm{particle}=0.
\]

This identity alone does not establish that the hybrid field solver's electrical work is the exact negative of particle work. That additional work-conjugate coupling must be checked at the integrated driver level. The v4 Maxwell reference's independent electromagnetic energy audit must not be attributed automatically to this different hybrid mover.

## Reaction data, coordinate conversion, and source provenance

The runtime tables are stored in `src/hallcyl/data/xenon_rates.json`. Raw upstream numeric tables, their upstream blob hashes, the source commit, the complete upstream MIT license, and provenance notes are in `data/xenon*`. The complete license notice is also embedded in the runtime JSON so a wheel contains the required notice.

The numeric rate tables are copied from **UM-PEPL/HallThruster.jl**, pinned to commit `417dba4b3b033c8386cd190d8760b203dfaa8a49`, retrieved on December 12, 2026. They are actual upstream rate tables; they are not synthetic coefficients fitted for this demonstration. This implementation does not execute Julia or copy the upstream Julia collision implementation.

| Process | Original table coordinate | API temperature range | Provenance limitation |
| --- | --- | --- | --- |
| Xe to Xe+ ionization | Mean electron energy, 0.03878–499.5 eV | 0–333 eV | Upstream collection attributes Xe ionization and elastic data to Dragnea et al., 2020 |
| Electron-neutral elastic momentum transfer | Mean electron energy, 0–150 eV | 0–100 eV | Same upstream collection attribution |
| Effective xenon excitation | Mean electron energy, 1–150 eV | 0–100 eV | Upstream Xe table and 8.32 eV effective threshold exist, but the citation file does not separately identify the original Xe excitation measurements |

The independent variable matters: upstream source explicitly evaluates the rate coefficient at `3/2 * Tev`. `XenonRates.rate(name, temperature_eV)` therefore uses **mean energy `1.5 * temperature_eV`**, rather than treating the tabulated abscissa as temperature. The conversion assumes a Maxwellian electron distribution. Piecewise-linear interpolation is performed in the original mean-energy coordinate. A declared zero-energy/zero-rate anchor is added where the first tabulated energy is positive. No high-energy extrapolation is allowed. Negative or nonfinite temperatures also fail explicitly. `XenonRates.evaluate(Te_eV)` evaluates all three processes, so its common range is **0–100 eV**.

Its keys are `ionization_m3_s`, `electron_neutral_m3_s`, `excitation_m3_s`, `ionization_energy_eV`, and `excitation_energy_eV`. The ionization threshold is **12.1298437 eV**, from NIST. Rates are not set to zero whenever the mean electron energy is below that threshold: a Maxwellian has an energetic tail. Conversely, these tables cannot represent an arbitrary non-Maxwellian distribution, anisotropic tail, beam, or state-resolved metastable population.

Primary source links:

- [HallThruster.jl ionization table at the pinned commit](https://github.com/UM-PEPL/HallThruster.jl/blob/417dba4b3b033c8386cd190d8760b203dfaa8a49/reactions/ionization_Xe_Xe%2B.dat).
- [HallThruster.jl electron-neutral elastic table](https://github.com/UM-PEPL/HallThruster.jl/blob/417dba4b3b033c8386cd190d8760b203dfaa8a49/reactions/elastic_Xe.dat).
- [HallThruster.jl excitation table](https://github.com/UM-PEPL/HallThruster.jl/blob/417dba4b3b033c8386cd190d8760b203dfaa8a49/reactions/excitation_Xe.dat).
- [Upstream reaction citations](https://github.com/UM-PEPL/HallThruster.jl/blob/417dba4b3b033c8386cd190d8760b203dfaa8a49/reactions/CITATIONS.md) and [upstream MIT license](https://github.com/UM-PEPL/HallThruster.jl/blob/417dba4b3b033c8386cd190d8760b203dfaa8a49/LICENSE.md).
- [Upstream mean-energy table loader](https://github.com/UM-PEPL/HallThruster.jl/blob/417dba4b3b033c8386cd190d8760b203dfaa8a49/src/collisions/reactions.jl) and [temperature-to-mean-energy evaluation](https://github.com/UM-PEPL/HallThruster.jl/blob/417dba4b3b033c8386cd190d8760b203dfaa8a49/src/collisions/collision_frequencies.jl).
- [HallThruster.jl description of new-propellant collision tables and Maxwellian averaging](https://um-pepl.github.io/HallThruster.jl/dev/howto/new_propellant/).
- [NIST xenon elemental and ionization-energy data](https://physics.nist.gov/cgi-bin/Elements/elInfo.pl?element=54).
- [Dragnea et al., DOI 10.2514/1.B37499](https://doi.org/10.2514/1.B37499), as cited by the upstream data collection.

These source checks verify the imported numbers, their table coordinate, and their declared provenance. They do not supply an experimental uncertainty band or establish independent experimental validation of the excitation table.

## Ionization and its coupled energy source

```python
particles_after, ledger = ionize(
    particles, mesh, electron_density_m3, temperature_eV, dt_s, rng,
    available_electron_energy_J_cells,
    rates=XenonRates(), max_probability=0.2,
    target_ion_weight_atoms=None,  # Optional positive scalar or cell array
)
```

For a neutral in a cell, the physical reaction probability is `1 - exp(-ne * k_ion * dt)`. By default, whole macro particles are converted stochastically, using the supplied reproducible NumPy generator. Candidate events are shuffled to avoid systematic preference for earlier particle indices when a cell is energy limited. If a candidate would consume more than the provided local electron-energy budget, the event is rejected and counted. Neither temperature nor energy is silently clipped. The caller should provide only the energy available above any protected electron-energy floor. A maximum reaction-probability guard requires time refinement.

### Partial-weight ion creation for disparate neutral and ion densities

When the neutral density is much larger than the ion density, one neutral macroparticle can represent far more atoms than an existing ion macroparticle. Converting its entire weight at once can create a large numerical pulse of wall current and heat flux. The optional `target_ion_weight_atoms` limits the weight of an individual newly created ion without reducing the expected physical ionization rate.

For an original neutral weight `W`, define `w = min(W, target)`. The event probability is

\[
P_\mathrm{event} = \frac{W}{w}\left[1-\exp(-n_e k_\mathrm{ion}\Delta t)\right].
\]

An accepted event retains a neutral of weight `W-w` and adds an ion of weight `w`, both at the original position and physical velocity. If `w=W`, the original particle is converted directly. The ion/electron number source and ionization-energy cost use **w**. Before energy-budget rejection, the expected converted count is exactly `w * P_event = W * P_physical`. Thus reducing the emitted ion's weight changes the sampling variance, while preserving the one-step physical expectation. The count variance for one original neutral is `w**2 * P_event * (1-P_event)`.

The target can be a positive finite scalar or a positive finite array of shape `mesh.shape`. The scaled event probability must stay below `max_probability`; the function raises before modifying the input when that resolution condition fails. It does not clip the probability. Each original neutral can have at most one partial conversion event per substep, so a very small target may require a smaller timestep. The supplied energy budget remains an independent acceptance condition. Energy-limited rejection intentionally reduces the unconstrained reaction expectation and remains reported as a rejection count. Repeated splitting can increase the macro-particle count, and conservative merging is not part of this function.

The ledger distinguishes `max_physical_probability` from `max_event_probability` and reports `max_neutral_to_event_weight_ratio`, `partial_weight_macro_events`, `target_ion_weight_policy`, and `atom_residual`. `max_probability` reports the larger of the cellwise physical probability and the actual neutral proposal probability. All target cells must contain valid positive weights, even if a particular cell has no neutral at that instant.

An accepted event representing `w` atoms creates `w` ions and `w` electrons. The ion's heavy velocity is unchanged. The electron fluid loses `w * e * 12.1298437` joules; exactly the same energy is added to the represented ions' ionization/internal-energy inventory. The newly created electron population increases the electron heat capacity, so the integrated electron solver must account for the changed electron count. This model does not assign an extra arbitrary temperature or thermal energy to newborn electrons.

The main source arrays are `electron_source_atoms_cells`, `ion_source_atoms_cells`, `electron_energy_loss_J_cells`, and `ionization_energy_gain_J_cells`. Additional counts record accepted, proposed, and energy-rejected macro events; `net_created_charge_C` checks the paired ion/electron source, and `heavy_kinetic_change_J` checks the unchanged heavy kinetic energy. A quasi-neutral electron model can obtain the new electron density from the new ion density instead of adding the same source a second time.

Excitation is supplied as a rate and effective threshold for the electron-fluid loss model; this module does not create excited xenon macroparticles or transport line radiation. The fluid integrator must state whether excitation energy leaves as radiation or enters a tracked reservoir. Electron-neutral elastic scattering is supplied as a transport rate; a thermal-transfer approximation requires a separate explicit closure using the actual electron and heavy temperatures.

## Resonant charge exchange and elastic scattering

`charge_exchange_cross_section(g, outside='error')` implements the logarithmic Xe+/Xe resonant charge-exchange fit used in the primary Hall-thruster plume study by Allis, Gascon, Cappelli, and Fernandez:

\[
\sigma_\mathrm{CEX} = [87.3-13.6\log_{10}(E_\mathrm{lab}/\mathrm{eV})]\,10^{-20}\ \mathrm{m^2},\qquad
E_\mathrm{lab}=\tfrac12 m_\mathrm{Xe}g^2.
\]

This energy is the incident energy in the neutral-rest frame, not the reduced-mass center-of-mass energy. The configured validity interval is 1–300 eV. Positive relative speed outside this range raises an error by default. An explicit `outside='endpoint'` sensitivity policy continues the endpoint cross section and reports the affected queries; it must not be described as measured extrapolation. At exactly zero relative speed the collision rate is zero. The function returns both the cross section and an out-of-range flag.

The coefficient source is [Allis et al., “Charge Exchange in a Hall Thruster Plume,” IEPC-2005-057, equation 12](https://sppl.stanford.edu/wp-content/uploads/2020/11/AllisCharge.pdf). That paper attributes the underlying measurements to [Miller et al., DOI 10.1063/1.1426246](https://doi.org/10.1063/1.1426246). The present work checked the accessible Allis primary paper, rather than claiming to have reprocessed the original measured cross sections. A separate primary Hall-thruster modeling paper gives the same numerical coefficients with square-angstrom units: [AIAA-2008-4647, equation 14](https://pepl.engin.umich.edu/wp-content/uploads/pdf/AIAA-2008-4647.pdf).

`exchange_pair(particles, first, second)` exchanges the charge labels of an ion and neutral without changing physical velocities. This is zero-angle resonant charge exchange. For unequal macro weights, only equal weighted portions exchange charge and the remainder is retained as another particle. Atoms, ion charge, physical momentum, kinetic energy, and ionization energy are conserved. Particle positions remain at their original locations. The caller must choose partners in the same cell so this operation also preserves the local NGP charge inventory.

`charge_exchange(particles, mesh, dt_s, rng, outside='endpoint', max_probability=0.2)` supplies a local, rare-event MCC driver. Each original ion samples a neutral by neutral weight in its cell. The optical depth is scaled for unequal collided weights; accepted partners are reserved for this substep. This is a first-order low-probability algorithm, not a complete no-time-counter DSMC method. The probability guard fails for unresolved reaction time or macro-weight ratios. Its ledger includes events, exchanged atoms, range-extension queries, maximum probability, and heavy atom, charge, kinetic-energy, and physical-momentum residuals. Repeated splitting can grow the particle count; conservative merging is not implemented here.

`elastic_scatter_pair(particles, first, second, unit_relative_direction)` is a conservative equal-weight/equal-mass two-body scattering primitive. The supplied final relative direction is expressed in the first particle's local orthonormal basis. It conserves weighted physical momentum and kinetic energy, including when the particles sit at different angles. It requires a caller-supplied collision selection and angular-scattering model. **No physical Xe/Xe heavy elastic cross section or differential angular model is invented or enabled by this primitive.** Unequal-weight elastic pairs fail explicitly.

## Verification and remaining approximations

The focused test module is `tests_device/test_xenon.py`. Run it from the project directory with:

```bash
PYTHONPATH=src python -m unittest discover -s tests_device -p test_xenon.py -v
```

The 19 tests exercise weighted cylindrical moments, an empty batch, constant-field axial acceleration, force limited to accelerated boundary-hit residence time, all four absorbing boundaries, exact surface starts with incoming/outgoing directions distinguished, full-circumference periodic crossings, a random ensemble's cell-by-cell charge continuity, the transit guard, exact table checkpoints and mean-energy semantics, fail-closed extrapolation, affordable ionization and paired energy/charge sources, zero-density ionization, unequal-weight charge-exchange conservation, cross-section units/range/zero-speed behavior, the stochastic CEX wrapper and probability guard, and physical momentum/energy conservation in elastic scattering. Four additional partial-ionization checks cover per-event conservation, scalar and cell targets including the full-weight limit, the expected converted physical count over 5,000 neutral representatives with a reproducible random seed, and explicit rejection of unaffordable events or oversized scaled probabilities. Test methods combine some of these checks.

The remaining model restrictions should guide subsequent work:

1. The electrons are a supplied fluid. The Maxwellian rate assumption cannot capture a resolved electron energy distribution or kinetic electron wall losses.
2. Only ground-state Xe and Xe+ are explicit heavy species. Xe2+, excited-state kinetics, metastables, recombination in the volume, radiation transport, and chemical impurity reactions are absent.
3. NGP deposition/gather is low order and can be noisy. Exact local charge accounting does not remove particle sampling error or establish spatial convergence.
4. The heavy mover uses a field-frozen split step. First-hit time is exact for that accepted split orbit, not for the unknown continuous orbit through arbitrarily varying fields. The electrical-work coupling still requires an integrated audit and refinement.
5. Heavy surfaces absorb at first hit. Material-dependent reflection, sputter-product tracking, neutral accommodation, sheath acceleration, and reinjection require the separate boundary/wall model and its data.
6. CEX uses the stated logarithmic fit, a declared range policy, zero-angle charge exchange, and a first-order rare-event pairing algorithm. Angle-resolved scattering and a production DSMC implementation remain upgrades.
7. A conservative heavy elastic collision primitive is present, but a sourced physical heavy elastic cross section and angular model are still needed before enabling that process statistically.
8. Particle ionization can become macro-weight limited when a cell cannot afford an event. The optional partial-weight conversion reduces individual ion weights with an unbiased unconstrained physical count, but introduces a scaled-probability timestep bound and can grow the particle inventory. Rejected-event counts must still be monitored; temperature is not clipped to conceal a deficit.
9. These checks verify component identities and limiting cases. They do not replace measured discharge, thrust, ion-energy, plume, and wall-erosion comparisons for a specified thruster.
