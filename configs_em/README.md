# Current-driven native electromagnetic reference

`current_feedback.json` defines a small full-Maxwell, moving-electron and
reciprocal winding-port verification problem. `quick_feedback.json` runs four
steps with the same default physical setup. No physical Hall operating point
is inferred from these examples.

The field mesh uses native `(r, theta, z)` over the full circumference. It stores
edge electric voltages in volts, magnetic face fluxes in webers, and nodal
charge in coulombs. The supplied currents are transferred edge charge over
each timestep. Diagnostic cell vectors are physical `(Br, Btheta, Bz)` in tesla.

## Geometry and state

The default field domain is `0.02 <= r <= 0.08 m`, `0 <= theta < 2*pi`,
`0 <= z < 0.06 m`, with 4 radial, 12 angular and 4 axial cells. Middle radial
cells contain 96 representative electrons with weights set by physical cell
volumes. A fixed positive nodal background matches the initial electron
loading. The initial drifting electron current varies with angle and axial
position. It starts with zero electric and magnetic fields: valid transient
initial data, not a magnetostatic equilibrium, Hall ignition, or steady discharge.

Radial field boundaries are perfectly conducting cavity boundaries. Theta and
z are periodic. New electromagnetic particle trajectories reject radial wall
crossings instead of inventing a sheath, absorption or reflection current.
The older electrostatic mover retains its separate reflection tests.

## Electrical inputs

- `winding_radial_node`, `winding_axial_node`, `winding_turns` define a closed
  angular mesh winding. Signed turns specify polarity. Every angular cell is
  retained; plasma current is not averaged around the annulus.
- `wire_radius_m` and the documented illustrative copper properties determine
  circular path resistance and thermal capacity. Coil-pack geometry and
  physical leads are not resolved by this reference.
- `external_lead_inductance_H` represents **only unresolved external inductance**.
  Resolved coil and plasma magnetic energy is already in the Maxwell fields.
- `supply_mode` is `voltage`, `current`, or `power`. Power mode is nominal voltage
  subject to a positive terminal input-power cap, not an exact constant-power
  regulator. The code never divides requested power by zero startup current.
- `supply_voltage_V`, `current_setpoint_A`, `current_controller_gain_ohm`,
  `max_voltage_V`, `max_current_A`, `power_limit_W` define the drive and its
  compliance limits. Both midpoint and end-of-step current limits are checked.
- Negative terminal power is explicitly reported as regeneration. The ideal
  reference supply can absorb it; an actual nonregenerative power unit needs
  a clamp, dump path or other characterized protection model.

Coil temperature evolves from Joule heat and ambient conduction/radiation;
resistance follows temperature. Nanosecond runs produce extremely small heat
increments, which are accumulated as thermal energy relative to the initial
temperature. The standalone power example covers slower thermal evolution.

## Resolution and solver controls

`dt_s`, `steps`, `nonlinear_rtol`, `nonlinear_max_iterations` and
`iteration_relaxation` control the coupled reference. A failed nonlinear solve
raises an error. The default is 80 steps of 0.2 ps, covering 16 ps. This driver
requires a timestep no larger than half its conservative explicit-wave CFL
bound and `dt*omega_bound <= 0.2` for the coupled field/winding-lead bound plus
an initial-density plasma-frequency estimate. These are accuracy guards, not
proof of full nonlinear convergence. The winding/lead mode can be faster than
the vacuum wave bound. The implicit midpoint field scheme has no explicit
CFL stability limit, but stable unresolved oscillations are inaccurate.
The physical speed of light is retained. Nonrelativistic speeds must stay below
0.05 c, and physical particle transit is limited by `max_particle_cell_crossing`.

Grid and sampling errors remain. Exact discrete charge/work identities do not
establish continuum accuracy or predictive Hall-thruster behavior. The retained
`sample_results/em_independent_refinement.json` documents the failed original
160 ps study and the corrected 16 ps refinement; this does not validate a
longer trajectory or steady operation.

## Outputs and energy accounting

`history.csv` records terminal voltage/current/power, regenerated power,
resistive heat, temperature, coil resistance, total and plasma-linked loop EMF,
particle and field energies, external-lead energy, thermal change, source work,
environmental heat, local current continuity, Gauss/divergence residuals and
nonlinear convergence. All SI units appear in column names.

`result.npz` includes native particle arrays, edge voltages, total/coil/plasma
face fluxes, physical diagnostic B vectors and histories. Coil/plasma component
fields are a linear-vacuum diagnostic. Their energies cannot be independently
added without the mutual cross term; the ledger uses the total field once.
`metadata.json` records exact inputs, methods, environment, measured runtime,
scope and numerical limitations.
