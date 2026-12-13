# Device development inputs

`device_reference.json` reproduces the saved 0.4 microsecond startup on a
3×8×8 plasma mesh, full 200-turn pack and 16×8×20 material mesh. The physical channel
has radii 30/50 mm and length 30 mm. All SI fields are explicit in the JSON.
`quick_device.json` is a small 24 ns smoke test with a single mean-path winding.
Neither is a calibrated operating point.

The reference applies 100 V with 30 A/3000 W source limits, a 10 microfarad output
capacitor, 5 mg/s neutral flow, 600 K neutrals, an initial 8 eV electron population,
and 2 A winding current. The source limits are compliance limits, not a claim that
all allowed power is deposited. Source current, load current, stored capacitor
energy and delivered power are separate. The valve and plenum are dynamic.

Magnetostatic source refresh defaults to 40 ns and thermal update to 40 ns; charge
exchange is every 10 ns. Changing dt alone changes those physical periods: set the
integer cadences deliberately during refinement. Injection macro count changes
sampling, not injected physical mass. The supplied sensitivity script matches
these physical periods and the macro-injection rate across timestep changes.

Rate tables require electron temperature 0–100 eV. CEX's explicit endpoint
extension at 1/300 eV is counted; strict `error` mode rejects out-of-range events.
The classical sheath rejects insufficient electron saturation capacity. Inspect
particle sampling before calling that a physical inverse sheath. All absorbed
Xe is removed; neutral recycling/reflection is still absent.

`require_calibrated=true` rejects these illustrative fixtures. Actual geometry,
magnetic/thermal/surface data, hardware response and experiment comparisons are
required to create a predictive operating configuration.

The current spatial study is not converged: its finest two fixed-state meshes
still differ by 10.35% in terminal current. The reference configuration is an
integration example, not a recommended resolution for an operating prediction.
