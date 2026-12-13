# Native magnetic sources and nonlinear materials — v0.5

## Implemented scope

`src/hallcyl/material_magnetics.py` adds an executable full-angle cylindrical
magnetostatic component. It accepts actual winding and plasma-current source
fields and solves the material response through a scalar magnetic correction.
It supports nonuniform core geometry, nonaxisymmetric sources and temperature
fields. It does not rescale a prescribed operating-field magnitude.

This is an instantaneous static model. It is separate from the v0.4 implicit
Maxwell reference, which demonstrates induction and reciprocal winding-port
work. A sequence of static solves is not a Darwin integrator and does not inherit
that reference's transient energy identity. The combined physical driver must
state which magnetic backend it uses and which induction terms it retains.

## Sources and native geometry

`winding_source_fields(mesh, windings, currents_A)` evaluates the existing
closed-loop Biot–Savart and vector-potential integrals at cell and face centers.
Its return object contains:

- `magnetic_rtheta_z_T`: cell vectors with shape `(nr, ntheta, nz, 3)`.
- `vector_potential_rtheta_z_T_m`: corresponding vacuum vector potential.
- `face_normal_B_T`: dictionary of the positive-normal radial, angular and
  axial source fields. Keys are `r`, `theta`, `z`; shapes are `(nr+1,ntheta,nz)`,
  `(nr,ntheta,nz)`, `(nr,ntheta,nz+1)`. Angular face j is the upper face of cell j.

`rectangular_winding_pack(...)` places each circular turn at a distinct radial
and axial location. Wire spacing is checked. It resolves the pack distribution,
but does not automatically create interconnections or leads. Points inside the
existing circular-loop wire exclusion tube remain invalid; no unverified
internal-wire field is silently supplied.

Queries for coaxial circular turns are deduplicated by radius and axial
position. Their physical cylindrical components are exactly independent of
theta, so this removes repeated quadrature without imposing symmetry on the
plasma-current field or the material solve. A direct full-angle comparison
checks that the deduplicated values are identical.

`NativeCurrentPath(vertices_rtheta_z, regularization_radius_m)` supplies explicit
lead/winding path contributions. Angles are unwrapped, and segments are linear
in native coordinates. Its quadrature integrates `(dr, r*dtheta, dz)`. Closed
paths are identified; an open path must be joined to the rest of its circuit.
The declared kernel smoothing radius is a numerical approximation, not the
exact field inside a finite conductor. Refine path quadrature and vary smoothing.

`FreeCurrentField(mesh, softening_fraction=0.5)` integrates all three physical
components of a volume current density. `field(J)` returns native B and A;
`field(J, targets=positions)` evaluates arbitrary native observation positions.
`field_with_faces(J)` also returns source face-normal fields for the material
solver. Source rotation between cylindrical bases uses the angular difference;
there is no Cartesian computational mesh or Cartesian particle state.

Each source cell contributes a current moment `J*dV`. The regularization radius
is the stated fraction of the equal-volume sphere radius. The kernel is
`A ~ J*dV/sqrt(R^2+a^2)` and B is its analytical curl. Tests verify this curl in
native cylindrical components. The method is a regularized cell-current
quadrature; it requires spatial and regularization convergence. Current closure
and net boundary current are reported, but an omitted external return path is
not manufactured. A locally truncated discharge current is only a contribution
to the global field, not a complete physical magnetostatic circuit. The original
Biot–Savart source formulation and cylindrical volume factors are described by
MIT's field text [1].

## Conservative discharge-current graph and explicit return

`src/hallcyl/current_graph.py` provides `ConservativeCurrentGraph`. It consumes
the **same conservative total face currents** used by the electron-current
equation. An interior face becomes a directed native path from the left cell
center, through the face center, to the right cell center. Angular paths use
unwrapped theta; the last angular face connects across the periodic seam through
a short positive arc. Radial, angular and axial currents and their angular
variations are retained.

Axial terminal branches connect to radial collectors at the actual terminal
planes. The collectors run out to a stated external radius. Axial bus segments
at that radius connect to planes outside the channel, short outer arcs collect
the branches at theta zero, and one axial conductor completes the return.
Routing the radial collectors at the terminal planes avoids the known winding
pack crossing in the generic demonstration. The core still needs real insulated
feedthroughs or cutouts: this topology is illustrative and is not a checked CAD
layout, a cathode attachment solution, or measured lead routing.

The graph checks local `incidence @ I`, net terminal balance, and current balance
at every augmented graph node to relative `1e-8`. It rejects failures instead of
projecting or altering supplied currents. Nonzero radial boundary currents are
also rejected, because this particular network has no wall collector. Equal and
opposite radial currents cannot be assumed to have a physical return path just
because their sum vanishes.

```python
from hallcyl.current_graph import ConservativeCurrentGraph

graph = ConservativeCurrentGraph(
    current_solver.faces,
    z_offset_m=0.02,
    return_radius_m=0.08,
    collector_clearance_m=0.006,
    regularization_radius_m=0.002,
    quadrature_max_step_m=0.00125,
)
free, normal_B = graph.field_with_faces(
    current_solution.total_face_current_A, magnetic_mesh
)
# Supply free.magnetic_rtheta_z_T and normal_B, together with coil sources,
# to the nonlinear material solver. free also includes cell vector potential.
```

The source integral uses a single declared smoothing radius and native
`(dr, r*dtheta, dz)` line elements. Its kernel is the same regularized Biot–Savart
and vector-potential kernel used by explicit native paths. A batched computation
groups quadrature nodes by branch; it does not call a separate field solver for
every path. The optional response cache is bounded. It stores six quantities at
cell centers (B and A) and only normal B at each magnetic face. This uses about
100 MB for a `3×8×8` current mesh and `16×8×20` magnetic mesh, with 537 branches.
The response is linear in the actual instantaneous branch currents; the combined
core material solve remains nonlinear.

This closes the current source under the quasineutral, instantaneous current
approximation. It does not add displacement current, inductive E, retarded
fields, lead voltage drops, conductor heat, or a transient magnetic-energy
identity. The fine spatial distribution of a volume current is still replaced
by a graph of smoothed paths. Path resolution, current-mesh resolution, smoothing
radius and external routing must be assessed separately. Quadrature convergence
alone does not remove those physical approximations.

The reproducible six-point quadrature study includes a point 1 mm from the
2 mm-smoothed external return. Relative field-norm differences from the 0.3125 mm
reference are 19.30%, 1.638%, 0.01360% and 0.002625% for maximum steps of 5, 2.5,
1.25 and 0.625 mm. This motivated the 1.25 mm default. It is evidence about this
fixture, not a universal error bound. Graph tests also check the independently
known regularized full-circle field on the axis, the angular seam, exact node
balance, failure rejection, field polarity/linearity, and agreement between
cached and direct field integrals.

```bash
python -m unittest discover -s tests_device -p test_current_graph.py -v
python -m hallcyl.current_graph --output outputs/magnetic_current_graph_verification
```

Saved `data/magnetic_current_graph_verification/verification.json` records the
exact fixture, source hash, geometry, closure errors, timing, cache memory and
quadrature study. Its NPZ preserves B, A and all three normal-face source arrays.

## Connected coil/core geometry fixture

The generic connected geometry uses a magnetic domain `0.005 < r < 0.085 m`,
`0 < z < 0.08 m`, and a plasma channel `0.03 < r < 0.05 m`,
`0.02 < z < 0.05 m`. Both core legs extend over `0.004 < z < 0.068 m`. The inner
leg occupies `0.01 < r < 0.025 m`, and the outer leg `0.055 < r < 0.075 m`.
A back yoke over `0.01 < r < 0.075 m`, `0.004 < z < 0.008 m` joins them.
This is a connected return geometry with a clear radial gap, rather than an
unconnected mask or a material cell overlapping the channel. A `16×8×20`
magnetic grid aligns these core boundaries with cell faces. The driver must
reject overlap using occupied cell extents, not only center coordinates.

The finite winding pack occupies `0.03 < r < 0.05 m`, `0.009 < z < 0.019 m`,
with 20 radial layers, 10 axial turns per layer, and 0.4 mm wire radius. Each of
the 200 spatially distinct circular turns carries 2 A. The pack geometry and
current produce the source field; no desired radial-field profile is imposed.
Turn interconnections and coil supply leads remain separate geometry inputs.

For synthetic initial relative permeability 30 at 350 K, without plasma-current
feedback in this **topology diagnostic**, the volume-weighted channel values are:

| Source model | RMS Br | RMS Bz | RMS magnitude | Radial squared-field fraction |
| --- | ---: | ---: | ---: | ---: |
| One 200-turn mean path at r=40 mm, z=12 mm | 7.338 mT | 1.686 mT | 7.529 mT | 94.98% |
| The 200 distinct-turn finite pack above | 7.506 mT | 1.644 mT | 7.684 mT | 95.42% |

The finite pack gives a channel field-magnitude range of 5.178–10.825 mT. At
uniform electron/ion density `1e17 m^-3`, neutral density `5e18 m^-3`, electron
temperature 8 eV, 100 V terminal voltage and 1000 m/s ion drift, the face-based
electron constitutive evaluation returns 5.339 A. This is an initial closure
diagnostic with the stated collision/anomalous-transport model. It is not an
experimental discharge-current prediction, an equilibrium, or a field-map
calibration. The source is axisymmetric in this diagnostic, while the material
and current solvers remain capable of full-angle variation.

## Material field solve

The component uses

\[
\mathbf H=\mathbf H_{free}-\nabla\psi,\qquad
\mathbf B=\mu(|\mathbf H|,T)\mathbf H,\qquad
\nabla\cdot\mathbf B=0.
\]

The free source already carries the current and any specified circulation.
The single-valued correction changes the material/divergence response without
replacing that current-carrying source by an everywhere single-valued scalar
potential. This distinction matters in an annulus. Magnetic scalar-potential
topology is discussed in [2], and constitutive/flux continuity equations in [3].

Native radial, angular and axial finite-volume fluxes use cylindrical areas and
metric conductances. Angular transport is periodic. The radial and axial
correction potential is zero at finite exterior boundaries. These are truncated
exterior conditions, not the earlier periodic axial cavity and not an exact
infinite exterior. The excluded central axis is still an approximation that
requires its own treatment or domain comparison.

Face permeability uses a harmonic mean. The sparse scalar correction equation
is solved inside a damped Picard iteration. Cell B is reconstructed from the
continuous normal fluxes, with an O(h^2) source-consistency correction. Cell H is
then B divided by that cell's permeability. A safeguarded local inversion of the
monotone B-H law determines the updated permeability. This treats each material
side separately: averaging H gradients across a permeability jump can badly
overstate a coarse thin-core field even when discrete divergence is tiny.
The accepted solution must satisfy both face-flux divergence and constitutive
permeability residual limits.
Failure raises an exception instead of returning an unconverged state. Coil and
plasma sources enter the same material solve; their nonlinear solutions are not
computed independently and then superposed.

`NativeMagnetostaticSolver(mesh).solve(...)` accepts a cell source B, optional
source face B, material, explicit core mask, scalar/cell temperature, nonlinear
controls, an optional initial correction, and optional Dirichlet correction
maps at the four nonperiodic boundaries. Zero correction is the exterior default;
the manufactured interface test supplies its analytic boundary potential.
Supplying a material without a
core mask is rejected. The result contains cell B and H, correction potential,
face magnetic fluxes, permeability, stored-energy diagnostic and metadata.

The cell fields satisfy the constitutive law to the stated nonlinear tolerance.
Exact discrete solenoidality refers to the **solved face fluxes**, not to an independently
differenced cell-vector field. Without supplied face sources, the code
interpolates cell source vectors; this additional approximation is recorded.

## Reversible material laws and data contract

`SaturatingMaterial` is explicitly a synthetic verification fixture:

\[
B(H,T)=\mu_0 H+J_s(T)\tanh(H/H_0).
\]

Its saturation concerns polarization; the high-field differential permeability
approaches vacuum permeability. Temperature changes the stated saturation
polarization inside a declared validity range. These parameters are not measured
iron properties. No material is labeled calibrated merely because this analytic
law converges.

`TabulatedBHMaterial.from_json(...)` accepts reversible B-H curves at stated
temperatures. The file must identify SI units, a source, a shared increasing H
grid, increasing B on each curve, temperatures, and calibration status. The table
starts at `(H,B)=(0,0)`; it therefore does not model remanence or hysteresis.
Interpolation is linear in H and temperature. Above the final H point, the
polarization is held fixed and `dB/dH=mu0`; this extrapolation policy is recorded.
Temperature extrapolation is forbidden. A single-temperature table is valid only
at its stated temperature. `require_calibrated=True` rejects the included fixture.
The flag records the caller's data qualification; the code cannot establish that
an untraceable table is an experimental measurement.

The included `data/magnetic_material_template.json` demonstrates the input
schema with synthetic data and `calibrated=false`. Replace it with characterized
hardware data before a device-specific magnetic prediction. Magnetization
constitutive behavior and the distinction between reversible response and
hysteresis are discussed in [4].

## Energy and temperature meaning

At fixed temperature the code evaluates reversible stored magnetic energy as
`integral H dB`, rather than using `B*H/2` for a nonlinear curve. The analytic law
has a closed integral; the table law integrates its piecewise constant `dB/dH`
exactly. Tests compare the derivative of energy with `H*dB/dH` and verify the
weak-field and saturated limits. This follows the reversible magnetic energy
definition in [5].

This is an instantaneous stored-energy diagnostic. Updating a temperature-dependent
material changes stored energy and requires thermodynamic/electrical work terms
in a coupled transient model. The module does not silently claim that those
exchanges, hysteresis losses or eddy-current heat have been solved. Adding such
losses must avoid counting explicitly resolved currents and empirical loss terms
twice. The insulating/slow-field restriction behind neglecting eddy currents is
described in [3].

## Executed checks and reproducible studies

Eleven unit tests cover independent loop fields and polarity, finite pack positions,
explicit path fields/closure flags, volume-current curl consistency, native
nonaxisymmetric fields, vacuum/zero limits, B-H units and provenance, saturation,
temperature response, nonlinear energy, nonlinear residuals, failure rejection,
source-field projection convergence, and an independent coaxial material-interface
series-reluctance solution. This interface audit corrected the cell reconstruction;
flux conservation alone did not establish its accuracy.

Run the component checks and larger saved studies with:

```bash
python -m unittest discover -s tests_device -p test_material_magnetics.py -v
python -m hallcyl.material_magnetics --output outputs/magnetic_verification
```

The saved study includes three grids for a known vacuum winding and three finite
exterior sizes around a fixed synthetic core at fixed local cell size, plus two
radial resolutions for the analytic material-interface problem. In the
executed loop case, relative cell-field projection errors decrease from 1.665%
to 0.477% to 0.216% on `(3,8,6)`, `(6,16,12)`, `(9,24,18)` cells. Face-flux
divergence is near roundoff. The finite exterior study retains a nonzero
last-pair sensitivity in mean core axial B, so an infinite-domain result is not claimed. The
output JSON records exact inputs, metrics, environment, source hash and limits;
NPZ arrays preserve the nonaxisymmetric cold/warm/saturation examples.

## Remaining magnetic approximations

- Real winding/lead/core geometry and measured B-H(T) data have not been supplied.
- The material law is reversible and isotropic; hysteresis, remanence, anisotropy,
  and conducting-core eddy currents are not implemented here.
- Finite exterior boundaries and the excluded axis require further convergence.
- Regularized volume/current-path quadratures require resolution studies.
- The graph closes discharge-current KCL with explicit illustrative routing;
  actual electrode collectors, insulated core feedthroughs and external leads
  still require hardware geometry and convergence checks.
- Inductive E and reciprocal transient material/circuit/thermal work still need
  a unified physical driver; the v0.4 Maxwell cavity verification is distinct.

## Primary references

1. Haus and Melcher, *Electromagnetic Fields and Energy*, MIT, §8.2,
   [The Biot–Savart Superposition Integral](https://web.mit.edu/6.013_book/www/chapter8/8.2.html).
2. Same text, §8.3,
   [The Scalar Magnetic Potential](https://web.mit.edu/6.013_book/www/chapter8/8.3.html).
3. Same text, §9.5,
   [Fields in Magnetically Linear Insulating Materials](https://web.mit.edu/6.013_book/www/chapter9/9.5.html).
4. Same text, §9.4,
   [Magnetization Constitutive Laws](https://web.mit.edu/6.013_book/www/chapter9/9.4.html).
5. Same text, §11.4,
   [Energy Storage](https://web.mit.edu/6.013_book/www/chapter11/11.4.html).
