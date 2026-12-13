# Third-party components and data

The project algorithms are original framework source. Version0.5 includes
three numeric xenon reaction-rate tables from the MIT-licensed HallThruster.jl
repository; their exact attribution and provenance are listed below. No external
PIC engine or upstream Julia implementation is bundled. The owner should choose the project's license before
external distribution; this package does not assign an unsolicited open-source
license to the owner's work.

The default executable depends on NumPy and SciPy. Optional plotting uses Matplotlib.
Those dependencies retain their own licenses. Development documentation links
to upstream software and literature for verification and integration planning.
Pin upstream revisions and review the exact licenses before copying any source.

The demonstration ionization law and material/circuit parameters are illustrative
and are not traceable experimental xenon or device-property datasets. A reaction
table must carry its origin, units, independent variable, model/EEDF assumption,
validity range, interpolation policy and reuse permissions. Do not repackage
third-party cross sections merely because they can be downloaded publicly.

External publications are cited by links; full-text copies are not redistributed.

## Version 0.2 history

The new `hallpic3d` and `extras3d` reference code was written for this framework.
No WarpX engine or external Hall research code is bundled. WarpX is a proposed
external dependency; record its pinned revision and license when integrating.
The separately published `archermarx/warpx-hall` example repository declares
GPLv3. It is referenced as a research source, not copied into this package.
Its license is distinct from that of the WarpX core. Consult the upstream
repositories before code reuse. That historical design is archived under
`reference_v2_cartesian/docs/WARPX_3D_INTEGRATION.md`.

## Version 0.3 native cylindrical implementation

The active cylindrical mesh, operators, particle algorithms and interfaces were
written for this project. NumPy and SciPy remain external dependencies. JAX and
jaxlib are optional external dependencies; their source and binary distributions
are not bundled. Exact tested versions appear in the verification metadata.
The native solver does not require WarpX. References to upstream code in the
backend review are for source verification, not copied implementations.

## Version 0.4 current and power extension

The compatible Maxwell operators, trajectory-current coupling, implicit particle/
circuit reference, winding quadrature and circuit/thermal implementation are
project source. NumPy/SciPy remain external dependencies. No external PIC engine,
collision database, measured core curve or physical device dataset is bundled.
Illustrative copper-like constants are model inputs, not a certified property
table for a manufactured winding. Primary literature is linked, not redistributed.


## Version 0.5 xenon data and constitutive references

Three upstream Xe reaction tables (elastic, ionization and excitation) are
redistributed under the MIT license from UM-PEPL/HallThruster.jl, pinned commit
417dba4b3b033c8386cd190d8760b203dfaa8a49. Copyright (c)2022 Thomas Marks,
Paul Schedler, the University of Michigan Plasmadynamics and Electric Propulsion
Laboratory, and other contributors. The complete MIT notice is in
`data/xenon_HallThruster_MIT_LICENSE.txt`, `data/xenon_provenance.json`, and the
packaged runtime `hallcyl/data/xenon_rates.json`. Raw numeric files and their
source URLs/blob identifiers are retained under `data`. These are rate
coefficients versus mean electron energy; the runtime applies epsilon=1.5Te.
Upstream provenance is incomplete for the original Xe excitation measurements;
no independent experimental validation of that table is claimed.

The Smith, Boyd and Kamhawi2015 h-BN sputter fit is implemented from cited
published equations/parameters, with provenance in
`data/surface_smith2015_hbn_parameters.json`. Its yield counts total sputtered
atoms. The reference uses their MD-derived fit, not device-calibrated wear data.
No full publication is redistributed. Magnetic material and generic hardware
fixtures are expressly synthetic/illustrative, not measured core/device data.

Statements above under historical version headings describe those releases.
They do not override this current attribution notice.
