# Current-driven magnetic fields and electromagnetic feedback

Version 0.4 development specification — 12 December 2026

## 1. Required change and status

The magnetic field must be calculated from electrical currents, winding geometry, magnetic materials, and the moving plasma charges. Electrical power must enter through defined supply terminals and a circuit model. It must not be converted to a magnetic-field amplitude by an arbitrary multiplier. The resulting field must affect the plasma, while plasma-generated flux and current affect the fields and electrical terminals.

The selected version 0.4 baseline is a **native cylindrical full-Maxwell implicit-midpoint numerical reference**, with compatible edge electric fields, face magnetic fluxes, nodal charge and reciprocal electrical ports. It retains displacement current and magnetic induction. This is a deliberate change from the initial recommendation to begin with a quasistatic field/circuit model. The implementation and verification reports identify which coupled tests have actually been executed; this specification alone is not a validation claim.

The reference uses vacuum linear permeability, perfectly conducting radial electromagnetic boundaries, periodic axial boundaries, and embedded closed azimuthal winding currents. These define a controlled annular cavity problem. Open-space coil/core geometry, measured nonlinear magnetic materials and a physical Hall discharge remain production requirements. The inherited electrostatic PIC branch remains a separate reference and is not relabeled as electromagnetic.

The coupled default initializes a cold, angularly varying drifting electron population with a matching fixed positive background, zero fields and zero coil current. Charge neutrality does not mean zero current. This creates a startup electromagnetic transient, not a steady Hall state or a physical ignition calculation. The selected default uses 80 steps at 0.2 ps, covering 16 ps. The ideal bidirectional supply can absorb energy returned during the transient; real absorption, protection and control bandwidth remain unmodeled. Radial particle crossings raise an error in this branch, rather than invoking an unverified wall event.

The spatial representation remains native, nonaxisymmetric cylindrical coordinates `(r, theta, z)`, with physical vector components in the local orthonormal basis and full `2*pi` angular coverage. Do not average the plasma current around the ring to simplify a supposedly three-dimensional calculation.

Hall-current self-fields cannot be dismissed universally. In one Hall-thruster experiment, Thomas, Gascon and Cappelli inferred a 10–15% reduction of the peak field and a 2–5 mm shift of its location. Those are results for that experiment, not a calibration factor for this code. The model should report its own plasma contribution and compare against the measured operating point. [1]

## 2. Choose the electromagnetic approximation explicitly

| Model | Retained physics | Appropriate scope and limitation |
|---|---|---|
| Magnetostatic snapshot | Current produces magnetic field; materials can respond nonlinearly | Verifies a current-to-field operator at a fixed state. It provides no induced electric field or time-dependent energy transfer by itself. |
| Magnetoquasistatic circuit/field reference | Magnetic storage, induction, resistive loss and reciprocal terminal coupling | Optional reduced comparison when its current topology is closed and consistent. Dropping every displacement-current term is not a general treatment of changing nonneutral plasma charge. |
| Darwin plasma model | Electrostatic charge response, magnetic self-fields and induction; longitudinal displacement current | Future alternative for nonradiative, nonrelativistic studies, requiring a separately verified conservative implicit coupling. It removes propagating light waves, not electromagnetic feedback. |
| Full Maxwell model | Both displacement-current components and propagating electromagnetic waves | Selected baseline, discretized with compatible native cylindrical operators and implicit midpoint. Restricted reference boundaries and finite resolution still limit the physical problem represented. |

### Selected field/circuit equations

Let `e` contain edge-integrated electric field (volts), `b` contain face-integrated magnetic flux (webers), and `Q` contain charge on the corresponding nodal dual volumes (coulombs). Physical field components are reconstructed using the native metric. Let `G`, `C` and `D` denote oriented gradient, curl and divergence incidence matrices, with `C*G=0` and `D*C=0`. Positive metric/material matrices `M_e` and `M_b` define stored field energy. The baseline field/circuit contract is

\[
M_e{e^{n+1}-e^n\over\Delta t}
=C^TM_b b^{n+1/2}-j_p^{n+1/2}-S I^{n+1/2},
\]
\[
{b^{n+1}-b^n\over\Delta t}=-Ce^{n+1/2},\qquad
L_{\rm ext}{I^{n+1}-I^n\over\Delta t}+R I^{n+1/2}
=V_{\rm src}^{n+1/2}+S^Te^{n+1/2}.
\]

The source current `j_p` and winding current `S*I` have the same dual-face representation. A closed winding obeys `G.T*S=0`. With the corresponding orientation, Gauss is `Q=-G.T*M_e*e`, and orbit deposition must satisfy `Delta Q = Delta t*G.T*j_p` for particles retained in the reference domain. Include explicit surface/source terms when that domain changes.

The field port contributes `-e_mid.T*S*I_mid` to field power, while the circuit contributes its opposite. Their cancellation is a direct audit of the coupling signs. Grid energy already includes the resolved coil and plasma fields. Only a genuinely external lead inductance contributes an additional `I.T*L_ext*I/2`; adding the resolved coil self-inductance again would double-count energy. For converged compatible particle work, the expected driven balance is

\[
\Delta\left(K+\tfrac12e^TM_e e+\tfrac12b^TM_b b
+\tfrac12I^TL_{\rm ext}I\right)
=\Delta t\left(V_{\rm src,mid}^TI_{\rm mid}
-I_{\rm mid}^TRI_{\rm mid}\right)
\]

before adding thermal storage and external thermal losses. This identity is an acceptance condition, not permission to ignore a nonconverged particle iteration. Implicit midpoint avoids the explicit vacuum-wave stability restriction for the linear field problem, but does not make unresolved light waves, cyclotron motion, or plasma dynamics accurate. Refinement must demonstrate the accuracy of the observables retained. Implicit midpoint Maxwell/particle coupling has a primary precedent in Markidis and Lapenta; the present implementation still requires its own verification. [10]

### Coupled field/circuit frequency resolution

The reciprocal winding port creates additional modes. With particles and resistance omitted for this diagnostic, eliminate the lead current from the linear field equations. On the active electric edges, the squared-frequency operator includes

\[
M_{e,a}^{-1}\left(C_a^T M_b C_a+{S_a S_a^T\over L_{\rm ext}}\right).
\]

It is therefore insufficient to check only the vacuum field CFL estimate. In the original 40-turn configuration, the fastest diagnosed field/lead mode was approximately `4.18936e11 rad/s`, with a period of about 15 ps. The 160 ps study using 5, 2.5 and 1.25 ps steps maintained a good energy ledger but failed to establish state convergence. Preserve that study as failed-resolution evidence rather than replacing its result with the energy identity.

The revised reference accuracy guard is

\[
\Delta t\,\Omega_{\rm guard}\le 0.2,\qquad
\Omega_{\rm guard}^2=
\left({2\over\Delta t_{\rm CFL,vac}}\right)^2+
{S_a^T M_{e,a}^{-1}S_a\over L_{\rm ext}}+
\omega_{pe}^2,\qquad
\omega_{pe}^2={n_{e,0}e^2\over m_e\epsilon_0}.
\]

Here `Delta t_CFL,vac` is the reported conservative vacuum-field estimate and `n_e,0` is the configured reference density. Recompute the guard when the mesh, winding, external lead inductance or density changes. The nominal plasma term is not a theorem covering an arbitrary later nonlinear distribution; cyclotron motion, particle transit and any added processes need their own accuracy checks. This is a declared reference guard, not proof of convergence.

The selected 40-turn default uses 0.2 ps steps for 80 steps, covering 16 ps, at nonlinear relative tolerance `1e-13`; 0.4 and 0.1 ps remain the coarse and fine comparisons over that same interval. The [retained execution record](../sample_results/em_independent_refinement.json) contains the failed 160 ps study, `resolved_mode_followup` at tolerance `2e-11`, and the completed `tight_nonlinear_tolerance_followup` at `1e-13`. The final study gives observed orders near 1.9–2.0 for electric/magnetic field, physical velocity, coil-current and source-work differences, while the 0.4 and 0.2 ps final currents still differ from the 0.1 ps result by 2.70% and 0.541%, respectively. Tightening the nonlinear tolerance restores the velocity-refinement trend without materially changing the field/current results. This improvement is limited to that interval; it does not validate the failed 160 ps trajectory, a thermal timescale, spatial/particle refinement, or an operating Hall discharge.

### Optional future quasistatic branch

The quasistatic assumption must be checked against device size, retained frequencies and wave effects; a slow supply alone does not establish that every plasma fluctuation is quasistatic. Track representative `omega*L/c` and `v/c`, identify the processes intentionally excluded, and compare a small case with Maxwell when the ordering is uncertain. MIT's field text derives the quasistatic approximation and discusses estimating its omitted fields. [2]

For vacuum permittivity, constant permeability and Coulomb gauge, a useful continuum Darwin target is

\[
\nabla\cdot\mathbf A=0,\qquad
\mathbf B=\nabla\times\mathbf A,\qquad
\mathbf E=-\nabla\phi-\partial_t\mathbf A,
\]

\[
-\epsilon_0\nabla^2\phi=\rho,\qquad
-\nabla^2\mathbf A
=\mu_0\left(\mathbf J-\epsilon_0\nabla\partial_t\phi\right).
\]

The bracket is the divergence-free source when the charge-continuity equation and boundary conditions are consistent. With magnetic materials, use the appropriate `curl(H)` formulation and constitutive law; do not insert a spatially varying scalar permeability into this constant-permeability vector-Poisson equation without deriving the changed operator.

An explicit, lagged sequence of depositing current, solving for `A`, and differencing `A` does not inherit the stability or conservation of an implicit Darwin algorithm. Chen and Chacón specifically identify conventional explicit time integration of the elliptic Darwin system as unstable and develop coupled implicit, orbit-averaged particle/field equations. Their paper supports the method choice, not a claim that this implementation already has those properties. [3]

## 3. Native cylindrical operators and topology

Use the physical volume `r dr dtheta dz`, actual face areas, and metric-aware gradients, curls and divergences. In particular,

\[
B_r={1\over r}\partial_\theta A_z-\partial_z A_\theta,\quad
B_\theta=\partial_z A_r-\partial_r A_z,\quad
B_z={1\over r}\big[\partial_r(rA_\theta)-\partial_\theta A_r\big].
\]

If `Delta` denotes the scalar cylindrical Laplacian, the physical-component vector Laplacian is

\[
(\nabla^2\mathbf A)_r=\Delta A_r-{A_r\over r^2}
-{2\over r^2}\partial_\theta A_\theta,
\]
\[
(\nabla^2\mathbf A)_\theta=\Delta A_\theta-{A_\theta\over r^2}
+{2\over r^2}\partial_\theta A_r,\qquad
(\nabla^2\mathbf A)_z=\Delta A_z.
\]

Therefore three independent copies of the existing scalar Poisson solve are incorrect for general nonaxisymmetric vector fields. The selected `E/B` Maxwell formulation uses compatible incidence operators and metric inner products directly, and does not need a vector-potential gauge solve. A future `A/phi` branch needs the coupled vector operator and an explicit gauge treatment. Verify `D*C=0` and `C*G=0` with the actual field locations and boundaries. A central-difference diagnostic built separately from the solve is insufficient. The separation of topology from metric/material Hodge operators follows the compatible-discretization approach. [11]

The annular domain is multiply connected. Local curl/divergence equations alone do not determine every possible circulation or flux linked through its excluded center. Define the associated initial global fluxes and winding linkage explicitly. An `A/phi` branch also needs gauge fixing. Do not inadvertently delete a physical linked-flux mode when removing a numerical nullspace.

The production magnetic domain must include the return-field path and relevant coils/cores, or represent their exterior influence through a justified boundary or integral formulation. The selected reference explicitly imposes perfectly conducting radial boundaries: their screening and constrained tangential electric fields are part of that reference, not a claim about ceramic channel walls. The plasma channel's radial electrical boundaries are not automatically magnetic boundaries for a physical device. Likewise, axial periodicity represents periodic source images; it is not an open thruster plume. A future Darwin branch needs its own conservative conductor conditions; published curvilinear work establishes these for stated domains and conditions rather than every annular configuration. [4,5]

## 4. Current deposition and particle coupling

The plasma source is the current of **all** charged species. In a kinetic model it is a physical, weighted particle moment; in a hybrid model it includes both ion-particle current and the electron-fluid current. Neutral flow does not contribute directly until charge-changing reactions produce charged particles. Coil current, discharge terminal current, and circulating Hall current are distinct quantities.

Deposit face-integrated, time-centered current from particle trajectories so that each charge control volume satisfies

\[
{Q_c^{n+1}-Q_c^n\over\Delta t}
+\sum_{f\in\partial c} I_f^{n+1/2}=S_{Q,c}^{n+1/2}.
\]

Here `Q` is physical charge, `I_f` is outward electric current through an actual cylindrical face, and `S_Q` represents explicitly modeled sources. In the selected edge/face Maxwell discretization these are nodal dual control volumes, rather than the cell-centered charge array of the inherited electrostatic branch. Charge-conserving ionization creates balanced charges; open boundaries and wall emission must share a surface/terminal ledger. Subdivide trajectories at cell or boundary crossings as required by the chosen deposition method, including radial reflection events.

Depositing `q*w*v` at one instantaneous position with the existing scalar CIC weights is a useful moment diagnostic, but does not by itself satisfy this trajectory-based equation. Report the raw continuity residual before any projection. A transverse-current projection cannot retroactively repair missing charge flow or an incorrect wall ledger.

The electric gather and current deposition must obey the same discrete work pairing: particle electric work equals the mesh current–electric-field work, including boundary and terminal contributions. The selected Maxwell method advances the total electric field directly at compatible time levels; an `A/phi` alternative must synchronize its induced field with the vector potential. Magnetic force rotates velocity and does no direct work; induced electric force is essential to exchange energy with changing magnetic fields. The existing electrostatic potential-gradient force cannot simply be supplemented with an unrelated interpolated inductive field and assumed to remain conservative.

The curvilinear Darwin literature provides a precedent for deriving charge and energy identities with mapped geometry, but its demonstrated dimensions and boundary assumptions must not be silently promoted to a finished full-device implementation here. [4]

## 5. Winding geometry, terminals and mutual backreaction

Describe each winding with turn count, direction, finite cross section, conductor length, electrical connection and material properties. Define a winding function `w_k(x)` such that `J_coil = sum(I_k*w_k)`. Consistent linkage is

\[
\lambda_k=\int_{\Omega} \mathbf w_k\cdot\mathbf A\,dV
\]

with orientation and normalization checked against a closed-loop flux calculation. The magnetic source map and the linkage map must be discrete adjoints under the same metric inner product. This is the basis of reciprocal mutual inductance for fixed, linear, reciprocal materials.

Every driven winding obeys the passive-sign terminal equation

\[
V_k=R_k(T_k)I_k+{d\lambda_k\over dt}.
\]

The linked flux includes that winding, other windings, plasma current, conducting hardware and magnetic materials as applicable. Consequently plasma-current changes induce a coil voltage; a voltage-driven supply responds by changing current. A current-controlled source instead supplies the voltage required by its controller, subject to compliance limits. MIT's electromechanical formulation derives terminal flux linkage and its energy relationship. [6,7]

Do not prescribe voltage, current and power independently. A realistic input configuration chooses a supply/control model, startup waveform, output resistance, limits, bandwidth and initial current. Power is then `V*I`, or a controller target subject to those constraints. An ideal constant-power rule `V=P/I` is singular at startup and needs a defined startup/limiting regime. Discharge, coil and cathode supplies should have separate terminals and accounting.

For a fixed linear geometry, reciprocal inductance permits a useful reduced check:

\[
\boldsymbol\lambda=L\mathbf I,\qquad
W_B={1\over2}\mathbf I^TL\mathbf I.
\]

Require a symmetric, physically nonnegative inductance matrix and consistent mutual signs. A coil–plasma reduced circuit must explain what plasma current topology and inertia/resistance its modes represent; assigning an arbitrary plasma resistance does not reproduce kinetic Hall transport. Finite conductor cross sections or analytically justified self terms are necessary: an ideal filament has a singular self-interaction.

## 6. Materials, temperature and electrical power

For the first reference use vacuum or stated linear, lossless permeability. This keeps current-to-field superposition and reciprocity interpretable. Production core/pole modeling requires geometry and measured, temperature-dependent magnetic constitutive data, including directionality, saturation and, when relevant, hysteresis and remanence. Material laws relate `B`, `H`, and magnetization; changing a field-amplitude proxy is not a material solve. [8]

A nonlinear material generally prevents separately solving coil and plasma fields and adding the answers. Solve their combined source in the same material state. Frozen-material decompositions may still be useful diagnostics if labeled. For a reversible nonlinear constitutive law, stored magnetic energy is the appropriate integral of `H` over `B`, rather than automatically `B*H/2`. Hysteresis needs internal state and dissipation; its cycle loss is associated with the area of the magnetic hysteresis loop. [7,9]

Coil resistance may begin with a documented temperature law and conductor geometry. At frequencies where skin effects or conducting core/hardware eddy currents matter, resolve or model the corresponding current redistribution and heat. Do not add an empirical eddy-current loss on top of the same explicitly resolved `J dot E` loss. Temperature changes in magnetic material also change magnetic energy; the coupled energy equation must include that exchange rather than treating a changed permeability as a free source or sink.

Use a common power ledger with explicit signs and units:

| Ledger term | Meaning |
|---|---|
| `sum(V_terminal*I_terminal)` | Electrical power entering the modeled system; report each supply separately. |
| Particle/fluid kinetic and internal energy | Includes electron energy in a hybrid closure and physical particle weights. |
| Electric and magnetic stored energy | Use the discrete operators and the constitutive model actually solved. Darwin and Maxwell do not retain identical electric-energy terms. |
| Coil/hardware resistive power | Leaves electrical/magnetic degrees of freedom and enters the associated thermal state. |
| Wall impact, emission and sheath work | Transfer through the same particle/surface event ledger used for charge accounting. |
| Radiation, conduction and exhaust | External losses or transported energy, distinguished from internal transfers. |

For a subsystem coil, `VI = I^2 R + I*d(lambda)/dt`. For the combined plasma/field/solid system, Joule heating is an internal conversion and must not also be counted as energy leaving the system. A final balance compares source energy with changes in all retained stored energies and actual outward transfers. Poynting/field boundary terms must be included when the computational domain cuts through energy-carrying fields. [7,9]

## 7. Minimum honest reference and implementation sequence

The selected M1-sized reference makes current-driven fields and backreaction concrete through full Maxwell equations, while keeping its scope testable:

1. **Native compatible Maxwell fields.** Start with a small full-angle cylindrical mesh, fixed vacuum permeability, edge electric field, face magnetic flux, and smooth closed current distributions. Include an angularly varying case with coupled radial/angular components. Document the reference PEC/periodic boundaries and initial global fluxes. Verify incidence identities and the field energy balance before adding particles.
2. **A reciprocal circuit/field reference.** Drive embedded closed azimuthal winding currents through a voltage waveform and resistance, with resolved inductive response from the same field representation. Represent only unresolved lead inductance separately. Include induced electric work, back-EMF and an electrical/magnetic/thermal energy ledger. An independently prescribed current history verifies a field operator; it does not demonstrate self-consistent plasma feedback.
3. **Conservative kinetic current.** Upgrade the particle trajectory deposition, induced-field gather and boundary ledger before connecting the production particle push. The selected reference uses a native midpoint orbit and a straight logical-coordinate trajectory for charge/work coupling. Preserve those identities when a verified particle contact, injection or emission model is added; the older exact electrostatic free-drift/reflection routine is not already coupled to Maxwell.
4. **A coupled implicit plasma reference.** Advance particles, electric/magnetic fields and circuit unknowns to a documented residual tolerance. The residual includes updated particle current and terminal work, so a converged field solve with an unconverged plasma/circuit outer iteration is insufficient. Retain the existing electrostatic branch for comparison. Darwin is a separate optional future backend, not the name of this reference.
5. **Physical Hall discharge and materials.** Introduce xenon transport/reactions, electron current/energy closure where used, open physical boundaries, dielectric/SEE response, measured warm-core properties and local thermal feedback. Validate these separately and then together.

Small reference runs may use artificial density, simple current topology and simplified boundaries when clearly labeled. They must use consistent units and report those choices. They establish numerical coupling, not an experimentally characterized power setting or full thruster performance. No M1 timing, GPU speedup, or complete Hall validation is implied by this plan.

## 8. Acceptance gates

Before claiming a coupled electromagnetic PIC result, record:

- Independent analytic or manufactured cylindrical fields, including a nonzero angular mode; convergence of every physical vector component, not only a scalar residual.
- Native `div(B)`, electric Gauss, Ampère and Faraday residuals with the solved operators; explicit initial/global linked-flux conditions. Add gauge residuals if an `A/phi` backend is introduced.
- Local raw charge-continuity residuals for free flight, curved motion, multiple-cell crossings, reflection, injection, absorption and charge-changing reactions as implemented.
- Zero-current limit; coil field scaling and polarity; reciprocal mutual linkage; RL turn-on/decay and a mutual-induction test with independent signs and energy predictions.
- Source work, particle work, field-energy change, resistive heat and outward flux over the same time interval. Demonstrate closed-system conservation or driven-system balance to the stated numerical tolerance.
- Refinement of timestep, cell size, particle count, current shape, nonlinear tolerance and exterior-domain size on the actual coupled observables. A small energy residual alone is not evidence of field convergence.
- A documented comparison between plasma-self-field enabled and disabled cases. Neither comparison substitutes for laboratory data.

Use CPU double precision for the initial numerical reference. A JAX implementation must reproduce the same vector operators, constraints and adjoint couplings. The existing scalar JAX Poisson backend is not already this solver. Choose linear solvers from the actual matrix: a constrained vector-potential system may be indefinite, and a coupled Hall/kinetic Jacobian may be nonsymmetric. CG is appropriate only for a verified positive-definite subproblem. Profile memory and iteration counts before choosing the GPU port.

## Primary references

1. Thomas, Gascon and Cappelli, *Nonintrusive characterization of the azimuthal drift current in a coaxial E×B discharge plasma*, Physical Review E 74, 056402 (2006). [Author-hosted paper](https://sppl.stanford.edu/wp-content/uploads/2020/10/ThomasNonIntrusive.pdf); [DOI](https://doi.org/10.1103/PhysRevE.74.056402).
2. Haus and Melcher, *Electromagnetic Fields and Energy*, MIT, §3.3, [Conditions for Fields to be Quasistatic](https://web.mit.edu/6.013_book/www/chapter3/3.3.html).
3. Chen and Chacón, *A multi-dimensional, energy- and charge-conserving, nonlinearly implicit, electromagnetic Vlasov–Darwin particle-in-cell algorithm*, Computer Physics Communications 197, 73–87 (2015). [Author manuscript](https://arxiv.org/abs/1503.01169); [full text](https://arxiv.org/html/1503.01169v1); [DOI](https://doi.org/10.1016/j.cpc.2015.08.008).
4. Chacón and Chen, *A curvilinear, fully implicit, conservative electromagnetic PIC algorithm in multiple dimensions*, Journal of Computational Physics 316, 578–597 (2016). [DOE accepted manuscript](https://www.osti.gov/servlets/purl/1255248); [DOI](https://doi.org/10.1016/j.jcp.2016.03.070).
5. Chacón and Chen, *Energy-conserving perfect-conductor boundary conditions for an implicit, curvilinear Darwin particle-in-cell algorithm*, Journal of Computational Physics 391, 216–225 (2019). [DOE accepted manuscript](https://www.osti.gov/servlets/purl/1511229); [DOI](https://doi.org/10.1016/j.jcp.2019.04.032).
6. Woodson and Melcher, *Electromechanical Dynamics*, Part I, MIT, chapter 2, [Circuit theory and flux linkage](https://ocw.mit.edu/courses/res-6-003-electromechanical-dynamics-spring-2009/emd_part1.pdf).
7. Haus and Melcher, *Electromagnetic Fields and Energy*, MIT, §11.4, [Energy Storage](https://web.mit.edu/6.013_book/www/chapter11/11.4.html).
8. Haus and Melcher, *Electromagnetic Fields and Energy*, MIT, §9.4, [Magnetization Constitutive Laws](https://web.mit.edu/6.013_book/www/chapter9/9.4.html).
9. Haus and Melcher, *Electromagnetic Fields and Energy*, MIT, §11.5, [Electromagnetic Dissipation](https://web.mit.edu/6.013_book/www/chapter11/11.5.html).
10. Markidis and Lapenta, *The Energy Conserving Particle-in-Cell Method*, Journal of Computational Physics 230, 7037–7052 (2011). [Author manuscript](https://arxiv.org/abs/1108.1959); [DOI](https://doi.org/10.1016/j.jcp.2011.05.033).
11. Gillette and Bajaj, *Dual Formulations of Mixed Finite Element Methods with Applications*, Computer-Aided Design 43, 1213–1221 (2011). [Author manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC3185384/); [DOI](https://doi.org/10.1016/j.cad.2011.06.017).
