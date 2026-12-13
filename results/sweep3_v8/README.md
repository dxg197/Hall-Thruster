# Third bug sweep evidence (2026-12-13)

These are the reviewer probe scripts, rerun against the fixed working copy. Paths into the reviewers' frozen
snapshot are written as `<review-scratch>`. Run each script from the repository root with `PYTHONPATH=src`.

| File | What it shows (after the fixes) |
|---|---|
| `stats_cex.out` | CEX exchanged atoms vs the physical rate. Weight ratios 0.04–100 are within 1.5σ (10× heavy ion: 1.020, was 0.918; 100×: 0.995). At 1000:1 the leftover event's probability exceeds 1 and is clipped (0.31); this is recorded in `neutral_limited_events`. The wi/wn = 1 case has an expected count near 0.1, so its ratio is noise. |
| `repro_face_tangent_crash.out` | 0 of 264 exact face starts abort (was 98). |
| `repro_face_end_crash.out`, `fuzz_short.out` | 200000 constructed face-end candidates and 6000 adversarial pushes. No aborts, and the continuity residual is 0. |
| `m3b_new.out` | Mixed normal + tangential field in iron: per-component ratio error 2.0e-3 (nr = 16) and 5.2e-4 (nr = 32) at μr = 1000. The round-2 scalar ratio gave 271%. |
| `m4_new.out` | Source null inside iron: the cell field stays at the face level (no blow-up). |
| `m1_windings.out`, `m1b_tight_rtol.out` | Near-axis B_r continuous to ≤ 1e-12 at the series threshold (was 1.9e-8). A tight rtol keeps 1e-13 accuracy without the elliptic fallback. |
| `m2_stokes_sources.out` | The mixed winding branch rejects mismatched or NaN currents and accepts quadrature options. |
| `g1_gui.out`, `g2_xss.out`, `g3_xss_method.out` | GUI: bad inputs return 400, truncated or empty bodies launch nothing, idle sockets time out (30 s). Headless Chrome finds no injected elements; malicious strings render as text. |
| `g4.out` | GMRES/ILU: the gate accepts legacy β = 1e4/1e5 after 377/600 iterations (they used to run 8000 iterations, then fall back). Stagnating cases fall back after 24–41. |
| `cfgs.out` | Every shipped device config loads, including `cnn_device_smoke.json`. |
| `e10_leak.out` | **Kept adverse result.** Cross-field leakage in a tilted field, relative to the physical cross-field current: legacy 107–5055×, compatible_corner (default stabilization) 2.3–391×, decreasing with refinement. This is an accuracy limit, not changed. |
| `sheath_tau_pooled.out` vs `sheath_tau_before_pooling_r11.out` | 16-step run with τ = 1e-6 to 1e-8: the erosion-energy spread is 1.9× after θ pooling (3.0× before). Every row has `resolved=False`: 16 steps are much shorter than 3τ, so the drop mostly reflects the F = 1 prior. `bohm` is the classical reference. |
| `standard.log` (`scripts/sweep3_standard_v8.py`) | Standard 16-step run: thrust 9.2081 mN, 435.1 W with the new defaults (cylindrical basis, `bohm` sheath), with `cartesian_v7` and with `time_averaged`. Identical to 4 digits; the start-up fields are nearly axisymmetric. |
