# Implementation notes: deviations from the original experiment plan (what, why, effect)

## Environment
1. **numpy 2.4.6 (not 2.5).** The venv contains numpy 2.4.6; scipy 1.18.1, matplotlib 3.11.2 and joblib 1.6.0
   are loaded from the user site-packages,
   because the venv was created with access to them. Why: environment as provided; nothing was installed.
   Effect: none known; the exact versions are recorded in every `results/*.json` (`env`).

## Model
2. **Generator inertia H_g ~ U[3, 6] s (seed 39) and rating S_g = max_p_mw / 0.9.** pandapower's `case39()`
   has no dynamic data and no `sn_mva` for the generators. Effect: the electromechanical modes (0.21–2.81 Hz)
   are typical but not those of the published dynamic case-39 data.
3. **Lossless coupling, dispatch scaled by 0.99307.** Branch resistances are dropped (Bergen–Hill structure-
   preserving model), so the AC-PF dispatch is scaled to the load (ΣP_m = ΣP_d); the equilibrium of this
   model (max angle difference 0.180 rad, max loading 0.754) differs from the AC power flow.
4. **Reference-angle elimination.** Angles are measured relative to the largest generator (bus 39, 1-based);
   the state has 38 angles instead of 39. Why: removes the rotational null mode (otherwise the Jacobian is
   singular and the stiffness ratio undefined). Effect: none on physics.
5. **Φ_F,T uses the deviation of the line flow from its pre-attack value**, k_T·mean((F_ij − F0_ij)/cap_ij)²,
   instead of the absolute loading (F_ij/cap_ij)² of the experiment plan. Why: with the absolute loading the unattacked
   equilibrium is not at s = 1 (continuous erosion of s_F,T in normal operation). Effect: S0 stays at S ≡ 1
   (verified, drift 1.4e-14 over 6 h).
6. **Φ_F,W** = k_W·mean_PLC c_a + k_F·mean_pump-buses (θ̇_l/ω_tol)²; the dependency on C enters only through
   W (W_W,C = 1). Pump buses = 4 load buses (4, 8, 16, 21, 1-based).
7. **Calibrated rates** (γ = 8e-3 s⁻¹; ρ_F = 1.5e-3, ρ_D = 1e-3, ρ_Rc = 4e-4, k_T = 0.3 …) are calibration
   choices (see `docs/parameters.md`), not data. With the initial γ = 4e-3 s⁻¹ the compromise became endemic at
   p⁰ ≤ 0.5 (no recovery), so γ was doubled (p_c = 0.387).
8. **Synthetic grids use f0 = 50 Hz** (case39: 60 Hz). Effect: scales M_g, D_g only; irrelevant for E5 timing.

## Solvers
9. **FD directional derivative in JFNK: ε = 100·√(ε_mach(1+‖y‖))/‖v‖** (factor 100 over the Knoll–Keyes
   default). Why: with the default the FD Jv was dominated by rounding of the large stiff entries (|λ| ≈ 1e5),
   GMRES stagnated (113–300 failures per run). Effect: failures dropped to ≈ 2 per run; ablation in
   `e4_ablations.csv` (factors 1, 10, 100, 1000).
10. **FSAL for stiffly accurate methods** (k₁ of the next step = solved last-stage derivative
    (Y_s − ψ_s)/(hγ) instead of f(y_n)). Why: for ESDIRK2 the explicit first stage f(y_n) amplified the
    Newton/GMRES residual of the previous step by the stiff Jacobian; ESDIRK2-JFNK at rtol 1e-3 returned a
    "successful" but wrong solution (max S error 0.5). Effect: all variants accurate; FSAL on/off ablation in
    `e4_ablations.csv`.
11. **Fill-reducing ordering MMD_AT_PLUS_A** for splu and spilu (scipy default COLAMD). Why: in the E5 pilot
    COLAMD gave 1.4–1.6× larger LU fill on the WS grids and spilu breakdowns ("Factor is exactly singular").
    Also: spilu breakdown → retry with drop tolerance ×1e-2 (twice), then exact LU (counted in stats).
    Effect: E2 was run with the earlier code (COLAMD ordering, no ILU escalation — E2 uses only
    SDIRK4-Newton); E1, E3 were rerun with the final code (E3 table identical to all printed digits),
    E4–E6 use the final code. The ordering is a pure permutation choice (same mathematics).
11b. **Adaptive ILU strengthening in JFNK(ILU)** (not in the experiment plan). If GMRES fails although the ILU was just
    built for the current (t, h), fill_factor is doubled (10 → 20 → 40 → 80 max) and drop_tol divided by 10,
    persistently, and the step is retried. Why: in the E5 pilot (N = 1000, k = 32, shared mode) the fixed
    ILU(drop 1e-4, fill 10) was too weak: 107 GMRES failures, 249 ILU refreshes, 117 s vs 5.1 s for Newton;
    with escalation the same run needed 1 failure (→ fill 20, drop 1e-5) and 7.5 s (pilot rows in
    `results/e5_pilot_runs.jsonl`; shared mode, not used for any reported timing). Effect: JFNK(ILU) is
    reported with this adaptive preconditioner in E4–E5 (escalation counts in the result files);
    JFNK without preconditioner is unaffected.
11c. **Absolute GMRES tolerance floor** (gmres_atol_factor = 0.1: stop when ‖res‖₂ ≤ 0.1·κ·√n in scaled
    variables, i.e. 10× below the Newton tolerance κ). Why: in the first exclusive E5 run (kept in
    `results/e5_runs_v1_gmres_atol0.jsonl`) JFNK(ILU) at N = 5000, k = 8 stalled at t = 0.3 s with 31 GMRES
    failures (round-off-level Newton residuals near the equilibrium cannot be reduced by 100× below the FD
    noise), which also triggered needless ILU strengthening. Shared-mode check (N = 5000, k = 8, t ≤ 900 s):
    without the floor t = 0.21 s reached in 62 s (23 failures); with it t = 900 s in 14 s (3 failures).
    Effect: E4 and the JFNK rows of E5 were rerun with the floor; Newton rows of E5 are from the first run
    (unaffected: no GMRES); all later E5 runs (completion round) use the floor.
12. **Physical readouts at solver step points; COI frequency/RoCoF from the dense output.** Hermite dense
    output between steps produced spurious θ̇_l (load-bus angle rates, fast modes) up to 0.17 rad/s vs 0.003 at
    step points; so nadir/line loading are computed at step points, RoCoF from the COI frequency (smooth).

## Experiments
13. **E2(c) Monte Carlo: 4 h horizon (not 6 h), rtol 1e-7 / atol 1e-10, 30 s comparison grid.** Why:
    compute budget (500 pairs × 4 variants × 2 runs = 4000 runs); the attack window ends at ≤ 2.5 h.
    Effect: recovery tails after 4 h not compared.
14. **E4 reference: scipy Radau rtol 1e-10 / atol 1e-12** (self-check vs rtol 1e-9 in `e4_solver_efficiency.json`).
15. **E5 grid set, caps and run sessions.** N ∈ {200, 1000, 2000, 3000, 5000, 20000} (no 50000) and for
    N = 20000 only k = 4 (21 grids instead of 20–24). Why: with a direct sparse LU the unattacked equilibrium
    of N = 20000, k = 4 (3 Newton iterations) already took 175 s in shared mode, and for k = 8 it was stopped
    after > 15 min (≈ 1.1 GB per LU). N = 2000 and 3000 were added in a completion round to fill the gap
    between n = 1501 and n = 7421 states in which the first switching threshold fell; k = 32 at N = 3000 was
    affordable and was kept. Wall-time caps per run: 90 s for SDIRK4-Newton, SDIRK4-JFNK(ILU), scipy BDF and
    scipy Radau; 20 s for JFNK without preconditioner (never competitive in the pilot: it reached 9–31 s of
    the 3600 s horizon in 30 s). Unfinished runs are reported as DNF with the simulated time reached; for
    Newton/JFNK(ILU) their "effective time" used for regret is a labelled step-based PROJECTION; JFNK without
    preconditioner and the scipy baselines are not projected (noprec crosses the quiet pre-attack phase,
    t < 600 s, within the cap and then stalls; scipy step sequences differ from SDIRK4's). Configurations
    where neither Newton nor JFNK(ILU) finished within the cap are excluded from the switching-rule fit and
    listed separately. Equilibria are computed once, untimed, and cached (`results/e5_cache/`); the reported
    wall time covers the time integration only. E5 sweeps (N, k) only; per-asset parameters are drawn per
    grid (seed 5), so k and the asset draw are confounded (one grid per configuration, no replicates).
    Run sessions (all exclusive, single-threaded BLAS, one subprocess per run; `results/e5_runs.jsonl`):
    (1) 15:10–15:30 Newton for N ∈ {200, 1000, 5000, 20000}; (2) 15:41–16:00 JFNK(ILU) and JFNK without
    preconditioner for the same N, after the GMRES floor (11c); (3) 17:04–17:40 N = 2000 and 3000 (all three
    SDIRK4 variants) and scipy BDF/Radau for all N ≤ 5000. Fill ratios and peak memory of unfinished runs are
    the values reached before the cap.
15b. **External baselines in E5 (scipy BDF and Radau)** — added in the completion round. They are driven step
    by step through scipy's OdeSolver API (`run_scipy_steps` in `src/solvers.py`), with the analytic sparse
    Jacobian returned as CSC (scipy then uses its own `splu` with default options, i.e. COLAMD ordering, not
    the MMD_AT_PLUS_A ordering of our Newton), the same rtol/atol, restarts at the same breakpoints, and the
    90 s cap checked inside f (every 16 evaluations) and after every step; a single long factorisation can
    therefore overshoot the cap (largest: 115 s, Radau at N = 5000, k = 32). Equal tolerances do not imply
    equal accuracy: E5 does not measure the error (on case39 in E4, BDF and SDIRK4-Newton at equal rtol gave
    errors of the same order).
16. **E5 tolerance rtol 1e-4, atol 1e-7** (not specified in the experiment plan).
17. **E6 timing protocol.** w = 1 is joblib `n_jobs=1` (in-process, no pickling); w ≥ 2 use a loky process
    pool that is warmed up (one dummy batch) before the timed loop, so pool start-up (5–7 s, reported
    separately in `e6_ensembles.json`) is excluded from the speed-up. One timing per w (no repeats), exclusive
    machine; threads per worker = 1. The speed-up is for embarrassingly parallel scenario-level
    parallelism; the per-step parallelism of the DIRK stages was not implemented (SDIRK stages are sequential).
18. **E6 criticality = OLS on asset indicators** (+ controls p0, τ_c, t0 in hours), percentile bootstrap
    (2000 resamples, seed 6) — a linear surrogate of a non-linear model, not a Shapley/Sobol' decomposition; the
    coefficient of an asset is its average marginal contribution to the total loss over the scenario mix.
    256 scenarios, 2–8 targets each, every asset targeted in 38–56 scenarios.

