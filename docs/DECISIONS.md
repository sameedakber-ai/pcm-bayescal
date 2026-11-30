# Decisions and deviations

Every default taken where the project specification left a choice open, and
every deviation from it, with the reason. Numbers quoted here from exploratory
runs are recorded so that the reasoning can be checked; the reported results
are in `docs/RESULTS_SUMMARY.md`.

## Environment

1. **OpenFOAM 12 (openfoam.org), Ubuntu 24.04 apt package `openfoam12`
   20250206, build `12-86e126a7bc4d`.** The ESI OpenFOAM v2412 conda-forge
   package was tried first because it installs without root, but its
   `solidificationMeltingSource` is isothermal only (a single `Tmelt`, no
   solidus/liquidus pair), so it cannot represent the mushy-range parameter
   dTm. It was not used.
2. **The fvModel is called `solidificationMelting` in OpenFOAM 12** (older
   releases called it `solidificationMeltingSource`). Keywords were checked in
   `src/fvModels/general/solidificationMelting/solidificationMelting.C`:
   `Tsol`, `Tliq`, `alpha1e`, `L`, `relax`, `thermoMode`, `rhoRef`, `beta`,
   `Cu`, `q`.
3. **Python 3.11 with uv**, versions pinned in `uv.lock`. scikit-learn GPs were
   adequate, so GPyTorch was not added. `threadpoolctl` (already a scikit-learn
   dependency) is declared explicitly because the CLI limits BLAS to one thread
   (item 18).
4. **3 concurrent serial runs** on a 2-core, 4-thread laptop CPU (Intel
   i7-6820HQ), as chosen by the user. Runs are not decomposed: the 2D cases are
   too small to gain from MPI.
5. **A thread pool drives the solver processes** instead of a Python process
   pool. Each run is an external `foamRun` process, so threads only wait on it;
   this also keeps per-run logging simple.

## Solver set-up

6. **Solver module `fluid` (`foamRun`) with constant density (`rhoConst`).**
   Buoyancy comes only from the Boussinesq source inside `solidificationMelting`
   (`rhoRef * g * beta * (T - T_f(alpha))`). Using the `Boussinesq` equation of
   state as well would count buoyancy twice, and a temperature-dependent density
   in a closed cavity makes the pressure equation incompatible with the
   all-wall boundaries.
7. **Units of Cu.** The `fluid` module solves the momentum equation for
   rho U, so the Carman-Kozeny sink `-Cu (1 - f)^2 / (f^3 + q)` has units
   kg/(m^3 s), the same as the mushy-zone constant in Fluent. (The OpenFOAM
   header lists 1/s, which applies to kinematic, incompressible solvers.)
8. **Tsol and Tliq are centred on Tm:** Tsol = Tm - dTm/2, Tliq = Tm + dTm/2.
   `alpha1e = 0`, so the liquid fraction is linear in T between them.
9. **Energy variable: sensible internal energy with Cv = cp** (incompressible
   liquid and solid, one set of properties for both phases as in the source
   property table). The solid conductivity equals the liquid one (0.18 W/(m K)).
10. **Pressure reference 0 Pa.** With p = 1e5 Pa and no flow (the 1D Stefan
    case), the p_rgh solver stalled at roundoff (1000 GAMG iterations per step,
    relative residual about 2e-3). The absolute level has no effect with
    constant density.
11. **Maximum time step 0.25 s.** `solidificationMelting` updates the liquid
    fraction once per time step from the previous temperature, so its error is
    first order in the time step. In the Stefan test (500 cells) a 1 s cap gave
    front errors of -1.8%, -1.0%, -0.6% at the three check times; 0.25 s gave
    -0.67%, -0.35%, -0.27%. Refining the mesh at a 1 s cap did not reduce the
    error (250 cells: -1.7%; 1000 cells: -1.8%), which identified the time step
    as the cause. The same cap is used for the cavity. This study is repeated
    in E0 (`stefan.dt_study`).
12. **Probes use cell-point interpolation** so that probe values do not jump
    between cells when the mesh changes.
13. **Implicit Euler in time, `limitedLinear` (energy) and `limitedLinearV`
    (momentum) convection**, Courant number 0.5.

## Verification (E0)

14. **Stefan problem.** Two-phase Neumann solution (solid initially subcooled
    at 23 degC, wall at 80 degC, equal properties in both phases), dTm = 0.1 K,
    a 0.1 m long domain with 500 cells (dx = 0.2 mm). The front position is the
    liquid volume divided by the cross-section. The far end is adiabatic; at the
    last check time the analytic solid temperature there differs from the
    initial value by about 1.3% of (Tm - Ti), so the semi-infinite assumption
    holds well.
15. **Cavity size W = H = 0.01 m instead of 0.04 m.** The mesh check
    (melting, theta = (6, 4.25 K), uniform meshes 36, 54 and 81 cells per side)
    did not converge to 3% in the larger cavities:

    | W = H | Ra (Th - Tm = 25 K) | t90 coarse / medium / fine (s) | change c-m, m-f |
    |---|---|---|---|
    | 0.04 m | 2.4e7 | 3909.1 / 4109.5 / 4373.1 | 5.1%, 6.4% |
    | 0.02 m | 3.1e6 | 1724.3 / 1799.0 / not run to the end | 4.2%, n/a |
    | 0.01 m | 3.8e5 | see E0 in RESULTS_SUMMARY | |

    At 0.04 m the differences grow with refinement, so the meshes are not in the
    asymptotic range; the thermal boundary layer (about H Ra^-1/4, 0.6 mm) spans
    about one cell even on the fine mesh. A finer mesh would put a run beyond the
    15 min budget (the 81 x 81 run already took 37 min). Shrinking the cavity
    lowers Ra by a factor 8 per halving, thickens the boundary layers relative to
    the cavity, and shortens the process time, which is the option the project
    specification allows. The 0.01 m cavity is still convection-influenced during
    melting. These exploratory runs are kept in `data/processed/exploration/`.
    The mesh-check end time is 1200 s (t90 is about 740 s).
16. **End-time sizing.** Instead of probing a few Sobol points, E0 runs the
    four corners of the parameter box with a long end time (3000 s melting,
    10000 s solidification) and sets the end time to 1.2 times the slowest
    corner t90, rounded up to 500 s: 1000 s for melting and 1500 s for
    solidification. The campaign then checks that at least 95% of the design
    runs reach the threshold.
    The campaign was started before the fine-mesh E0 run finished. The
    corner runs (which fix the end times) and the coarse and medium mesh runs
    (which already showed coarse within 3% of medium) were complete; the fine
    run only adds the Richardson estimate and the medium-to-fine difference.
    `make verify` was rerun at the end so that `results/e0/e0.json` reflects the
    final configuration.

16a. **The fine-mesh E0 run exceeds the 15 min per-run budget** (about one
    hour). It is a one-off verification run; every campaign run uses the
    coarse mesh and takes about a minute.

## Emulator (E1)

17. **Standardisation per output column** (each signal at each sample time),
    with a floor on the divisor (0.001 for f_l, 0.05 K for temperature) for
    columns that barely vary. A first version scaled each signal by one pooled
    standard deviation; on the analytic test backend PCA then under-weighted
    late times, where all runs are close together, and the per-time R^2 fell to
    0.86 even though NRMSE was 0.2%.
18. **Direct GP prediction and single-threaded BLAS.** Prediction uses the
    stored Cholesky factor (identical to `GaussianProcessRegressor.predict` to
    roundoff; tested). With BLAS threads competing with the OpenFOAM processes,
    scikit-learn's predict took about 19 ms per call for 32 points; the direct
    form takes about 0.2 ms.
19. **Gate definitions.** R^2 "averaged over time" is the mean over the 25
    sample times of the across-holdout R^2, skipping times where the CFD values
    vary by less than the floor in item 17 (R^2 is undefined there). NRMSE is
    the RMSE over all holdout points and times divided by the range of the CFD
    values. The pooled R^2 is also reported.
20. **Runs that never reach the t90 threshold** are kept for the series
    emulator and dropped from the t90 emulator.
21. **Truncation variance.** The variance lost by PCA truncation (mean squared
    training reconstruction residual per output) is added to the predictive
    variance.
22. **Expected optimiser warnings are silenced.** scikit-learn warns when a
    hyperparameter sits on a bound (typically the white-noise level at its lower
    bound for smooth data). The fitted kernels are written to `results/e1/`.

## Calibration (E3, E4)

23. **emcee walkers start uniformly over the prior box** (overdispersed). Burn-in
    is 5 tau. R-hat is computed with ArviZ treating the 32 walkers as chains;
    walkers of an ensemble sampler are not independent, so it is indicative.
24. **The 90% credible region of each parameter is the equal-tailed marginal
    interval.** The 2D highest-density region from the grid is also reported.
25. **Closing the loop uses the posterior mean.**
26. **Predictive-check flag.** The transfer check is flagged when fewer than
    75% of the observations fall inside the 90% posterior predictive band
    (nominal 90% minus a slack of 15 points). This threshold was set before the
    solidification results were seen.
27. **E4 also runs the CFD** at the melting posterior mean in solidification
    mode, and at the solidification posterior mean, so the reported t90 errors
    are CFD values, not only emulator predictions.

27a. **Robustness of the E4 flag.** Because the observed coverage (71%) is
    close to the 75% threshold, E4 also re-draws the observation noise 50 times
    with the posteriors held fixed and reports the spread of the coverage and
    how often the flag fires. This is an addition to the specification, not a
    replacement for the pre-set gate.

## Sensitivity (E2)

28. **SALib `sample.sobol` (Saltelli scheme), N = 4096, first and total order
    only**, 200 bootstrap resamples for the confidence intervals.

## Process

29. **Interrupted runs are adopted.** A run directory is named by the content
    hash of its inputs, so a run that finished after its driver was stopped is
    parsed instead of repeated, and a run still writing its log is waited for.
    This was used once, when E0 was restarted with a different production mesh
    while the fine-mesh run was in progress.
29a. **Reproducibility check.** `make all` on a fresh clone (with the
    committed cache) reran no CFD and reproduced every result file except the
    measured emulator timings (wall-clock measurements, which vary slightly
    between runs); the README and RESULTS_SUMMARY were byte-identical.

## Scope

30. **No real-data case (E5).** No OpenFOAM case files or experimental data
    were supplied, so E5 was not attempted.
31. **The optional third parameter (latent-heat scale) was not added.** It
    would need a new three-parameter campaign (about 90 more runs) and changes
    to the posterior figures and grid check, which are written for two
    parameters. `build_context` already accepts a parameter named `Lscale`, but
    this path is untested in the CFD and is not used.
32. **A "Findings" section was added to the README** between the gate table
    and the pipeline diagram, to discuss the sensitivity indices, the
    identifiability of dTm and the transfer result.
