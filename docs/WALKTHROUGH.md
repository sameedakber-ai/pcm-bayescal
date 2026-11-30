# Walkthrough

A guided tour of the code and of the reasoning behind it, in the order the
pipeline runs. Read it with the code open. Equations are in
[METHODS.md](METHODS.md); choices and their reasons in
[DECISIONS.md](DECISIONS.md); numbers in
[RESULTS_SUMMARY.md](RESULTS_SUMMARY.md).

## 0. The shape of the problem

The question is: given time series that a thermocouple-like probe and a
melt-fraction measurement would give, which values of the two uncertain
enthalpy-porosity parameters (log10 Cu, dTm) are consistent with them, and how
sure can we be? Each CFD run takes minutes, and a posterior needs about 10^5
model evaluations, so the CFD model is replaced by a statistical emulator
trained on a few dozen runs. Everything else follows from that.

Because the observations are synthetic, the true parameters are known. That
turns every step into a test: does the emulator reproduce unseen runs, does
the posterior contain the truth, does the CFD at the posterior mean fit the
data?

## 1. Configuration: `configs/default.yaml`, `src/pcmcal/config.py`

Every number lives in the YAML file. `config.py` turns it into frozen
dataclasses and refuses unknown or missing keys (`_build`), so a typo cannot
silently fall back to a default. `validate` checks cross-field consistency,
for example that the true parameters lie inside the prior and that a heating
wall is hotter than the melting point. Read the YAML once from top to bottom:
it is the most compact description of the whole study.

## 2. The CFD model: `cases/`, `src/pcmcal/simulators/openfoam.py`

`cases/cavity_template/` is an ordinary OpenFOAM 12 case in which some values
are Jinja2 placeholders (`{{ T_sol }}`, `{{ Cu }}`, ...). Things to check:

- `constant/fvModels`: the `solidificationMelting` model. This is the
  enthalpy-porosity method. Cu multiplies the Carman-Kozeny sink; Tsol and
  Tliq set the mushy range.
- `constant/physicalProperties`: constant density. Buoyancy comes from the
  Boussinesq term inside `solidificationMelting`, not from the equation of
  state (DECISIONS item 6).
- `system/controlDict`: function objects write the volume-averaged liquid
  fraction and temperature, the probe temperatures and the wall heat flow at
  every time step. Nothing reads full fields except the snapshot figure.
- `cases/stefan1d_template/` only replaces `blockMeshDict`; the 1D case uses
  the same physics files, so the verification tests the production set-up.

In `openfoam.py`:

- `build_context` is a pure function from (config, theta, mode) to template
  values. Unit conversions happen here and only here (degC to K,
  Cu = 10^log10Cu, Tsol/Tliq from Tm and dTm).
- `render_case` fills the templates (StrictUndefined: a missing value is an
  error, which a test checks).
- `cache_key` hashes everything that can change a result, including the
  template file contents. A changed template invalidates every cached result.
- `run` returns a cached result, adopts a finished run directory, or runs
  `blockMesh` and `foamRun`, then `_parse` reads `postProcessing/`, computes
  t90 at full time resolution, checks the energy balance, and resamples the
  series onto a fixed grid for storage.

`src/pcmcal/postprocess.py` holds the parsers and the pure numerical helpers
(`crossing_time`, `energy_balance`). Its tests run on real OpenFOAM output
stored in `tests/fixtures/`.

`src/pcmcal/simulators/analytic.py` is a closed-form imitation used only by
the tests, so that the statistics can be tested in seconds without OpenFOAM.

## 3. Verification first: `experiments/e0_verify.py`, `verification.py`

Before trusting any emulator, the solver itself is checked:

- **Stefan problem.** `neumann_lambda` solves the transcendental equation of
  the two-phase Neumann solution; the OpenFOAM front is the liquid volume per
  unit area. Agreement within 2% means the latent-heat bookkeeping is right.
  The time-step study shows why the time step is capped: the liquid fraction
  is updated explicitly, once per step.
- **Mesh check.** `mesh_study` computes relative differences, the observed
  order and a Richardson estimate. The coarsest mesh whose t90 is within 3% of
  the next finer one becomes the production mesh.
- **Energy balance.** Heat in through the wall against the change in sensible
  plus latent energy. With implicit Euler the flux written at the end of a
  step is the flux the step used, so the sum is exact up to solver tolerance.
- **End times** come from runs at the four corners of the parameter box.

## 4. The campaign: `experiments/campaign.py`, `runner.py`, `design.py`

`design.py` draws scrambled Sobol points (32 training, 10 holdout from another
seed). `campaign.py` lists every run (designs, holdouts, the two synthetic
truths, the snapshot runs) and `runner.py` executes them three at a time with
one retry. Failed runs are recorded, not hidden; the batch fails if fewer than
90% succeed. Parsed results go to `data/processed/cache/` and are committed.

## 5. Emulators: `emulator.py`, `experiments/e1_emulator.py`

Read `SeriesEmulator.fit`. Each run gives 100 numbers (4 signals x 25 times).
Standardising each column and taking an SVD finds a few directions that
capture almost all the variation across the design; a GP is fitted to the
score on each direction. Two details matter for honest uncertainty:

- `predict` maps the component variances back to every output, and adds the
  variance lost by truncating the PCA.
- The white-noise term in the kernel is part of the predictive variance.

`e1_emulator.run_mode` fits, scores on the holdout (`holdout_scores`), and if
the gate fails, adds 8 runs where the emulator is least certain
(`select_refinement`), at most 3 times. The gate metrics are defined in
DECISIONS item 19.

## 6. Sensitivity: `sensitivity.py`, `experiments/e2_sensitivity.py`

Sobol indices answer "what fraction of the output variance over the prior
box is due to each parameter (S1), including its interactions (ST)?". They
are computed on the emulator mean, which costs milliseconds for the 16384
evaluations needed. Read the E2 numbers with the physics in mind: in melting,
natural convection in the liquid carries most of the heat, and Cu only acts
in the mushy zone; in solidification, conduction through the growing solid
layer dominates.

## 7. Calibration: `calibration.py`, `experiments/e3_twin.py`, `e4_transfer.py`

`log_likelihood` is short and worth reading line by line: the variance of
each residual is the observation noise plus the emulator variance, so the
sampler cannot exploit regions where the emulator is unsure. `run_mcmc` runs
emcee until the chain is 50 autocorrelation times long. `grid_posterior`
evaluates the same posterior on a 200 x 200 grid; with two parameters this is
the exact answer up to grid resolution, so it checks the sampler.

`e3_twin.run` is the twin experiment: observations from a CFD run at the true
parameters plus noise, posterior, then the CFD rerun at the posterior mean
("closing the loop") to check that the emulator did not mislead the
calibration.

`e4_transfer.run` reuses the melting posterior for solidification. The
posterior predictive check (`predictive_summary`, `band_coverage`) asks: if
the model and parameters were right, about 90% of the observations would fall
inside the 90% band. A much lower fraction flags that the melting-calibrated
model does not describe the solidification data. Calibrating on the
solidification data then shows whether the model can fit it with different
parameters.

## 8. Reporting: `experiments/report.py`, `plotting.py`

`build_summary` collects every gate into `results/summary.json`. The README
table, the headline paragraph and `RESULTS_SUMMARY.md` are rendered from that
file, and `make check-docs` re-renders them and fails on any difference, so
the documents cannot drift from the results.

## 9. Reading order for a first pass

1. `configs/default.yaml`
2. `cases/cavity_template/constant/fvModels` and `src/pcmcal/simulators/openfoam.py`
3. `src/pcmcal/experiments/e0_verify.py` with `src/pcmcal/verification.py`
4. `src/pcmcal/emulator.py`
5. `src/pcmcal/calibration.py`
