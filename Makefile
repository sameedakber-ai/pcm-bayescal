# One command reproduces everything: `make all`.
# CFD results are cached under data/processed/cache/, so a fresh clone with the
# committed cache regenerates every figure without rerunning OpenFOAM.

UV      ?= uv
PCMCAL  := $(UV) run --frozen pcmcal
CONFIG  ?= configs/default.yaml
ARGS    := --config $(CONFIG)

.PHONY: all verify design simulate emulate sensitivity calibrate report check-docs test lint format sync clean-runs

all: verify simulate emulate sensitivity calibrate report check-docs

sync:
	$(UV) sync --frozen

verify: sync            ## E0: Stefan problem, mesh check, energy balance, end times
	$(PCMCAL) verify $(ARGS)

design: sync            ## write the training and holdout designs
	$(PCMCAL) design $(ARGS)

simulate: sync          ## CFD campaign (both modes): designs, holdouts, truths, snapshots
	$(PCMCAL) simulate $(ARGS)

emulate: sync           ## E1: GP emulators and holdout gate
	$(PCMCAL) emulate $(ARGS)

sensitivity: sync       ## E2: Sobol indices
	$(PCMCAL) sensitivity $(ARGS)

calibrate: sync         ## E3 twin experiment and E4 transfer
	$(PCMCAL) calibrate $(ARGS)

report: sync            ## figures, results/summary.json, docs/RESULTS_SUMMARY.md, README table
	$(PCMCAL) report $(ARGS)

check-docs: sync        ## README and RESULTS_SUMMARY numbers must match summary.json
	$(PCMCAL) check-docs $(ARGS)

test: sync              ## unit and integration tests (analytic backend, no OpenFOAM)
	$(UV) run --frozen pytest

lint: sync
	$(UV) run --frozen ruff check .
	$(UV) run --frozen ruff format --check .

format: sync
	$(UV) run --frozen ruff format .

clean-runs:             ## delete raw OpenFOAM run directories (the parsed cache is kept)
	rm -rf runs/
