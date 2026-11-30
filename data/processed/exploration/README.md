# Exploratory runs (not used by the pipeline)

Parsed results of runs made while setting up E0 (synthetic OpenFOAM data).
They are kept so that the reasoning in `docs/DECISIONS.md` (items 11 and 15)
can be checked. `runs.csv` lists them; the JSON files have the full records.

| Runs | Cavity | Purpose |
|---|---|---|
| mesh `coarse`, `medium`, `fine`, end 5000 to 12000 s | 0.04 m | first mesh check and corner probes; not converged |
| mesh `n36`, `n54`, end 2500 s | 0.02 m | second mesh check; 4.2% coarse to medium |
| mesh `n36`, `n54`, end 1200 s | 0.01 m | third mesh check (repeated by E0 under the final names) |
| `stefan` | 1D | time-step and mesh sensitivity of the Stefan problem (250 and 1000 cells, other time steps and mushy ranges) |

The 0.02 m fine-mesh run was stopped before the end and has no record.
