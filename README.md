# Edge stability workflow

Python 3 tools to calculate and plot H-mode pedestal stability diagrams using
**HELENA equilibria and MISHKA-1 ideal-MHD stability calculations**.
Independent cases run in a worker pool within a single Slurm allocation, with
checkpoints for resuming calculations and configurable retries for HELENA mapping
failures in the final equilibrium.

The plotted coordinates come from the calculated equilibrium:

- **Pedestal-top pressure**, in Pa by default.
- **Pedestal current / total plasma current**, `I_ped / I_p`.

The supplied settings interpolate directly in HELENA's printed `S` column at
`s = 0.95`. The input multipliers `FPI` and `FCUR` select the scan cases; they
are not the physical plot axes. The experimental reference case normally has
`FPI = FCUR = 1` and is marked by a star at its extracted physical coordinates.

## Start here

- [Quick-start guide](START_HERE.md)
- [Full configuration, execution, extraction and plotting guide](docs/WORKFLOW.md)
- Meeting slides: [PDF](docs/slides/edge_stability_workflow_slides_2026-12-16.pdf)
  and [editable PowerPoint](docs/slides/edge_stability_workflow_slides_2026-12-16.pptx)

The initial repository snapshot contains driver **5.4**, extractor **4.4**, and
plotter **1.2**, from the distribution dated 16 December 2026.

## Requirements and local setup

Use Python **3.9 or newer** and Linux/POSIX for the pool driver. Install HELENA,
MISHKA-1 and their runtime libraries on the calculation machine; those executables
are separate from this repository. The driver and extractor use Python's standard
library. Plotting additionally requires NumPy and Matplotlib:

```bash
python3 -m pip install -r requirements.txt
```

Before submitting a calculation, edit executable paths in `scan_config.json`,
adapt the namelists to your equilibrium, and review the Slurm account, partition,
resource requests and module setup in `job_master`. The supplied account
`FUPA2_MHDnoELM`, partition `dcgp_fua_prod` and Intel module versions belong to the
original computing environment. Alternative module setup is documented in the
[workflow guide](docs/WORKFLOW.md#3-submit-one-pool).

The supplied grid has **21 × 21 = 441 equilibria**. The MISHKA template contains
14 selected toroidal mode numbers:
`1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 30, 40, 50`.
The mode set is configurable; it does not automatically include every integer
mode through 100.

## Prepare, run, extract, plot

Run these commands from the repository root, keeping the three Python scripts
together:

```bash
python3 edge_mhd.py prepare --config scan_config.json --root scan
sbatch --cpus-per-task=32 job_master scan
```

After the batch job finishes:

```bash
python3 extract_data.py --root scan --config scan_config.json
python3 plot_edge_stability.py --root scan
```

The default pool allocation is **one node, one Slurm task, and 32 CPUs per task**.
Each worker launches serial HELENA and MISHKA processes for one case. To use
several allocations, follow the
[Slurm-array instructions](docs/WORKFLOW.md#optional-several-smaller-pool-allocations).

Resubmitting the same job reuses valid successful solver stages and retries
failed or unfinished stages. See the
[resume instructions](docs/WORKFLOW.md#4-resume-and-collect) for the
`--retry-incomplete` option when a cached MISHKA execution needs another search.
**Rerun extraction before plotting** to refresh `data.csv`. A changed scan grid
or changed input templates requires a new scan root.

## Plotting example

The example below uses **synthetic demonstration data, not HELENA/MISHKA results**.
It shows maximum growth rate, dominant toroidal mode, white stable regions,
unavailable cases and the reference star.

![Synthetic edge stability plotting example](examples/edge_stability_example.png)

Reproduce the example without installing the numerical executables:

```bash
python3 plot_edge_stability.py --csv examples/synthetic_scan.csv \
  --pressure-scale 0.001 --pressure-unit kPa \
  --title "Synthetic demonstration - not scan results" \
  --output examples/edge_stability_example
```

For each configured mode, a completed, parseable search with no accepted
converged positive root is classified as stable under this workflow's
convention. Failed or unavailable calculations remain flagged. Growth-rate
normalization follows the solver/extractor convention and should be checked for
the particular numerical executable. The [full guide](docs/WORKFLOW.md) explains
the status fields and interpolation limits.

## Repository contents

| File or directory | Purpose |
| --- | --- |
| `edge_mhd.py` | Prepare inputs; run and resume the worker pool |
| `extract_data.py` | Extract physical axes, growth rates and status tables |
| `plot_edge_stability.py` | Plot growth-rate contours and dominant toroidal modes |
| `scan_config.json` | Scan, solver, retry and extraction settings |
| `pressure_extraction_patch.json` | Apply direct-`s` extraction to older completed scans |
| `job_master` | Single-node Slurm submission template, with array support |
| `helena_namelist`, `mishka_namelist` | Numerical input templates |
| `tests/` | Synthetic-output and mock-executable software checks |
| `examples/` | Synthetic CSV and example plots |
| `docs/` | Full workflow documentation and meeting slides |

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The initial snapshot includes 83 software checks. These exercise extraction,
pool and retry behaviour, pedestal-coordinate settings, and plotting using
synthetic outputs and mock executables. They do not establish numerical agreement
with HELENA or MISHKA. Validate a small scan with your numerical executables before
increasing the grid or worker count.

