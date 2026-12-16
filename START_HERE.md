# Edge stability workflow — start here

Distribution snapshot: 16 December 2026.

## Included versions

| Script | Version | Role |
| --- | --- | --- |
| `edge_mhd.py` | 5.4 | Prepare inputs; run and resume the HELENA/MISHKA worker pool |
| `extract_data.py` | 4.4 | Extract pressure, pedestal-current fraction, and stability results |
| `plot_edge_stability.py` | 1.2 | Plot growth rates and dominant toroidal modes; mark the experimental case |

Keep the three scripts together. The driver imports shared diagnostic and
parsing functions from the extractor. The [full workflow guide](docs/WORKFLOW.md) contains the
configuration, restart, retry, and plotting documentation.

## What the workflow calculates

Each scan point changes the pressure/current input multipliers, runs HELENA,
and then runs the configured MISHKA-1 toroidal-mode scan on that equilibrium.
The extracted plot coordinates are the pedestal-top pressure and the current
inside the pedestal divided by total plasma current.

The supplied configuration uses direct interpolation in `s` at
`s_ped_top = 0.95`, with `psi_ped_top = null`. Both pressure and current use
the printed `S` column at zero-based index 2. Pressure comes from the physical
`R[m], PSI, S, P[Pa], Ne, Te, Ti` data table, at index 3; its printed header
may omit `PSI`. The default pressure units are Pa.

The supplied scan is 21 by 21 (441 equilibria). The MISHKA template contains
14 selected toroidal mode numbers: 1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 30,
40, and 50. Change the namelists and scan settings before preparation when
using a different equilibrium or mode set.

## Requirements and local setup

- Python 3.9 or newer; Linux/POSIX for the pool driver.
- Working HELENA and MISHKA-1 executables and their runtime libraries.
- NumPy and Matplotlib for plotting. The driver and extractor use Python's
  standard library. SciPy and pandas are not required.

If needed, install the plotting dependencies in your Python environment:

```bash
python3 -m pip install numpy matplotlib
```

Clone or download this repository and change into its root directory. Edit the executable
paths in `scan_config.json` and adapt the supplied namelists to your case.
Adapt the Slurm account, partition, CPU/memory request, time limit and module
setup in `job_master` to your cluster. The included entries come from the
original computing environment. The wrapper also accepts `EDGE_MODULE_SETUP`
or `EDGE_SKIP_MODULES=1`; see the [workflow guide](docs/WORKFLOW.md).

The default pool allocation is one node, one Slurm task, and 32 CPUs per task.
Its workers launch independent serial HELENA/MISHKA calculations. To use
several allocations, follow the Slurm-array instructions in the [workflow guide](docs/WORKFLOW.md).

## New scan: prepare, run, extract, plot

Run from the directory containing the scripts:

```bash
python3 edge_mhd.py prepare --config scan_config.json --root scan
sbatch --cpus-per-task=32 job_master scan
```

After the batch job has finished:

```bash
python3 extract_data.py --root scan --config scan_config.json
python3 plot_edge_stability.py --root scan
```

Extraction writes `data.csv`, `modes.csv`, `data.json`, and `data.txt` under the
scan directory. Plotting reads the CSV and writes `edge_stability.png` and
`edge_stability.pdf`. The horizontal axis is pedestal pressure; the vertical
axis is `I_ped/I_p`. Stable regions are white. The `FPI=1, FCUR=1` case receives
an experimental star when that point and its physical coordinates are present.

To display pressure in kPa:

```bash
python3 plot_edge_stability.py --root scan --pressure-scale 0.001 --pressure-unit kPa
```

## Resume and refresh

Submitting the same job again reuses successful solver stages and retries
unfinished or failed work. After a run or resume, rerun extraction before
plotting to refresh the CSV.

HELENA mapping retries are configurable; missed-node diagnostics are checked
in the final-equilibrium portion of each output stream. The [workflow guide](docs/WORKFLOW.md) explains
which errors trigger retries and which errors remain fatal.

A different grid or different input templates require a new scan root. Runtime
or extraction overrides for a prepared scan are documented in the [workflow guide](docs/WORKFLOW.md).

## Apply the latest extraction settings to an older completed scan

The included small override file selects direct `s=0.95` extraction and the
physical pressure table in Pa without replacing your other saved settings:

```bash
python3 extract_data.py --root scan --config pressure_extraction_patch.json
python3 plot_edge_stability.py --root scan
```

Use the updated extractor. Remove any older `--psi-ped-top` argument; the
patch supplies the desired `s_ped_top`. This override file is for extraction,
not for preparation or pool submission. Continue passing it on subsequent
extractions, or merge its settings into your full configuration and pass that
configuration explicitly. These commands reuse existing solver outputs.

## Demonstration without solver executables

The examples directory contains synthetic data and example PNG/PDF figures.
These demonstrate plotting behavior and are not HELENA/MISHKA simulation results.

```bash
python3 plot_edge_stability.py --csv examples/synthetic_scan.csv \
  --pressure-scale 0.001 --pressure-unit kPa \
  --title "Synthetic demonstration - not scan results" \
  --output examples/edge_stability_example
```

## Validation included

The package includes 83 automated checks for extraction, pool/retry behavior,
pedestal-coordinate settings, and plotting. These passed at the latest code
update. To run them in an environment with the plotting dependencies:

```bash
python3 -m unittest discover -s tests -v
```

This repository starts from the distribution dated 16 December 2026.
The HELENA and MISHKA executables are installed separately. The
[meeting slides](docs/slides/edge_stability_workflow_slides_2026-12-16.pdf)
provide a short functionality overview.
