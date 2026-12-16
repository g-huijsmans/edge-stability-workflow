# HELENA–MISHKA pedestal stability scan: Python 3 and a worker pool

The scan runs independent **HELENA equilibrium → MISHKA mode scan** cases inside
one Slurm allocation. A Python controller starts at most the selected number of
cases concurrently and gives each free worker the next case. The numerical
executables remain separate, serial processes.

The supplied grid still has 21 pressure-control values and 21 current-control
values: 441 cases. The original MISHKA namelist contains
`n = 1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 30, 40, 50`.
This update does not automatically add modes up to 100 or introduce an adaptive
grid.

## Files and requirements

- `edge_mhd.py`: prepare the case manifest and run or resume its worker pool.
- `job_master`: single-node Slurm submission template, also supporting a small
  array of independent pools.
- `extract_data.py`: extract physical coordinates and mode results.
- `plot_edge_stability.py`: plot growth-rate contours and dominant toroidal modes
  from the extracted CSV.
- `scan_config.json`: scan, executable, validation, and extraction settings.
- `pressure_extraction_patch.json`: update an existing scan to direct `s=0.95`
  extraction with pressure in Pa.
- `helena_namelist`, `mishka_namelist`: the supplied numerical input templates.
- `tests/`: synthetic-output and mock-executable checks.

Use Python 3.9 or newer. The controller and extraction use the Python standard
library; they do not require NumPy or SciPy. HELENA and MISHKA executables and
their runtime libraries must be installed on the calculation machine.
The pool runner targets Linux/POSIX compute nodes and uses per-case file locks.
Only the plotting script additionally needs NumPy and Matplotlib. It can run on
your own computer after copying `data.csv`; it does not need the numerical
executables or access to the scan's case directories.

## 1. Configure the scan

Unpack the complete directory, change into it, and edit `scan_config.json`.
Review the grid, executable paths, and extraction settings. The default executable
locations follow the original job script:

```text
$HOME/helena/hel12a/hel12a
$HOME/mishka/mishka1_fast
```

For this scan the pedestal top is specified directly as `s_ped_top: 0.95`,
with `psi_ped_top: null`. The extractor reads the `S` columns of the pressure
and enclosed-current tables and interpolates directly in `s`. It does not
square those values or the pedestal location on this path. The same
pedestal-top surface is used for both axes:

\[
p_\mathrm{ped}=p(s_\mathrm{top}),\qquad
f_{I,\mathrm{ped}}=\frac{I_p-I_\mathrm{enc}(s_\mathrm{top})}{I_p},
\qquad s_\mathrm{top}=0.95.
\]

Here `I_enc` is the enclosed toroidal current. The extractor interpolates the
pressure and current tables numerically. Confirm the table headings, column
indices, and whether their coordinate is `psi` or `s = sqrt(psi)` against an
actual output from your code version. The pressure defaults select the physical
`R[m], PSI, S, P[Pa], Ne, Te, Ti` profile table. Some HELENA output headers omit
the `PSI` label although its data column is present. The extractor reads `S`
at index 2 and pressure at index 3, preserving the pressure values in pascals.
The current table uses `S` at index 2 and enclosed current at index 8. Other
output formats remain configurable.

For a scan intentionally specified in normalized poloidal flux, set
`psi_ped_top` and leave `s_ped_top` null. Only one may be set. Extraction uses
the selected coordinate for interpolation and converts profile coordinates
only when their configured type differs from it. Existing `psi_ped_top`
configurations retain their poloidal-flux meaning. Preparing and running cases
is also permitted with both locations null; extraction then needs
`--s-ped-top` or `--psi-ped-top`. Supplying the location later does not require
rerunning the equilibria. Driver 5.4 accepts the new `s_ped_top` setting.

For a small first scan, set `n_pressure` and `n_current` to a small number such
as 3. The controls `fpi_start`, `fpi_end`, `fcur_start`, and `fcur_end` define the
two scan ranges. Use a separate scan directory for a different prepared grid.

The default HELENA checks expect a `FINAL ITERATION` marker and a final `REST`
residual no larger than `1e-6`, in addition to successful process completion,
absence of recognised fatal diagnostics, and a nonempty coupling file. Check
`helena_success_pattern`, `helena_residual_tolerance`, and the other validation
settings against the output of your executable before the full scan.

Review the account, module versions, partition, memory, and walltime in
`job_master`. The template keeps the original module names in an editable block,
requests 32 CPUs, and selects `dcgp_fua_prod`. Its two-hour limit is a starting
resource request, not a prediction of scan duration.

## 2. Prepare inputs without submitting jobs

From the package directory:

```bash
python3 edge_mhd.py prepare --config scan_config.json --root scan
```

This generates a manifest and deterministic case directories. It does not submit
441 individual jobs. Each case has its own generated namelists and working
files, so fixed Fortran filenames such as `fort.10` and `fort.20` cannot collide
between concurrent cases.

## 3. Submit one pool

```bash
sbatch --cpus-per-task=32 job_master scan
```

The controller runs up to 32 cases concurrently within that allocation. When a
case finishes, another starts. One case runs HELENA first and its complete
configured MISHKA namelist afterwards. Choose a worker count that fits both the
allocated cores and the sum of peak per-case memory requirements. The script
limits OpenMP and common numerical-library thread counts to one per executable.

Submit from the directory containing the Python scripts. Slurm runs a spooled
copy of the batch script, so the template locates the project through
`SLURM_SUBMIT_DIR`. Set `EDGE_PROJECT_DIR` to an absolute project path if you
submit from another directory. Relative scan paths are interpreted from the
submission directory.

Useful overrides include:

```bash
# Different allocation size and time limit; choose an appropriate memory request.
sbatch --cpus-per-task=16 --time=04:00:00 job_master scan

# Fewer concurrent cases than allocated CPUs, for example when memory limits you.
EDGE_WORKERS=16 sbatch --cpus-per-task=32 job_master scan

# Use an environment setup script instead of the module block.
EDGE_MODULE_SETUP=/absolute/path/setup.sh sbatch job_master scan

# Use an environment already prepared in the submission shell.
EDGE_SKIP_MODULES=1 sbatch job_master scan
```

Additional arguments after the scan directory are passed to `edge_mhd.py run`.
For example:

```bash
sbatch job_master scan --mishka-exe /absolute/path/mishka1_fast
```

`--timeout-seconds` limits the duration of each executable invocation.
`--time-budget-seconds` makes the controller stop starting new cases when its
run budget is exhausted. Choose that budget below the allocation walltime and
leave enough time for active cases to finish. These settings are optional;
checkpoints allow a later submission to continue unfinished work.

Pool exit codes are 0 for resolved requested coverage, 1 for a failed stage or
configuration, 2 for incomplete/locked/not-started cases, and 130 after an
interrupt. An exit code of 2 does not discard successfully executed stages.
Inspect per-case `status.json`, attempt logs, and `run_summary_*.json` for details.

For a local calculation or an existing suitable compute allocation, the driver
can also be invoked directly:

```bash
python3 edge_mhd.py run --root scan --workers 4
```

Do not run a large pool on a cluster login node. The pool uses one node; increasing
the Slurm node count does not distribute its subprocesses over extra nodes.

## Optional: several smaller pool allocations

```bash
sbatch --array=0-6%2 --cpus-per-task=16 job_master scan
```

This creates seven allocations, with at most two running at once. Each element
handles a disjoint part of the manifest, about 63 of the 441 cases. Each active
allocation runs up to 16 of its cases concurrently. Use a contiguous array
starting at zero; the template checks this requirement.

The corresponding explicit driver arguments are:

```bash
python3 edge_mhd.py run --root scan --workers 16 --chunk-count 7 --chunk-index 0
```

Array grouping reduces the number of allocated jobs while retaining more than
one allocation when useful. `--array=0-440` with one case per element would still
create 441 scheduled case jobs.

## Automatic HELENA retries for missed mapping nodes

Driver version 5.3 retries a HELENA stage when its final-equilibrium output
reports `node missed`, `missed node`, or `node not found` (case insensitive).
The latter includes `FATAL NODE NOT FOUND`. **Only messages after
the last `FINAL ITERATION` marker are considered.** Missed nodes reported during
earlier iterations do not reject an otherwise valid final equilibrium or trigger
a mapping retry.

The check reads `fort.20`, `stdout.log`, and `stderr.log` independently. Each
stream must contain its own `FINAL ITERATION` marker before a missed-node message
can trigger a retry; file concatenation is not used to infer execution order.
A marker in `fort.20` therefore cannot make an earlier stdout/stderr warning
appear to belong to the final iteration. The marker is case insensitive and
allows whitespace between its two words. If it occurs more than once, only the
section after the last occurrence in that file is checked.

The check includes runs that return exit code zero and leave a nonempty mapping
file. Other execution, fatal-error, required success-marker, mapping-file, and
residual checks still apply. In particular, a run with no required final marker
still fails normal convergence validation; an early missed-node warning alone
does not make it eligible for a mapping retry. The HELENA [installation and user guide, section 3.7](https://www.differ.nl/sites/default/files/attachments/biblio/RR96-228.pdf)
identifies this diagnostic as a mapping failure and suggests changing the grid.

### Mapping messages containing the word FATAL

Version 5.2 still had a second, generic fatal-error check that searched the
complete logs. For example, an early `FATAL NODE NOT FOUND` could bypass the
corrected missed-node check and reject a clean final equilibrium. The extractor
also had its own whole-file fatal check. The `FATAL NODE NOT FOUND` wording is
present in the REMESH routine of the [HELENA-derived EPFL/LUKE source](https://spcit.epfl.ch/luke/LUKE/Project_DKE/Modules/Helena/MEX/Source/helmex77.html).
That source identifies a supported diagnostic variant; it does not establish
which message appeared in any particular user's run.

Driver 5.3 and extractor 4.2 or newer share the corrected HELENA diagnostic policy. A
recognised mapping-node fatal message before that stream's last final marker
does not reject the final result. In a secondary stdout/stderr log without its
own marker, that mapping-only message cannot establish a final mapping failure;
it is ignored only when `fort.20` establishes a final section. The remaining
convergence, mapping-file, and execution checks must still pass.

This exception is deliberately limited to an identifiable mapping diagnostic on
the same line. Unrelated `FATAL` messages, separate generic fatal banners,
multiple fatal messages on one line, and Fortran/runtime/segmentation errors
remain failures. A `FATAL` token must introduce the actual mapping description,
for example `FATAL ERROR: NODE MISSED`; an unrelated fatal message elsewhere on
the same line is not suppressed. MISHKA's fatal-error classification is retained.
Errors now include the matching output filename, one-based line number, and
actual diagnostic text, so inspecting `helena_output` alone is no longer needed
to infer a message that may have come from stdout or stderr.

### Retry settings

The original input is tried first. Two settings control the automatic sequence:

- `helena_nrmap_step`: positive integer spacing between the mapping resolutions.
- `helena_max_retries`: number of additional attempts after the original attempt;
  zero disables retries.

Offsets alternate below and above the original value: `-step, +step, -2*step,
+2*step, ...`. The supplied configuration sets a step of 2 and six retries, so
the supplied namelist gives:

| Attempt | NRMAP | NPMAP |
| --- | ---: | ---: |
| Original | 401 | 513 |
| First retry | 399 | 513 |
| Second retry | 403 | 513 |
| Third retry | 397 | 513 |
| Fourth retry | 405 | 513 |
| Fifth retry | 395 | 513 |
| Sixth retry | 407 | 513 |

The first successful attempt ends the retry sequence. If all attempts report
the missed-node error after the final-iteration marker, the case fails and
MISHKA is not started. Other errors,
timeouts, and interruptions do not trigger this mapping retry. Every retry
uses the same pool worker and Slurm allocation, so it creates no extra batch
job. The per-executable timeout applies separately to each attempt.

Add these top-level entries to your existing `scan_config.json`, replacing the
old explicit `helena_mapping_retry_offsets` list with `null`:

```json
"helena_nrmap_step": 2,
"helena_max_retries": 6,
"helena_mapping_retry_offsets": null
```

The maximum number of HELENA executions is therefore seven for each newly
executed stage: one original attempt plus at most six retries. Every offset is
relative to the prepared namelist, not the previous attempt. On startup the
driver prints the effective retry count and step.

The optional explicit-offset interface from version 5.0 remains available for
custom sequences or `NPMAP` changes, for example:

```json
"helena_mapping_retry_offsets": [
  {"nrmap": -2, "npmap": 0},
  {"nrmap": 2, "npmap": 0}
]
```

**A non-null explicit list takes precedence over the step and count.** In that
mode the list length determines the number of retries, and an empty list
disables retries. Set the value to `null` to use the scalar controls. The
diagnostic can still be extended with `helena_missed_node_pattern`. The three
known mapping-node phrases remain recognised alongside that custom expression,
including when an older configuration only lists the original two phrases.

`NPMAP` is unchanged in the generated sequence because older HELENA versions
restrict it to a power of two plus one; use poloidal offsets appropriate to your
executable. All selected values must fit that executable's compiled dimensions.
`NR`, `NP`, `NCHI`, and the scan's physical input parameters are preserved.

Each attempt has its own directory under `case_*/attempts/`, containing the
actual `fort.10` and separate stdout/stderr logs. The original prepared namelist
and its manifest hash remain unchanged. `status.json` records attempt history
under `stages.helena.attempts`, along with the actual `mapping_values` and input
hash for the selected attempt. MISHKA receives the mapping from that successful
attempt only, after the usual convergence and output checks pass.

A successful retry is reused on later pool runs, just like an original success.
Changing retry offsets alone does not invalidate good cached results. Cached
HELENA outputs use the same final-section check: a cached mapping with a
post-final missed-node diagnostic is recalculated, while intermediate-iteration
warnings alone do not invalidate a successful cached result.

To upgrade an existing scan already configured for retries, replace both
`edge_mhd.py` and `extract_data.py` and resume with your configuration explicitly:

```bash
python3 edge_mhd.py --version
python3 extract_data.py --version
sbatch job_master scan --config scan_config.json
```

The version commands should print `edge_mhd.py 5.4` and `extract_data.py 4.4`.
The driver checks for its companion diagnostic helpers before changing case
statuses or launching executables. Passing `--config` makes the
edited settings override those frozen in the scan manifest. Resume the existing
scan without preparing it again: successful cases remain reusable, while failed
stages run with the corrected diagnostic check and current retry policy. A stage
previously marked failed because of an intermediate-iteration warning runs
HELENA again; re-extraction alone does not clear that saved execution failure.
Keep `--config` on later submissions because the override does not rewrite the
manifest. Settings are loaded when each controller starts, so edits do not
change a job that is already running. Keep your existing paths and pedestal-top
setting. Older configurations without the step/count controls retain the former two
retries, unless they already specify their own explicit offset list. The current
extractor is version 4.2 or newer. The diagnostic fix itself needs no new configuration
keys and does not change successful-stage cache signatures. After the resumed
job finishes, rerun extraction to refresh the CSV.

## 4. Resume and collect

To resume, use the same `run` command or submit the same batch command again.
Completed work is reused only when its saved inputs and executable identity
match. Successful HELENA mapping files are retained so MISHKA work can be resumed
without recalculating the equilibrium. Checkpoints and separate logs make failures
visible; a failed case does not prevent other cases from running.
Failed stages are retried on the next run. An executed MISHKA stage with incomplete
parsed results remains available for inspection and re-extraction; add
`--retry-incomplete` to the run command to repeat that stage. Per-case locks guard
against two pool processes executing the same case concurrently.

Collect after the pool, or all elements of an array, have finished:

```bash
python3 extract_data.py --root scan
```

The extractor writes `data.csv`, `modes.csv`, `data.json`, and `data.txt` in the
scan directory. The pressure and current fraction are calculated from the actual
HELENA result, not directly from `FPI` and `FCUR`. If these axes cannot be read,
`axes_valid` is false and `errors` explains why; the independently available
MISHKA stability classification is retained.

For each requested toroidal mode number, a completed search is classified using
the following convention:

| Search result for this mode | Mode status | Growth rate |
| --- | --- | --- |
| At least one converged, accepted positive root | `unstable` | Largest accepted growth rate |
| Completed run, but no converged, accepted positive root, including no root record for this mode | `stable` | `0.0` |
| Unfinished run, unavailable output file, or unreadable potentially converged root | `unresolved` | Blank |

A root record for every requested mode is not required. A completed MISHKA run
with no `INSTABILITY FOUND` lines is stable under this convention. Likewise,
`NO INSTABILITY FOUND` messages do not need a configured regular expression to
produce stable results. `modes_without_records` lists modes without parsed
records for information; it does not prevent stable classification or make a
completed run incomplete.

Nonpositive roots, roots at the iteration limit, and roots rejected by the
imaginary-part check do not count as positive solutions. If none of the attempts
for a mode produces an accepted positive solution, that mode is stable. A
rejected attempt also does not invalidate another accepted solution for the same
mode. Rejected roots remain visible in `modes.csv` and `data.json` for inspection;
they do not by themselves make the spectrum incomplete. The iteration limit is
checked before interpreting the eigenvalue, so an unconverged attempt with
`NaN`, overflow placeholders, or absent eigenvalue fields also counts as having
no converged positive solution. A failed program run remains failed.

The overall MISHKA result is unstable if any requested mode is unstable. It is
stable, with `gamma_max = 0.0`, when the completed run finds no accepted positive
solution among the requested modes. The absence of a printed root is distinct
from an absent or empty output file. A missing file, failed execution, or
unreadable potentially converged root remains a data or execution issue.

For files from older runs without an execution checkpoint, extraction assumes
the existing nonempty MISHKA output belongs to a completed run. Known failed or
unfinished checkpoints block stable classification. An old top-level
`incomplete` status caused by the former parsing rule does not block
reclassification of a successfully executed MISHKA stage.

The MISHKA parser retains the original assumption that an accepted positive
eigenvalue corresponds to squared growth rate. Check that convention, the
iteration-limit field, and the eigenvalue columns against your `mishka1_fast`
output. `gamma_max` is the largest accepted growth rate found, and `n_max` is
its mode number. A valid maximum is retained even when other data are
unavailable or unreadable. `spectrum_complete` reports a finished, parseable
scan with a known requested-mode list. If that list is unavailable, the overall
search result can still be stable or unstable, while `spectrum_complete` remains
false and a warning explains that modes cannot be enumerated. Execution status
separately records whether the programs ran successfully.

The summary distinguishes three status fields:

| Field | Meaning |
| --- | --- |
| `status` | Current stability classification, or a failure/data issue preventing it |
| `execution_status` | Execution state, using the saved HELENA and MISHKA stage records |
| `checkpoint_status` | Original top-level status saved in `status.json` |

Earlier versions copied the top-level checkpoint status into `execution_status`.
That checkpoint could say `incomplete` because of the old stability parser even
when both programs completed normally. Version 4.1 reports execution as
`complete` when both stages have `state: complete` and `returncode: 0`, while
retaining the old label in `checkpoint_status`. It does not rewrite checkpoints.
Failed, unfinished, or invalid checkpoint states are not promoted to complete.
If the stage records are insufficient to establish successful execution, the
old incomplete label is retained. A fresh stability result is not used as proof
that the executables completed.

Default parser settings are exposed in `scan_config.json` under `extraction`.
All column numbers are zero-based. The original nine-token instability record
uses eigenvalue columns `[7, 8]`; a seven-token variant can be selected explicitly
with `[5, 6]`. The configurable pressure/current table headers must delimit the
intended tables; a missing or incompatible table is reported as an error.

The optional `mishka_stable_mode_regex` can recognize a separate stable-mode
message for diagnostic purposes; include a named mode group `(?P<n>...)`.
The stability convention above is the default and needs no opt-in or marker.
The former `mishka_accept_nonpositive_as_stable` option is deprecated and ignored,
so an existing prepared configuration containing `false` still uses the updated
rule. `mishka_gamma_tolerance` defaults to zero; if set above zero, positive
growth rates at or below that threshold are treated as stable.

`gamma_max_found` and `n_max_found` are retained for compatibility with the
initial package; when an accepted instability is found, they contain the same
values as `gamma_max` and `n_max`. They are blank when no instability is found.
For a stable search result, `gamma_max` is `0.0` and `n_max` is blank. Overall
case/execution status continues to qualify diagnostic values from a failed run.

To apply these stability-status corrections to existing results, replace `extract_data.py` and
rerun the extraction command on the existing scan. Keep your existing
pedestal-top setting. The separate physical-pressure correction described below
also requires updated pressure extraction settings. HELENA and MISHKA do not need to be
rerun. A later normal pool run also re-parses cached outputs and refreshes the
case checkpoint classifications without repeating successful executables.

This extractor identifies itself as version 4.4, both in the extraction summary
and with:

```bash
python3 extract_data.py --version
```

Version 4.0 removes the remaining requirement for per-mode root records and
handles undefined eigenvalues on iteration-limit records. Version 4.1 corrects
the execution-status column for successfully executed older runs. Version 4.2
shares HELENA's mapping-node fatal-diagnostic policy with driver 5.3, so an early
mapping warning cannot independently invalidate extraction of a clean final
equilibrium. Known failed execution checkpoints still require a resumed run.
Version 4.3 selects the physical pressure table in pascals by default and
accounts for its omitted `PSI` header label.
Version 4.4 adds direct `s` interpolation, a distinct `s_ped_top` setting and
`--s-ped-top` option, and defaults to the `S` columns for pressure and current.

To correct output-format or runtime settings after preparation, edit the original
full configuration and pass it explicitly; the prepared grid and template paths
must still match. Cached raw outputs are re-parsed without rerunning executables
when only extraction settings change:

```bash
sbatch job_master scan --config scan_config.json
python3 extract_data.py --root scan --config scan_config.json
```

### Physical pressure table and the missing PSI label

The pressure table's actual data columns, as confirmed for this HELENA output,
are:

| Zero-based index | Quantity |
| --- | --- |
| 0 | `R [m]` |
| 1 | `PSI` |
| 2 | `S` |
| 3 | `P [Pa]` |
| 4 | `Ne [10^19 m^-3]` |
| 5 | `Te [eV]` |
| 6 | `Ti [eV]` |

HELENA may print the header as `R[m], S, P [Pa], Ne ..., Te ..., Ti ...`,
omitting `PSI` while retaining its numeric column. Extractor 4.4 and the supplied
configuration match this header or its corrected version with `PSI`. They use
`pressure_coordinate_column: 2`, `pressure_value_column: 3`,
`pressure_coordinate: "s"`, `pressure_scale: 1.0`, and `pressure_unit: "Pa"`.
The separate `I, X, PSI, P` table is not a fallback for physical pressure.

The current-profile table starts with `I, PSI, S`, so direct `s` extraction
also uses `current_coordinate_column: 2` and `current_coordinate: "s"`.
This prefix is documented in the [HELENA manual](https://pb3d.github.io/helena.html).
The integrated-current value remains at its configured index 8, as in the
original supplied extraction script. The pressure and current fractions are
evaluated at the same `s=0.95` surface, with total current evaluated at `s=1`.

An existing prepared scan stores its original extraction settings in
`manifest.json`; those values override new script defaults. To correct a
completed scan, the package includes `pressure_extraction_patch.json`, which
selects `s_ped_top: 0.95`, clears the obsolete `psi_ped_top` selection, and sets
the pressure and current coordinates described above. It preserves unrelated
settings. Replace `extract_data.py` with version 4.4, then run:

```bash
python3 extract_data.py --root scan --config pressure_extraction_patch.json
python3 plot_edge_stability.py --root scan
```

For this correction, replace any previous `--psi-ped-top` argument with
`--s-ped-top 0.95`, or omit the location argument and let the patch supply it.
These commands re-read the existing outputs and regenerate the
aggregate data and plots. No `prepare` or solver submission is needed. The
patch does not rewrite `manifest.json`: supply it again on subsequent
extractions, or copy its top-level location settings and nested extraction keys
into your existing full configuration and continue passing that configuration
with `--config`.
The extraction-only patch is for `extract_data.py`, not for `prepare` or a pool
runtime override.

The pedestal coordinate and value are selected together, in this order:
explicit CLI option, explicit configuration, then the saved manifest. A new
`s_ped_top` selection therefore supersedes an old manifest `psi_ped_top`.
Setting both non-null in the same configuration, or supplying both CLI options,
is rejected. In `s` mode the extracted CSV/JSON records `s_ped_top` and leaves
`psi_ped_top` blank/null; it does not invent a converted flux coordinate.

Pressure is now stored in Pa in `data.csv` and labelled accordingly by the
plotter. To display the newly extracted Pa values in kPa:

```bash
python3 plot_edge_stability.py --root scan \
  --pressure-scale 0.001 --pressure-unit kPa
```

Changing only the plot's unit label does not change the pressure table or
regenerate the extracted values. Configurations intentionally using another
output format are still supported through explicit header, column, scale and
unit settings.

The original HELENA `&BALL` block is empty. If you want its ballooning diagnostic,
enable `NQB=1` in your template before preparing a new scan and verify that the
section is present. A missing diagnostic is reported as unknown.

## 5. Plot the edge stability diagram

After extraction, run:

```bash
python3 plot_edge_stability.py --root scan
```

This reads `scan/data.csv` and writes `scan/edge_stability.png` (300 dpi) and
`scan/edge_stability.pdf`. The default figure has two panels:

- **Maximum growth rate:** filled contours of `gamma_max`, calculated-point
  markers, and a thinned selection of integer `n_max` labels anchored at the
  actual unstable data points. Zero-growth regions are white; positive growth
  retains the viridis colours. The growth-rate colour bar describes the positive
  contour values, and the white stable marker in the legend identifies zero.
- **Dominant toroidal mode:** squares at the calculated unstable points, coloured
  yellow through red to black by `n_max`, with a quantitative colour bar. This
  follows the style of the supplied reference figure. Higher mode numbers are
  darker; black does not denote a stable point.

The horizontal axis is `p_ped` and the vertical axis is `i_ped_fraction`, namely
`I_ped / I_p`. These are the physical coordinates extracted from HELENA, not the
input multipliers `FPI` and `FCUR`. Use `--swap-axes` for current fraction on the
horizontal axis instead. Stable points have `gamma_max = 0` and no dominant
unstable mode; they are shown with hollow circles. Failed or unresolved points
with known coordinates use grey crosses. Rows without valid physical coordinates
cannot be placed on the figure and are reported in the terminal summary.

### Experimental reference case

Plotter version 1.2 marks the case with `FPI = 1` and `FCUR = 1` with a large
cyan star on both panels, including when that case is stable. The star has a
dark edge and a white outline to remain visible over the contours and white
stable region. Its position comes from that row's extracted `p_ped` and
`i_ped_fraction`, with any requested pressure conversion or axis swap applied.
It is a reference marker, not an additional calculation or stability category.
Nearby toroidal-mode labels are thinned to keep the star clear.

The marker is enabled by default, so the usual command is sufficient:

```bash
python3 plot_edge_stability.py --root scan
```

For a different reference equilibrium, specify its input multipliers:

```bash
python3 plot_edge_stability.py --root scan \
  --experimental-fpi 0.9 --experimental-fcur 1.1
```

Use `--no-experimental` to hide the star. The selected case ID and plotted
coordinates are printed in the terminal, and the legend identifies the chosen
reference multipliers. No new extraction or solver run is needed when the
current CSV already contains that case and its coordinates.

Both multipliers must match a row in the CSV; the comparison tolerates numerical
roundoff (`rtol=1e-9`, `atol=1e-12`). If the pair is absent, its control values or
physical coordinates are unavailable, `axes_valid` is false, or multiple rows
match, the script omits the star and reports the reason. It does not substitute
a nearby case or interpolate an experimental equilibrium. A uniquely matched
case with valid physical coordinates but unavailable stability can still be
shown: the legend and terminal explicitly flag its unavailable stability, and
the case remains excluded from the stability contours.

### Plot appearance and output

Choose a single panel if preferred:

```bash
# Growth-rate contours and selected toroidal-mode labels.
python3 plot_edge_stability.py --root scan --style growth

# A point plot like the supplied example; omit numeric labels for a clean figure.
python3 plot_edge_stability.py --root scan --style modes --label-every 0
```

By default the label candidates are every second logical grid point in each
direction, with an additional display-space spacing check and a maximum of
50 labels per panel. Labels are spread across the plot. Adjust the density with
`--label-every` and `--max-labels`; zero for either suppresses labels:

```bash
python3 plot_edge_stability.py --root scan --label-every 3 --max-labels 30
```

The pressure unit is read from the CSV. Plotting preserves the pressure values
and growth-rate normalization unless you explicitly request otherwise. To
convert pressure already expressed in Pa to kPa, for example:

```bash
python3 plot_edge_stability.py --root scan \
  --pressure-scale 0.001 --pressure-unit kPa
```

Do not use that conversion if the CSV already contains kPa or unconverted HELENA
output units. `--gamma-label` changes only the colour-bar label; it does not
rescale `gamma_max`. Use it to state your verified growth-rate normalization.

You can read a copied CSV directly, select a destination, or change the title
and export formats:

```bash
python3 plot_edge_stability.py --csv /path/to/data.csv \
  --output figures/my_edge_diagram --formats png pdf \
  --title "Pedestal stability scan" --levels 20
```

`--output` is an output filename prefix. A supplied `.png`, `.pdf`, or `.svg`
suffix instead selects that one output file. Without `--output`, files are saved
beside the input CSV. The default two-panel basename is `edge_stability`;
single-panel plots use `edge_stability_growth` or `edge_stability_modes`.
For a prefix, `--formats` controls which files are written (PNG, PDF, or SVG). Use
`--show` to open an interactive window when a display is available; otherwise
the script uses a noninteractive backend suitable for batch environments.
Run `python3 plot_edge_stability.py --help` for the full options.

### Interpolation and incomplete cases

The contours are a piecewise-linear interpolation of the available `gamma_max`
values, not additional HELENA or MISHKA calculations. For the normal scan format,
the script preserves logical grid connections using the `case_p###_j###` indices
(or `FPI`/`FCUR` coordinates where needed). A cell is contoured only if all four
corners have usable results. Cells touching a failed or missing case are left
blank, even if surrounding cases completed. Thus a failed case is never assigned
zero growth by interpolation. A generic scattered-data CSV instead uses
triangulation with triangles touching known invalid points masked; an invalid
point without coordinates cannot define a geometric hole in that fallback.

Plotter version 1.1 leaves triangles with three stable, zero-growth vertices
white. Mixed stable/unstable triangles retain coloured positive-growth contours.
This changes only the display: it does not introduce a growth-rate threshold or
colour a finite interval of small positive values white. Stable points retain
white circles with outlines, and known failed points retain grey crosses.

Mode numbers are always the `n_max` values at actual calculated points; they are
not interpolated. The plot uses the fresh `status` and usable `gamma_max` columns,
and excludes known execution failures and unfinished states. Historical
`checkpoint_status: incomplete` does not exclude a freshly classified stable or
unstable case. Likewise, `spectrum_complete` is not a requirement for plotting
an accepted maximum; it retains its separate diagnostic meaning in the CSV.
An accepted maximum with incomplete mode coverage remains a maximum over the
available accepted results, not a proof that uncomputed modes are stable.

No stability boundary is fitted or extrapolated. All-stable, constant-growth,
collinear, and single-point scans remain plottable. When a valid contour mesh
cannot be constructed, the growth panel falls back to coloured points and
reports the reason. Conflicting duplicate physical coordinates are not averaged.
The implementation uses Matplotlib's [triangular-grid API](https://matplotlib.org/stable/api/tri_api.html)
and [filled triangular contours](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tricontourf.html).

### Synthetic plotting example

The `examples/` directory contains `synthetic_scan.csv` and a rendered example
figure. These are **synthetic demonstration data, not HELENA/MISHKA results**.
The example includes stable points, unstable points, and intentional failures
to demonstrate the plotting behaviour. Reproduce it from the package directory:

```bash
python3 plot_edge_stability.py --csv examples/synthetic_scan.csv \
  --pressure-scale 0.001 --pressure-unit kPa \
  --title "Synthetic demonstration - not scan results" \
  --output examples/edge_stability_example
```

Install NumPy and Matplotlib in the Python environment used for plotting if they
are not already provided by your cluster modules or local installation:

```bash
python3 -m pip install numpy matplotlib
```

## Validation and first production run

The included tests use synthetic outputs and mock executables to check software
behaviour. They do not establish numerical agreement with HELENA or MISHKA.

Validation performed for this package: 83 tests passed (39 extraction checks,
26 pool integration checks, 4 retry-setting checks, 4 pedestal-setting checks,
and 10 plotting checks).
Pressure checks cover both physical-table header variants, direct interpolation
in `S` with deliberately unusable adjacent `PSI` fields, Pa values in the CSV,
explicit legacy poloidal-flux extraction, exclusion of the unrelated pressure
table, and applying the small override to an old manifest without changing
solver outputs, checkpoints, or unrelated settings. Pedestal-setting checks
cover new and legacy configurations, coordinate conflicts and bounds, and
identical solver inputs for different extraction-coordinate selections. Pool
checks confirm that switching a completed scan to `s_ped_top` preserves solver
cache reuse.
The plotting checks cover historical checkpoints, failed or missing grid points,
mode labels at actual coordinates, pressure scaling, swapped axes, degenerate
scans, headless PNG/PDF output, and experimental markers selected by their input
multipliers and placed at the actual physical coordinates. Marker checks include
stable references, custom or hidden markers, roundoff, absent or ambiguous
matches, invalid coordinates, and unavailable stability. The pool tests include bounded HELENA mapping
retries, diagnostic detection after each stream's last final-iteration marker,
acceptance and reuse of clean final equilibria despite intermediate missed-node
messages, protection against false chronology across separate logs,
consistent handling of early `FATAL NODE NOT FOUND` through execution and
extraction, preservation of unrelated fatal/runtime errors with file/line
diagnostics,
accepted-mapping handoff,
timeout handling, and reuse of both older valid results and successful retries.
They also cover increasing the retry count on an existing failed scan while
reusing its already successful cases, and verify that the count excludes the
original attempt.
Actual supplied namelists were also used to prepare
all 441 cases, verifying the input hashes, endpoint/centre multipliers, and the
14-mode list. The Slurm wrapper was syntax-checked and exercised with emulated
allocation/array variables; no real scheduler job or scientific executable was
run during development. Python 3.9 grammar was checked; execution tests used
Python 3.12.

```bash
python3 -m unittest discover -s tests -v
```

Before a full scan, run a small grid and inspect one valid HELENA output, its
mapping, the MISHKA mode coverage, and the extracted axes. Measure runtime and
peak memory for representative cases before increasing the worker count. Review
radial and poloidal-harmonic convergence separately if extending the mode range.
