# Coupled intervals on resident CPU workers

On the experimental branch, the campaign option `--resident-coupled --threads 8` starts two Python processes with four PyTorch threads each. Each worker advances its geographic subdomain through atmospheric dynamics, ocean and ice dynamics, mixing, GM/Redi, eddy dissipation, PyAM2.1 column physics, land, runoff, surface exchange and scheduled ALE. The configuration equivalents are `resident_coupled: true` and `threads: 8`. This path currently supports CPU float64, coastal land and ocean on each patch, native-edge ice drag, and seasonal PyAM2.1 radiation with the same SeaEsfRad tables as a serial campaign. GM/Redi uses the shelf operator and ALE uses the partial-cell projection in this mode.

## Choose a local layout

The campaign accepts `--resident-coupled --coupled-workers 4 --threads 8`. The thread count is the total across workers. With these flags each of four processes uses two threads. The worker count defaults to two when resident execution is enabled. The total must be divisible by the worker count. Every patch, including its halo, must contain land and water. The workers use Python's spawn start method.

| Geographic processes | Threads per process | Campaign options |
| ---: | ---: | --- |
| 2 | 4 | `--coupled-workers 2 --threads 8` |
| 4 | 2 | `--coupled-workers 4 --threads 8` |
| 8 | 1 | `--coupled-workers 8 --threads 8` |

The equivalent campaign configuration for the middle row is

```yaml
resident_coupled: true
coupled_workers: 4
threads: 8
overlap_dynamics: false
```

## Choose a halo width

Add `--halo 2` to the resident campaign or the coupled replay profiler. The number counts complete rings of adjacent cells outside each worker’s owned cells. The default is five. Widths are integers of at least two. Set `halo: 2` in the campaign YAML to reuse a width. An explicit flag overrides the configuration, including on an in-place restart. For example, to resume an existing four-worker run:

```bash
python -m workflows.coupled.campaign --output runs/earth-upwind-395d-geog40m-4p2t-cp \
  --restart --resident-coupled --coupled-workers 4 --threads 8 --no-overlap-dynamics --halo 2
```

To time the width on your machine, run the profiler below twice from the same checkpoint with the same flags and thread budget, changing only `--halo 5` to `--halo 2`. Its startup line shows the realized cell count per worker, including alignment padding.

In a day-145 CPU float64 replay with radiation off, four workers with two threads each owned 1,024 cells apiece. Two rings brought each patch to 1,280 cells including padding. Five rings brought them to 1,632–1,664. Over three 2,400-second physics intervals including a scheduled ALE remap, the two-ring and five-ring runs agreed bitwise in every compared checkpoint tensor and surface exchange field. Mean wall time was 14.96 s with two rings and 17.48 s with five on the Linux test host. One ring changed the atmospheric edge wind by up to 19.1 m/s after one interval.

A separate bounded-Euler regression places a steep vapor front across a worker boundary and forces multiple donor substeps. It checks the limiter is active there, each owned horizontal limiter factor matches serial exactly, and winds, pressure, entropy and water agree with serial at the test tolerances. A restart regression changes four rings to two, changes worker count, and crosses both a cached call and a scheduled radiation refresh using analytic optics. Long climate integrations and production optical-table throughput with two rings remain unverified.

## Run from the day-145 checkpoint

Set `PYAM21` to the PyAM2.1 checkout, `MESH` to the matching saved mesh, `CHECKPOINT` to the radiation-enabled `restart_12528000.nc`, and `RADIATION_DATA` to the extracted `sea_esf` directory. Run from the VFS checkout with PyAM2.1 importable. This example advances six 1,200-second intervals to day 145 plus two hours. The checkpoint supplies the static geography.

```bash
export OMP_WAIT_POLICY=PASSIVE
python -m workflows.coupled.campaign \
  --config workflows/coupled/earth_shelf_4096_395d_native_drag.yaml \
  --source "$PYAM21" --mesh "$MESH" --geography "$CHECKPOINT" \
  --resume "$CHECKPOINT" --output day145-halo \
  --resident-coupled --coupled-workers 4 --threads 8 --no-overlap-dynamics \
  --atmosphere-vertical-momentum upwind --radiation-data "$RADIATION_DATA" \
  --stop-after-days 145.08333333333334 --verbose
```

Workers compute radiation using their local cell positions and climatology sampling boxes. Each keeps the serial SW/LW call schedule, the saved native heating and fluxes, and solar-zenith data. Checkpoints assemble the owned radiation rows in global cell order and retain both alarm counters. An in-place restart recovers the table path from the manifest and redistributes the cache for the requested worker count.

To continue this example in place for another two hours:

```bash
python -m workflows.coupled.campaign --output day145-halo --restart \
  --stop-after-days 145.16666666666666 --verbose
```

For an intentional radiation-off test, omit `--radiation-data` and pass `--smoke-no-radiation`. This limits the segment to one simulated day. Radiation-on resumes require a radiation-enabled checkpoint.

For a fresh run, supply the matching geography, omit `--resume` and choose an end time within the first day. The driver writes native snapshots and restarts, diagnostic records, and configured surface averages. If a worker exits during the integration, the driver recovers the most recent completed disk checkpoint.

## Partition and output boundaries

In the original two-worker example, each worker owns 2,048 of the 4,096 cells and the edges whose first endpoint it owns. The workers retain native cell and edge ordering and extend each subdomain by the requested number of adjacency rings. They can add up to 31 adjacent cells to align the horizontal extent for vectorized CPU kernels. At the default five rings each worker in this example evaluates 2,624 cells. The overlap includes duplicate computation. Each prognostic cell and edge has one owner.

Workers exchange boundary rows after atmospheric Euler stages, during ocean and ice integration, between vertical mixing and GM/Redi substeps, and across the surface exchange. The bounded atmospheric donor decision, ocean carrier retries, GM/Redi funding and ALE deferrals are coordinated between ranks. Runoff uses the global nearest-wet outlet computed at initialization. Local coastal reconstruction uses the full mesh's kinetic wind coefficients. Land prognostics have their own compact row map.

The parent receives the interval ledger and owned surface fields for averaging. It gathers full native fields when diagnostics, a snapshot, or a restart is due. The physical state stays resident between intervals. Event counts use owned cells, edges or flux rows. The global energy, water and salt inventories at output use the campaign's native reductions on the gathered state.

## Compare layouts using one local checkpoint

From the checkout, in your VFS environment, set `PYAM21`, `MESH`, and `CHECKPOINT` as above. Each profiler invocation starts from the supplied NetCDF file, warms the workers and serial control, then compares against a serial run with the same total thread budget. It prints mean seconds per interval, simulated years per day and speedup. Verification gathers are outside the timer. The profiler writes no campaign output. With `--radiation-data "$RADIATION_DATA"` it compares seasonal radiation, including checkpointed cache fields and clocks. Omitting this option reproduces the radiation-off benchmark. On a Mac, start with the CPU eager path below. Remove `--no-compile` to use the preset's compilation setting for a separate comparison.

```bash
export OMP_WAIT_POLICY=PASSIVE
for workers in 2 4 8; do
  python -m tools.profile_resident_coupled \
    --config workflows/coupled/earth_shelf_4096_395d_native_drag.yaml \
    --source "$PYAM21" --mesh "$MESH" --restart "$CHECKPOINT" \
    --atmosphere-vertical-momentum upwind --no-compile \
    --coupled-workers "$workers" --total-threads 8 --intervals 4 || break
done
```

Use `--exact` to stop at the first differing tensor or inventory. In the earlier compiled eight-worker Linux replay, one ALE event differed from the serial result by up to 5.53e-10 K in ocean temperature. Without `--exact` field, inventory and ledger differences are printed after every interval. Linux CPU tests cover the spawn implementation. Mac performance and numerical agreement require a local measurement.

## Reproduce the original two-worker comparison

```bash
OMP_WAIT_POLICY=PASSIVE python -m tools.profile_resident_coupled \
  --config workflows/coupled/earth_shelf_4096_395d_native_drag.yaml \
  --atmosphere-vertical-momentum upwind --mesh "$MESH" \
  --restart "$CHECKPOINT" --source "$PYAM21" --threads 4 --intervals 4 --exact
```

In the **profiler**, `--threads` is the number **per worker**. It warms each layout from the same initial state, times consecutive coupled intervals, then compares both serial controls with the assembled solution after each interval. Full verification gathers, inventories and file writes are outside the timer. `--exact` checks checkpoint fields, precipitation, evaporation, the surface exchange and the global inventories. Interval ledger differences are printed separately. `--snapshots DIR` writes the distributed trajectory to native NetCDF files. `--worker-only` times the workers after warmup with serial comparisons disabled.

## Day-145 results

The measured run used 4,096 columns, 32 atmospheric levels, 40 ocean levels, all-interface upwind atmospheric momentum, SSPRK43 dynamics, PyAM2.1 with radiation off, native-edge ice drag, partial-cell shelf transport and compiled CPU float64 kernels. The host reported an Intel Xeon Platinum 8573C and PyTorch 2.14.1+cpu. The experiment used passive OpenMP waiting. Each measurement covers a 1,200-second coupled interval, including worker communication, the interval report and the surface fields for averaging.

| CPU layout | Interval 1 (s) | Interval 2 (s) | Interval 3 (s) | Interval 4 with ALE (s) | Mean (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| One process, four threads | 14.444 | 14.372 | 10.995 | 15.890 | 13.925 |
| One process, eight threads | 13.026 | 13.212 | 13.157 | 15.899 | 13.824 |
| Two workers, four threads each | 11.031 | 11.346 | 11.659 | 13.609 | 11.911 |

Throughput increased by 16% over one eight-thread process and 17% over one four-thread process across these four intervals. Startup, compilation warm-up, independent verification and writing files were excluded. The timings apply to this short Linux CPU workload. Radiation-on throughput, multiyear behavior and Mac performance remain unmeasured.

After **each** of the four compiled intervals, both serial controls and the partitioned solution agreed byte for byte in all 41 native checkpoint tensors and in the recorded surface exchange, including precipitation and evaporation. Global energy, water and salt inventories agreed when reduced with the same thread setting. Regional floating-point sums in the interval ledger can differ. In particular, the distributed ALE diagnostic sums owned column residuals and reservoir changes, while the serial diagnostic subtracts the global Hamiltonians. This difference is reported in the profiler.

A separate uncompiled campaign ran two intervals, restarted in place, and continued to six intervals total. The final checkpoint tensors, restored output buffers and two hourly NetCDF surface averages matched an uninterrupted serial control. The accumulated ALE energy-change diagnostic differed by 3.96e-7 J/m² in that comparison. The equality checks concern this restart, forcing configuration and elapsed time.

The fresh island campaign preflight also passed its bitwise restart replay. The focused campaign, PyAM2.1, exchange, shelf and partition test selection had 176 passes and one skip. One legacy test for extending a run with an audited historical source manifest failed with the same source-digest rejection on the unmodified experimental parent. Ordinary NetCDF restart uses grid and state-layout validation. The installed-wheel portable fixture comparisons passed for 142 moist and 93 dry tensors.
