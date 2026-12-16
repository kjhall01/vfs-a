# Coupled intervals on resident CPU workers

This guide describes the shared-grid driver. For separate atmosphere and
ocean meshes, see [parallel ocean and ice](../workflows/coupled/MULTIRESOLUTION.md#parallel-ocean-and-ice)
for thread allocation, the exchange boundary and the scaling profiler.

The campaign option `--resident-coupled --threads 8` starts two Python processes with four PyTorch threads each. Each worker advances its geographic subdomain through atmospheric dynamics, ocean and ice dynamics, mixing, GM/Redi, eddy dissipation, PyAM2.1 column physics, land, runoff, surface exchange and scheduled ALE. The configuration equivalents are `resident_coupled: true` and `threads: 8`. This path currently supports CPU float64, coastal land and ocean on each patch, native-edge ice drag, and seasonal PyAM2.1 radiation with the same SeaEsfRad tables as a serial campaign. GM/Redi uses the shelf operator and ALE uses the partial-cell projection in this mode.

## Split-explicit ocean and prognostic turbulence

The [day-957 preset](../workflows/coupled/earth_shelf_4096_day957_parallel.yaml)
uses the same mesh for both fluids on one shared-memory host. See the
[radiation-off replay](../workflows/coupled/CAMPAIGN.md#replay-the-day-957-earth-run)
for a serial comparison. All these options remain opt-in.

* Each worker contributes its owned cells to the external gravity-wave
  stability bound. The predictor and both rotation corrections exchange the
  edge forcing at the start of each pass. Exchanging sea level after every
  drift gives both copies of each edge the same pressure gradient. No extra
  halo rings are needed as the number of fast steps increases.
* Atmospheric TKE follows the bounded mass carrier. Workers agree on the
  donor step count, exchange the endpoint mass if subcycling, and exchange
  joules at each donor step. They coordinate the two enthalpy solves and
  share winds, pressure and mixing rates for shear work.
* The dynamic ocean convective length uses each local vertical column and
  the existing ocean mixing exchanges. Restart files retain the native
  prognostic reservoirs. The fast mode reconstructs sea level and transport
  from layer thickness and velocity at each ocean step.
* The ALE thermal projection stops on a common iteration. Only the owners
  decide convergence and feasibility because edges at the outside of a
  patch have incomplete kinetic energy stencils. Workers exchange the
  accepted temperature inventory before checking the stored state.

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

To time the width on your machine, run the comparison below twice from the same checkpoint with the same flags and thread budget, changing only `--halo 5` to `--halo 2`. Its startup line shows the realized cell count per worker, including alignment padding.

## Partition and output boundaries

Each cell and edge has one owner. Each worker also holds neighboring halo cells.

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

Use `--exact` to stop at the first differing tensor or inventory. By default, the profiler prints field, inventory and ledger differences after each interval.
