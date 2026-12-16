# Two-grid coastal and aquaplanet runs

The atmosphere and PyAM21 use one spherical Voronoi mesh. The second mesh
owns ocean, moving ice, snow and land. Both meshes cover the same sphere
and can be unaligned. The driver uses eager CPU float64. By default it
runs in one process with configurable PyTorch threads. The [shared-grid campaign](CAMPAIGN.md)
has its own restart format.

## Run six hours

Install the [PyAM21 prerequisites](../pyam21/README.md). Supply the ordered
generators of each mesh and a geography file in **surface cell order**.
For example, for 4,096 air cells and 16,384 surface cells, use a
16,384-cell geography. The preset supplies the physics for all three cases.
Omit `--geography` for an aquaplanet or replace it with `--island` for a
synthetic coast with a flat seabed.

```bash
export PYTHONPATH="$PYAM21/src${PYTHONPATH:+:$PYTHONPATH}"
python -m workflows.coupled.multiresolution \
  --config workflows/coupled/aquaplanet_two_grid.yaml \
  --source "$PYAM21" --mesh "$MESH4096" --ocean-mesh "$MESH16384" \
  --geography "$GEOGRAPHY16384" --output runs/two-grid-smoke \
  --steps 9 --restart-every 3 --smoke-no-radiation
```

For a radiating run, use a fresh output directory and replace
`--smoke-no-radiation` with `--radiation-data "$SEA_ESF"`.
The radiation-off check is limited to one model day. For a generated pair,
omit `--mesh` and replace `--ocean-mesh "$MESH16384"` with
`--ocean-cells 16384`. Saved generators override the corresponding count
and skip further Lloyd iterations. Mesh paths supply only the generators.
A fresh run always initializes analytic fields from rest.

Use the [Earth geography format](EARTH_SHELF.md) in `.nc` or `.npz`.
The binary `land` mask selects active land columns and closes the ocean
and ice faces on the coast. Wet cells need positive `depth_m` and zero
`height_m`. Land heights must be nonnegative. Use the matching saved
surface mesh for geography with a mesh hash. For untagged NumPy inputs,
the caller must ensure the cell order. A source file's supplementary
`land_fraction` is diagnostic. The driver computes the fraction seen
by the atmosphere from intersections with the selected binary mask.

Each step is one full 2,400 s exchange interval in the
[preset](aquaplanet_two_grid.yaml). It uses 32 atmospheric levels at 600 s,
40 ocean layers at 1,200 s, split-explicit barotropic steps up to 150 s,
and radiation and ALE updates every 4,800 s. The preset enables upwind
atmospheric momentum, local upwind entropy, smooth column remapping,
atmospheric TKE, dynamic ocean convection, GM–Redi, bottom drag, penetrating
shortwave and eight ice stress substeps. A radiation-off run has no incoming
shortwave to distribute.

To build a new geography for the saved surface mesh, install Shapely
and run the [Earth builder](../../tools/build_earth_geography.py).
This example uses a 40 m minimum wet depth. The builder downloads and
verifies the relief and coastline sources unless they are cached.

```bash
python tools/build_earth_geography.py --mesh "$MESH16384" \
  --output "$GEOGRAPHY16384" --min-wet-depth-m 40
```

## Parallel ocean and ice

To run the same experiment with two persistent ocean processes, add
`--resident-coupled --coupled-workers 2 --threads 8 --halo 2` to the command
above. The equivalent YAML keys are `resident_coupled`, `coupled_workers`,
`threads` and `halo`. On a shared CPU host, set `OMP_WAIT_POLICY=PASSIVE`
and `OPENBLAS_NUM_THREADS=1` before launching to limit idle thread activity.

The parent advances the atmosphere on its native grid. Each ocean worker
advances its geographic patch through ocean, ice and snow dynamics, the
barotropic subcycles, vertical mixing, GM–Redi and eddy decay. Workers share
boundary values through the existing halo exchanges. Once per coupling
interval the parent supplies the full initial water state through a reusable
shared buffer. Workers read private patch copies, then write back only owned
cells and edges. The parent does the single PyAM21 exchange, land and runoff,
phase updates, ALE, diagnostics and output. No halo state enters a restart.

* The thread budget must divide evenly among 2, 4 or 8 workers. With two
  workers and eight threads, each worker uses three threads while the
  atmosphere uses two. The parent can use all eight threads after the join.
  With one thread per worker the atmosphere runs after the ocean finishes.
* Use the preset's shelf GM–Redi, partial cells and native-edge ice drag.
  Each patch including its halo needs water. An all-wet patch is valid.
  Halo width defaults to five rings and must be at least two. Leave
  `overlap_dynamics`, atmosphere workers and compilation off.
* `timing.csv` records model seconds and elapsed seconds inside each coupled
  advance, including shared-buffer copies, synchronization, surface physics
  and any scheduled ALE. It excludes startup, diagnostics and disk writes.
  Compare complete scheduling cycles since alternate steps do different work.

### Compare worker layouts

Use one existing checkpoint for all trials. This example needs a host
with 32 available CPU threads. Trim the list for a smaller allocation.
Include `--radiation-data "$SEA_ESF"` for a radiating checkpoint.

```bash
python -m tools.profile_two_grid \
  --source "$PYAM21" --resume runs/two-grid-smoke/restarts/restart_00007200.nc \
  --output runs/two-grid-scaling --threads 4 8 16 32 \
  --coupled-workers 2 4 --halo 2 --warmup 2 --intervals 4
```

The profiler creates one experiment directory per layout and updates
`summary.json` after each run. Speedup divides the single-process mean by
the worker mean at the same thread count. Each field difference lists the
field path, largest absolute difference and number of elements with
different bytes. It compares native fields, cached physics, clocks and
precipitation and evaporation. Inspect each run's `diagnostics.csv` for
scalar budgets because reduction order can change with the layout.

### Test the slower ocean cadence

For a separate timestep experiment, start a fresh run with `ocean_dt`,
`mixing_dt` and `mesoscale_dt` all set to 2400 in a copy of the preset.
Keep `barotropic_dt` at 150. This halves the number of slow dynamics,
mixing and GM–Redi calls per exchange. With the preset substep counts it
also doubles the size of individual mixing and eddy substeps. Check carrier
subdivisions, deferred columns, currents and conservation over the intended
run conditions before adopting a longer step. The preset stays at 1200 s.

## Restart on both native meshes

Each fresh directory receives an initial and a final checkpoint. The
intermediate cadence defaults to `restart_days` in model days. Use
`--restart-every N` to checkpoint every N accepted physics intervals.
The suffix is elapsed model time in seconds. For the example above, the
first intermediate checkpoint is at 7,200 seconds.

```bash
# Repeat the last six exchanges from the two-hour checkpoint in a new directory.
python -m workflows.coupled.multiresolution --source "$PYAM21" \
  --resume runs/two-grid-smoke/restarts/restart_00007200.nc \
  --output runs/two-grid-replay --steps 6

# Continue the latest checkpoint in place for three more exchanges.
python -m workflows.coupled.multiresolution --source "$PYAM21" \
  --output runs/two-grid-smoke --restart --steps 3
```

`--steps` always adds intervals. Include the same `--radiation-data`
when continuing a radiating run. The one-day radiation-off limit includes
all previous segments. In-place continuation holds a writer lock and moves
superseded records to `history/` before appending.

Each atomic `two_grid_restart_v1` NetCDF file has separate `air_cell`,
`air_edge`, `surface_cell` and `surface_edge` dimensions. It carries both
discretizations, original generator inputs or generation settings, native
geography, compact soil columns, ocean inventories, ice, snow, atmosphere,
turbulence, physics memory, radiation cache and alarms, elapsed time,
last precipitation and evaporation, and the cumulative budget ledger.
The driver rebuilds the overlap table and checks its fingerprint along
with the geometry, configuration and clock before continuing. In-place
`--restart` requires the same execution settings. A new directory with
`--resume` may change the four worker and thread settings above. For
example, add `--no-resident-coupled --threads 4` to replay a worker checkpoint
in one process. The driver first checks the saved execution fingerprint
and writes the new layout into the new checkpoint. Keep the numerical
environment and physical options fixed. Changed meshes require a new
experiment. Shared-grid checkpoints and analysis snapshots cannot
serve as two-grid continuation files.

## What crosses the interface

1. [ExchangeGrid](../../vfs/geometry/exchange_grid.py) clips spherical
   polygons once, checks coverage against both native metrics, then scales
   each atmospheric row to its native area. A link with area $S$ between
   air cell $i$ and ocean cell $j$ contributes $S/A_i$ and $S/B_j$
   times the same amount per unit area to the two cells. The implementation
   stores only occupied pairs. Identically ordered, coincident generators
   use the shared receiver directly.
2. [PyAM surface physics](../pyam21/surface.py) evaluates bulk laws separately
   over land, exposed water and the two ice categories on each link. Only the
   bottom air variables are gathered. Area-weighted fluxes and derivatives
   feed one implicit solve per air column. Its common increments give the
   individual tile fluxes. Each link can spend its area share of soil,
   canopy and snow water or category ice mass. When any limit binds,
   the humidity solve repeats with the capped flux and checks all other
   stores in the same air column again.
3. One radiation column sees mean albedo and the emission-equivalent
   skin temperature $\langle T^4\rangle^{1/4}$. Tile absorption partitions the cached
   net shortwave. Emission differences redistribute longwave while preserving
   the cached column net. Open-water absorption then feeds ocean penetration.
   Over ocean, rain drains into water and snow follows ice and open water.
   Over land, the soil, canopy and snow stores receive the local transfers.
4. [The two native records](overlap.py) sum donor enthalpy, kinetic energy
   and momentum before reducing the mass fluxes. Opposing transfers can
   carry a net impulse even when their masses cancel. Tangent vectors use
   reciprocal parallel transport between cell centers. Native edge impulses
   use the transpose of each velocity reconstruction. Stress work on the
   air side uses the actual ocean and ice velocity midpoints from each
   substep, including ice edges that transferred their impulse to water.
   The surface keeps its native Hamiltonian edge-to-cell energy allocation.
5. [Land columns](coast.py) use surface-cell heights for water storage
   and runoff. Runoff carries mass and energy to the nearest wet center,
   weighted by the donor and outlet areas. The ocean receives the runoff
   with zero horizontal momentum. Stationary land and closed edges absorb
   the support impulse at zero work. The angular audit includes this reaction.

The atmosphere uses overlap-mean terrain for hydrostatic initialization.
The exchanged water carries the air column's surface potential on both
records. The native land column accounts for the potential of its own
water stores in the skin energy balance. PyAM21 routines that require
one boolean land flag use at least 50% land cover. The bulk flux routines
use each actual intersection's mask, roughness, moisture and temperature,
including small islands in predominantly marine air columns.

## Read the results

- `configuration.json` records settings, mesh sizes, supplied generator
  hashes and intersection count. `status.json` records successful completion.
- `atmos/snapshots/` and `ocean/snapshots/` contain initial and final
  instantaneous NetCDF files on their native meshes. Final precipitation
  and evaporation describe the last exchange interval on the air mesh.
  Atmospheric `land_fraction` gives the coastal area share and `land_mask`
  gives the boolean flag. Ocean diagnostics use the binary surface mask.
  For coastal runs, `land/snapshots/` stores skin, canopy, snow and four
  soil layers. Its zero-based `land_cell_index` refers to surface cells.
- `diagnostics.csv` starts at the initial or resumed time. Its numerical energy residual is
  the change in coupled energy less accumulated external input and upstream
  column residuals, including the effects of time integration. Divide by
  elapsed seconds for the cumulative mean power error in W/m².
- `exchange.csv` reports each interval separately. Water, total energy,
  stress work and shortwave differences compare the two native integrals
  with a common sign convention, divided by planetary area. They measure
  agreement between the two boundary records. State changes also depend
  on the component integrators.

Work reciprocity alone does not enforce axial angular momentum on distinct
edge sets. The audit projects just the boundary impulses (stress and water)
onto solid rotations. It reports the signed axial component in kg m²/s and
the norm of the three-component mismatch divided by radius times the sum
of absolute native edge impulses on both sides. The relative value measures
an exchange error, independent of the planet's total angular momentum.

Run `python -m pytest -q tests/test_exchange_grid.py tests/test_multiresolution.py tests/test_two_grid_workers.py`
with PyAM21 importable for geometry, virtual work, identical-mesh equivalence,
moving ice, evaporation limits, runoff, energy and bitwise restart checks. The radiation tests use
synthetic optics. Production SeaEsfRad tables are needed to check actual
radiative forcing.
