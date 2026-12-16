# One-year coupled aquaplanet

For independent atmosphere and ocean resolutions, use the
[two-grid driver for coasts and aquaplanets](MULTIRESOLUTION.md). The campaign below uses a shared mesh.

The [coastal campaign guide](https://github.com/kjhall01/vfs-a/blob/2fec020844bea9a2177d8ed18aaee3a43c8919bc/handoff/COASTAL_CAMPAIGN.md) covers island runs, prescribed coastlines and the paired A100 benchmark.

The campaign advances the actual VFS moist atmosphere with PyAM21 physics,
Roquet ocean dynamics/TKE mixing, GM–Redi, mesoscale energy feedback/decay,
funded backscatter with a budgeted biharmonic sink, adaptive thermal ALE,
and moving two-category ice/snow. Ice has a
prognostic thermal store; its temperature is no longer a prescribed boundary.
It starts from merged PR #88. This is an initial spin-up experiment: no
365-day stability or equilibrated-climate result is claimed.

## Replay the day-957 Earth run

The [day-957 preset](earth_shelf_4096_day957_parallel.yaml) retains the
4,096-cell mesh, 32 air layers, upwind momentum, local entropy transport,
smooth remap and atmospheric TKE. It adds a split-explicit shelf ocean
(40 nominal layers, 1,200 s outer step, 150 s fast-step cap) and dynamic
convective mixing (20 m cap). The two resident CPU processes use two
threads each. Run from the repository root with the PyAM21 checkout and
the day-957 checkpoint paths set in the environment.

```bash
python -m workflows.coupled.campaign \
  --config workflows/coupled/earth_shelf_4096_day957_parallel.yaml \
  --source "$PYAM21" --resume "$CHECKPOINT" --output runs/day957-parallel-check \
  --smoke-no-radiation --stop-after-days 957.25 --verbose
```

For the single-process control, add `--no-resident-coupled` and use a
different output directory. Compare changes from the first diagnostics
row because the fork retains the earlier budget history. Radiation-off
replays discard the cached radiation. For a radiating run start a fresh
fork from the original checkpoint with `--radiation-data "$SEA_ESF"`,
omitting the smoke and stop flags. The preset stops at absolute day 1,095.

### Add seabed drag and penetrating sunlight

The [ocean boundary preset](earth_shelf_4096_day957_ocean_boundaries.yaml)
keeps the same day-957 clock, parallelism, split-explicit ocean and stop
day. It selects a separate output directory and enables both processes.

```bash
python -m workflows.coupled.campaign \
  --config workflows/coupled/earth_shelf_4096_day957_ocean_boundaries.yaml \
  --source "$PYAM21" --resume "$CHECKPOINT" --radiation-data "$SEA_ESF" \
  --output runs/earth-4096-day957-ocean-boundaries --verbose
```

Each process is independently optional. Existing configurations keep zero
bed drag and top-layer absorption. The preset uses the illustrative values
from the standalone ocean examples. These parameters have not been calibrated.

| YAML field | Preset | Meaning |
| --- | ---: | --- |
| `ocean_bottom_drag_coefficient` | 0.0025 | Dimensionless quadratic drag coefficient, zero disables |
| `ocean_penetrating_shortwave` | true | Allow absorbed open-water sunlight below the surface layer |
| `ocean_shortwave_fast_fraction` | 0.6 | Fraction in the rapidly attenuated band |
| `ocean_shortwave_fast_length_m` | 0.5 | Fast e-folding depth in metres |
| `ocean_shortwave_slow_length_m` | 20 | Slow e-folding depth in metres |

Use the corresponding CLI flags with hyphens, e.g.
`--ocean-bottom-drag-coefficient 0` or `--no-ocean-penetrating-shortwave`.
Radiation-off smoke tests supply zero sunlight. With a 10 m surface layer
over deeper water, about 24.3% of net open-water shortwave passes below
the first interface. [Absorption](../../docs/OCEAN_RADIATION.md) follows
the actual thicknesses as they evolve. [Drag](../../docs/OCEAN_BOUNDARY_STRESS.md)
transfers resolved kinetic energy into bottom TKE once per outer ocean step.

The following diagnostics are cumulative J/m² over **global** area.
Difference two rows and divide by elapsed model seconds for mean W/m².
These track internal transfers and shares of existing radiative input.
Do not add them to external forcing.

| Diagnostic | Interpretation |
| --- | --- |
| `ocean_bottom_drag_tke_J_m2` | Resolved kinetic energy converted to ocean TKE |
| `ocean_open_water_shortwave_J_m2` | Open-water sunlight after reflection and tile weighting |
| `ocean_subsurface_shortwave_J_m2` | Part deposited below the top layer, including any bed return there |
| `ocean_seabed_shortwave_J_m2` | Part reaching the bed, returned to the deepest wet layer |

## Fork the day-847 Earth run

The [day-847 preset](earth_shelf_4096_day847_tke.yaml) enables full-column
upwind momentum, locally limited entropy upwinding, smooth layer-enthalpy
reconstruction and native atmospheric TKE. The 4,096-cell run uses 32 air
layers and 40 nominal ocean layers, 600 s air dynamics, 1,200 s ocean
dynamics and 2,400 s physics. Radiation and ALE run every 4,800 s.
The stop is **absolute day 1,095** on the original clock. The preset uses
CPU float64. Use `--device cuda:0` for a single-process CUDA run.

From the repository root, supply the PyAM21 checkout and SeaEsf tables.
The default checkpoint path is `input-data/last_good_restart(6).nc`.
If the file lives elsewhere, add `--resume "$RESTART"` with its actual path.

```bash
python -u workflows/coupled/campaign.py \
  --config workflows/coupled/earth_shelf_4096_day847_tke.yaml \
  --source "$PYAM21" --radiation-data "$SEA_ESF" --verbose
```

The YAML `fork` block applies only on this first launch. Paths are relative
to the launch directory. The driver checks the NetCDF clock against
`time_seconds` (73,214,400, or day 847 at 09:20). It uses the checkpoint
for the mesh, land and ocean geography, weather, radiation cache and
cumulative budgets. The new TKE reservoir starts at zero. Compare budget
**changes** to the first diagnostics row to exclude inherited drift.

The default output is `runs/earth-4096-day847-tke`. An explicit `--output`
overrides it. Every fork requires a new or empty directory. To check one
interval and its replay first, append `--preflight --output runs/day847-check`
to the launch command. To continue the new run after a stop, use its own
stored settings and latest checkpoint.

```bash
python -u workflows/coupled/campaign.py --restart --output runs/earth-4096-day847-tke --verbose
```

## CPU workers, ordered transport and sea-ice drag

A coastal CPU campaign can opt into the three features together. For example,
append these flags to a fresh or restarted native-edge ice-drag campaign:

```bash
--resident-coupled --coupled-workers 4 --threads 8 --halo 2 --no-overlap-dynamics \
  --compile --fixed-mesh-transport --ice-stress-substeps 8
```

The workers share the eight-thread budget. Ordered gathers replace the
atmospheric bounded-transport scatter reductions when enabled. Ice stress substeps
count per physics interval. The [resident worker guide](../../docs/RESIDENT_COUPLED.md)
and [sea-ice stress substeps](../../docs/ICE_STRESS_SUBSTEPS.md) describe the tested configurations.

## Vertical transport of atmospheric momentum

Set `atmosphere_vertical_momentum: upwind` in the campaign YAML for first-order
donor-cell vertical transport of horizontal wind across every interior
atmospheric interface. Configurations that omit the option use
`centered`. The CLI overrides the config for either atmospheric RK integrator.
For example, from this checkout, continue an existing NetCDF run with

```bash
python workflows/coupled/campaign.py --output "$RUN_DIR" --restart --atmosphere-vertical-momentum upwind
```

Use the path to the existing run as `RUN_DIR`. The campaign writes the selected
scheme to `configuration.json`, and the startup log. Later plain
`--restart` calls recover it. An explicit `--config` on restart selects that
file's settings.

The upwind term transfers equal and opposite native edge momentum between
adjacent layers. At an interface with mass flow $F$ in kg/s and wind jump
$\Delta u$ in m/s, its additional kinetic energy loss is
$|F|(\Delta u)^2/2$ watts. The bounded moist stage returns this heat to the two
neighboring columns at that same interface through their entropy contents and
the Hamiltonian energy gradient. The additional tendency conserves total energy
and produces entropy. The explicit RK update retains a finite-timestep energy
residual.

## Atmospheric turbulence

The default `--atmosphere-turbulence am2` retains the existing configuration.
The optional [native prognostic TKE closure](../../docs/ATMOSPHERE_TKE.md)
replaces local stable mixing and accounts for its own energy. Use
`--atmosphere-turbulence tke` with float64.
The separate `--atmosphere-vertical-entropy local_upwind` option tapers
the donor correction to balance work at each pair without wind forcing.
Either option can be used independently.

## Vertical entropy and column reconstruction

Two independent experimental options control the atmospheric thermal profile.
The defaults are centered entropy transport and minimum-norm reconstruction. Both atmospheric RK integrators and the CPU
worker paths use the selected options.

| Experiment | `atmosphere_vertical_entropy` | `column_remap` |
| --- | --- | --- |
| Control | `centered` | `minimum_norm` |
| Entropy transport only | `upwind` | `minimum_norm` |
| Reconstruction only | `centered` | `smooth` |
| Both | `upwind` | `smooth` |

The [upwind trace](../../docs/BOUNDED_MOIST_READING_GUIDE.md#vertical-entropy-option)
uses the same signed carrier as the CP species ledger. It accounts for
composition, returns released power as heat and balances positive work
through the wind. The [smooth reconstruction](../pyam21/ENERGY.md#smooth-interface-reconstruction)
reduces curvature in log temperature versus log pressure while retaining
the individual layer enthalpies. The forward readout still uses two Gauss
points per layer. A zero-heating physics call can smooth an existing
oscillation. Loading a checkpoint alone does not run this smoother.

To branch a radiating Earth campaign from an existing NetCDF file, supply
the original inputs and a configuration whose horizon extends past the
checkpoint. Choose a new output directory per experiment. This example
holds vertical momentum upwinding on.

```bash
python workflows/coupled/campaign.py \
  --source "$PYAM21" --radiation-data "$SEA_ESF" \
  --mesh "$MESH" --geography "$GEOGRAPHY" \
  --config "$RUN_DIR/configuration.json" --resume "$CHECKPOINT" \
  --output "$NEW_DIR" --atmosphere-vertical-momentum upwind \
  --atmosphere-vertical-entropy upwind --column-remap smooth
```

CLI options override the corresponding YAML or JSON entries. A later plain
`--restart` reuses the saved choices. Keep all other settings fixed across
comparisons. For a short radiation-off check replace `--radiation-data` and
its argument with `--smoke-no-radiation` and set `--stop-after-days` to an
absolute model day within one day of the checkpoint. On a radiating
continuation compare refreshed fluxes after the inherited cache expires.
Difference accumulated budgets from the restart time and check the
finite-step energy residual at a smaller atmospheric timestep.

## Install and preflight

From the repository root, using the same Python environment for every command:

```bash
python -m pip install .
python -m pip install -r workflows/pyam21/requirements.txt
git clone https://github.com/evanwellmeyer/PyAM21.git /path/to/PyAM21
git -C /path/to/PyAM21 checkout e1bdfcc3b23c05adea80b35af880702bb85718eb

python -I workflows/coupled/campaign.py \
  --source /path/to/PyAM21 \
  --radiation-data /path/to/input_data/sea_esf \
  --output aquaplanet-preflight --preflight
```

The preflight constructs the radiation package, executes one complete coupled
interval, and repeats it from a serialized restart, requiring bitwise replay.
Inspect `status.json` for `preflight_passed`. Missing tables or any component
failure return a nonzero exit code. This does not qualify a full year.

Seasonal radiation requires the external GFDL SeaEsfRad tables. See the
[radiation setup guide](../pyam21/RADIATION.md) for data preparation and the
[device guide](GPU.md) for measured runs. Automated tests use synthetic
radiation to exercise scheduling, shared fluxes and restart handling.

## Run the year locally

```bash
python -I workflows/coupled/campaign.py \
  --source /path/to/PyAM21 \
  --radiation-data /path/to/input_data/sea_esf \
  --output coupled-aquaplanet-365d --verbose
```

The default [configuration](coupled_aquaplanet_1yr.yaml) is editable; select
another with `--config FILE.yaml`. Defaults are 256 cells, 24 atmospheric
levels, 12 stretched ocean layers and 1000 m depth with a 20 m top layer.
The compatible rotation mesh has ten Lloyd iterations. The default is CPU
float64 with one thread. Select CPU/CUDA/MPS with `--device`; choose precision
with `--dtype float64|float32`. MPS requires explicit `--dtype float32` and is
experimental. CPU/CUDA keep float64 by default. `--threads N` overrides host
threads. See the [GPU setup and precision qualification guide](GPU.md).
Physics/ocean steps are 1200 seconds, atmospheric
substeps 240 seconds, radiation hourly. Mixing and GM–Redi each use ten
substeps per ocean step (120 seconds). The earlier ocean sweep supports the
chosen ocean step under its tested conditions; it does not validate the entire
coupled configuration. Optional regional compilation is described below;
see the device guide for the tested GPU configurations.

All three components start with **zero velocity**, with analytic moist
atmospheric stratification, a meridional SST gradient, stable ocean temperature
profiles, uniform 34 g/kg salinity, TKE of 1e-4 J/kg, mesoscale eddy energy of
0.1 J/kg, and thin/thick polar ice at 265 K. The eddy initial condition is an
explicit unresolved-energy reservoir, distinct from the resolved velocities.
A local energy-conserving phase solve initializes ice/ocean liquidus equilibrium.
No observational initialization, spun-up jet/current, SST restoring or ongoing
prescribed wind/heat flux is imposed. Initial dynamical adjustment is expected;
the frequent first-two-week output is intended to expose it.

The run starts January 1, 2001 on PyAM21's **Julian calendar**, a non-leap year,
and ends January 1, 2002. This implements exactly 365 days without claiming that
upstream supports a no-leap calendar. Solar geometry uses actual model time,
latitude and longitude, a 365-day orbital period, 23.44-degree obliquity,
eccentricity 0.01671 and fixed solar constant 1361 W/m². Both the seasonal and
diurnal cycles operate; SW fluxes are renormalized between radiation calls.
The radiation manifest records these settings and hashes the supplied tables.

## Use your saved 16,384-cell mesh

The same `mesh_16384_exact.npy` used by the timestep campaign is supported:

```bash
cp workflows/coupled/coupled_aquaplanet_1yr.yaml aquaplanet-local.yaml

python -I workflows/coupled/campaign.py \
  --config aquaplanet-local.yaml \
  --mesh /path/to/mesh_16384_exact.npy \
  --source /path/to/PyAM21 \
  --radiation-data /path/to/input_data/sea_esf \
  --output aquaplanet-mesh-preflight --preflight --verbose
```

`--mesh` accepts an Earth generator NetCDF or a NumPy `(N,3)` floating-point array of unit-sphere Cartesian
cell generators. It **infers `cells=N` and forces `lloyd_iterations=0`**, overriding
those two YAML fields. The existing mesh constructor normalizes generator vectors
and rebuilds the compatible topology/operators; there is no further relaxation.
The effective settings and input paths are saved in `configuration.json`. Use `--mesh` and `--geography` independently to override saved paths.

The mesh specifies the horizontal grid. Edit `aquaplanet-local.yaml` to choose
vertical resolution, depth, timesteps and thread count. The initial defaults are:

```yaml
atmosphere_levels: 24
ocean_levels: 12
ocean_depth_m: 1000.0
top_layer_m: 20.0
physics_dt: 1200
atmosphere_dt: 240
ocean_dt: 1200
radiation_dt: 3600
mixing_substeps: 10
eddy_substeps: 10
threads: 1
```

After the preflight passes, remove `--preflight` and choose a fresh output folder:

```bash
python -I workflows/coupled/campaign.py \
  --config aquaplanet-local.yaml \
  --mesh /path/to/mesh_16384_exact.npy \
  --source /path/to/PyAM21 \
  --radiation-data /path/to/input_data/sea_esf \
  --output aquaplanet-16384-365d --verbose
```

This requests the configured 365 days. Append `--stop-after-days 2` for a two-day
qualification attempt before committing to the year.
Continue a completed segment in place with `--restart --output aquaplanet-16384-365d`. The
smaller radiation-off checks do not establish seasonal stability on this mesh.

## Optional compilation

Append `--compile` to either the preflight or campaign command. The default is
eager execution (`compile: false` in YAML); `--no-compile` explicitly overrides
`compile: true`. Neither flag changes the timesteps, thread count or physics.

```bash
python -I workflows/coupled/campaign.py \
  --config aquaplanet-local.yaml \
  --mesh /path/to/mesh_16384_exact.npy \
  --source /path/to/PyAM21 \
  --radiation-data /path/to/input_data/sea_esf \
  --output aquaplanet-compiled-preflight --preflight --compile --verbose
```

After this passes, remove `--preflight`, select a new output directory, and add
`--stop-after-days 2` for the initial segment. Retain `--compile` on its resume.
A development NetCDF restart can change the compilation setting.
Compiled replay is required to be bitwise within the same supported environment;
eager/compiled trajectories can differ through floating-point reassociation.

The switch uses Inductor for nine repeated tensor kernels: four shared mesh
gradient/divergence/interpolation operations used by atmosphere, ocean and ice,
the atmospheric mixture-energy gradients, and four Roquet ocean thermodynamic
kernels. Each region requires full-graph capture. Public state checks,
positivity limiting, nonlinear solvers, PyAM21 column control flow and radiation
scheduling/optics retain their existing eager execution. GM–Redi, mixing,
backscatter, ALE and ice remain enabled as configured and use the shared compiled
operations where applicable. No package classes are patched globally.

Inductor needs a working native compiler. Setup, initial diagnostics and first
intervals can take minutes while kernels compile; a new shape may trigger another
compilation later. `run.log` records the selected regions and
backend. A compiler error fails visibly through the existing failure/restart
path, without silently retrying eagerly. Time several intervals after warmup
before assessing speed; output and fresh radiation calls still cost time.

## Logging and verbosity

Every initialized run/preflight writes `OUTPUT/run.log`, even without
`--verbose`. It contains UTC timestamps, initialization/mesh identity, progress
about every 30 wall-clock seconds (after a completed step), snapshot/restart
writes, scheduled budget summaries, completion, and full exception tracebacks.
The file is flushed on every log record. `--verbose` also prints these messages
to the terminal; without it, the terminal retains the final JSON status/error.
Numerical diagnostics are available in `diagnostics.nc` and `diagnostics.csv`, and run status in `status.json`.

Startup lists the enabled ocean processes, coefficients and substeps.
`diagnostics.csv` records actual GM–Redi/decay/ALE call counts, the number of
changed ALE columns, limited Redi fluxes, reservoir transfers, explicit-step
numbers, and local energy residuals. An enabled flag alone is not the evidence
that the process ran.

`radiation_residual` is the running maximum absolute column heating/flux
discrepancy in W/m², not a global mean. The signed cumulative area-mean
`radiation_energy_residual_J_m2` isolates its contribution to the upstream
energy residual; `upstream_minus_radiation_residual_J_m2` is the remainder.
Divide these accumulated quantities by elapsed model seconds for mean W/m².
Neither is an additional energy loss to add to `upstream_residual_J_m2`.
The [radiation-grid transfer](../pyam21/RADIATION.md#radiation-and-model-layer-masses)
conserves native radiative heating on the current host layers, including cached
calls. Real-data validation of this correction remains pending.

```bash
tail -f aquaplanet-16384-365d/run.log
```

## Preparing SODA4 ocean and ice initial conditions

From the checkout, use the PyAM21 campaign environment with GSW installed
(`python -m pip install '.[soda4]'` if needed). The generator accepts the
campaign YAML or a saved run's `configuration.json`. For a partial-cell Earth
run, supply the same ordered mesh and edited geography you will launch with.

```bash
python -u -m workflows.coupled.soda4_ic \
  --config "$OLD_RUN/configuration.json" --mesh "$MESH" --geography "$GEO" \
  --source "$DATA/PyAM21" --cache "$DATA/soda4-cache" --output "$IC" \
  --use-supported-ts
```

The tool prepares a day-zero ocean–ice file for January 1 of the configured
start year. It uses curl to fetch missing SODA4.15.2 five-day ocean and ice
files and reuses matching files in the cache. By default it uses the January 2
filename. Use `--source-date YYYY-MM-DD` to select another filename whose
record covers the start date. IC preparation runs on CPU and needs no
radiation tables. Supply a new output filename each time.

By default the remap samples every fourth native row and column. Use
`--stride 1` to include all source samples. The tool bins samples by area
inside each target Voronoi cell, converts practical salinity and potential
temperature with GSW, integrates profiles over the target layers and projects
velocity onto native edge normals. It fills missing profile levels by vertical
interpolation and reports the distance when a wet cell needs a neighboring
profile. `--use-supported-ts` excludes source pairs outside the model's
thermodynamic domain before averaging. The file records the source dates,
stride and exclusion counts.

The ocean starts with the target reference layer thicknesses. Ice starts
with zero drift, remapped concentration, solid and snow inventories, and a
local ice–ocean phase adjustment. Pass the result as `--ocean-ice-ic "$IC"`
in the fresh campaign. An independent `--atmos-ic` can supply the weather.

## Initializing each component

For a new day-zero experiment, choose each donor independently. Unspecified
components use the normal campaign initialization. For example, in a shell with
the input paths already set, combine the SODA4 ocean and ice with weather from
day 21 of an older run:

```bash
python -u -m workflows.coupled.campaign \
  --config "$CFG" --mesh "$MESH" --geography "$GEO" \
  --source "$DATA/PyAM21" --radiation-data "$DATA/sea_esf" \
  --ocean-ice-ic "$IC" --atmos-ic "$OLD_RUN/snapshots/state_01814400.nc" \
  --output "$OLD_RUN-warm-atmos" --verbose
```

For a new-layout donor the snapshot path is `atmos/snapshots/state_01814400.nc`.
The atmosphere loader imports winds, surface pressure, water species, thermal
state and cloud fraction. A snapshot reconstructs prognostic contents from
its physical fields. A checkpoint or component IC supplies the prognostic
contents directly. Physics memory, radiation caches, clock, budget baselines
and averaging windows initialize for the new run. The common ordered mesh and
air hybrid levels must match. Surface pressure is used as supplied even where
terrain has changed. The ocean and ice donor must match the ocean bathymetry,
wet layers and coastline. Its sea ice includes snow and cold content.
Use `--land-ic` to also import land from a compatible checkpoint or land IC.

All three options accept a coupled NetCDF checkpoint or their own
`initial.nc`. Only `--atmos-ic` also accepts instantaneous snapshots.
Use `--restart` or `--resume` for exact continuation with the old clock,
physics memory, and unfinished averages.

## Outputs and restarting

| Output | Schedule | Contents |
| --- | --- | --- |
| `{atmos,ocean,land}/initial.nc` | Once when creating the run | Reusable component initial conditions, land when present |
| `{atmos,ocean,land}/snapshots/state_*.nc` | Initial state, every 6 h through day 14 inclusive, daily on days 15–365 | 408 instantaneous native-mesh snapshots for a complete year; atmosphere T/p/water/wind/cloud, ocean CT/SA/layers/wind/TKE/mesoscale energy, ice area/volume/T/wind/cold content and snow |
| `{atmos,ocean}/averages/surface_*.nc` | Every `average_hours` (default 6) | Precipitation and evaporation (atmos), SST and east/north surface currents (ocean) on the native horizontal grid, with time bounds |
| `diagnostics.nc`, `diagnostics.csv` | Initial state, every 6 h, segment endpoint | Combined full energy minus TOA, separately retained upstream AM2 imbalance, numerical residual, water/salt, component extrema and peak local exchange residuals |
| `restarts/restart_*.nc` | Initial state, every 5 days, segment endpoint | Atmosphere/cloud/physics/radiation caches and clock, all ocean/ice/snow tensors, cold content, accumulated budget ledgers |
| `run.log` | Startup, progress, output events and termination | Timestamped progress and failure tracebacks; always enabled |
| `status.json` | Diagnostic output and termination | Completion/failure status, last committed time and metrics |
| `last_good_restart.nc` | Caught error or interruption | Last complete coupled interval, never a partially applied exchange |

Fresh runs and continued runs both write component output.
Day 14 is written once. Absent ice categories have diagnostic T=273.15 K; mask
these with `ice_area`. Snapshots and complete restarts are published by atomic replacement.
Restarts store named arrays, scalars, and a description of the component state.
### Surface fluxes and window means

| Field | Units | Definition |
| --- | --- | --- |
| `precipitation` | kg m⁻² s⁻¹ | Rain plus snow reaching the surface, positive downward |
| `evaporation` | kg m⁻² s⁻¹ | Net vapor entering the atmosphere from all tiles, including ice sublimation and negative dew or deposition |
| `sst` | °C | Top wet ocean layer Conservative Temperature, including beneath ice, with land masked |

Snapshots include SST at the snapshot time. Snapshot fluxes cover the last
coupling interval, recorded in `surface_flux_time_bounds`. Fresh initialization
and older checkpoints without a saved flux give missing rates at that instant.
Multiply either water rate by 86,400 for mm/day of liquid-water equivalent.

`{atmos,ocean}/averages/surface_*.nc` contains separate window means of these three fields.
Use `--average-hours 3` or `average_hours: 3` in YAML to change the interval,
and use zero for snapshot-only output. Fluxes integrate the accepted exchange
amounts. SST uses trapezoidal integration between step endpoints. A window
boundary inside a coupling interval receives a proportional share of the
water exchange and linearly interpolated SST. Times are the ends of intervals
and `time_bounds` gives their actual coverage. A segment stop saves the
unfinished sums in its checkpoint. An older checkpoint starts coverage at
its own time. Changing the cadence or reaching the configured final day closes the accumulated partial window.

### Continue in the same directory

From the checkout, continue the newest scheduled or last-good checkpoint with

```bash
python -u workflows/coupled/campaign.py --restart --output aquaplanet-16384-365d --verbose
```

From inside the run directory, invoke the same script by path and pass just
`--restart`. The checkpoint's model time determines which file is newest.
The saved configuration and input paths supply the defaults. Override individual inputs,
for example `--geography /new/location/geography.nc` or `--mesh /new/location/mesh.npy`.
Use `--config new.yaml` to supply new settings, including a longer horizon.

Development restarts from NetCDF accept edited code. They check the stored native
mesh coordinates and connectivity, vertical coordinates, land and bathymetry,
calendar origin, state array layouts and precision against the requested model.
A mismatch reports the incompatible field. If a change alters the Hamiltonian, a budget
measured across that change can include a jump in its definition.

In-place continuation appends diagnostics and the run log. Earlier metadata
and output superseded by recovery from a checkpoint are preserved under
`history/`. A second writer to the same directory is rejected. Caught failures
can resume from `last_good_restart.nc`; after a system kill the latest
completed checkpoint supplies the state.

### Continue in a new directory

Use `--resume FILE --output NEW_DIR` for an independent continuation. Pass the
configuration and inputs for that run.

```bash
python -I workflows/coupled/campaign.py \
  --source /path/to/PyAM21 \
  --radiation-data /path/to/input_data/sea_esf \
  --resume coupled-aquaplanet-365d/restarts/restart_00432000.nc \
  --output coupled-aquaplanet-continuation --verbose
```

That example resumes the day-5 restart. Output schedules remain anchored to the
original January 1 start. New segments include an initial diagnostic and, when
on the prescribed schedule, a boundary snapshot; deduplicate shared times when
combining segments. A forked segment uses a new or empty output directory. The last
good checkpoint is best-effort on caught errors/SIGINT; an OS kill can only
recover a previously completed scheduled restart.

An explicit plumbing-only check is available without external radiation data:

```bash
python -I workflows/coupled/campaign.py --source /path/to/PyAM21 \
  --output radiation-off-preflight --preflight --smoke-no-radiation
```

This is visibly labelled radiation-OFF and cannot run more than one model day.
It is not the requested seasonal experiment.

## Dynamic ocean convection

The Roquet ocean uses the existing TKE closure by default. To add convective
mixing to the scalar fluxes, set these campaign options in YAML.

```yaml
ocean_dynamic_convection: true
ocean_convective_length_cap_m: 20.0
```

The cap defaults to 20 m. Supplying only the cap leaves convection off.
For an existing run, stop the writer before continuing in place.

```bash
python -u workflows/coupled/campaign.py --restart --output "$RUN_DIR" \
  --ocean-dynamic-convection --ocean-convective-length-cap-m 20
```

A plain `--restart` reuses the saved choices. Use
`--no-ocean-dynamic-convection` to turn the option off. A new experiment can
instead pass the flag with `--resume` and a fresh output directory. The scheme
uses the current layer thicknesses, temperature and salinity. It adds no
prognostic variables. The standalone equivalent is
`RoquetMixing(2.0, dynamic_convection=True, convective_length_cap_m=20.0)`.

At the start of each mixing substep, compare adjacent parcels at their shared
face height using the configured Roquet equation of state. For centre spacing
$\Delta z>0$ and lower minus upper density $\Delta\rho$, the signed stability
is $N^2 = g\Delta\rho/(\rho_0\Delta z)$. Each run of wet faces with $N^2<0$
forms one convecting region. Its boundaries are the surface, bed, or the first
stable or neutral face in each direction. Let $u$ and $d$ be the distances
up and down from a face to these boundaries, in metres.

$$
\ell_c = \min\left(\ell_{\max},\;0.4\,\frac{u d}{u+d}\right),\qquad
K_c = C_\mu\ell_c^2\sqrt{\max(-N^2,0)},\qquad
K_h = \sqrt{(K_m/\mathrm{Pr})^2+K_c^2}.
$$

The convective contribution vanishes outside these regions. A 100 m region
has a peak length of 10 m at its midpoint. This geometric rule is experimental.
Near-neutral faces can split a region as the column evolves.

The implicit scalar solve proposes heat, salt and passive tracer fluxes with
the combined diffusivity. The existing local TKE budget pays for the actual
finite buoyancy work and can reduce the whole scalar flux. Only energy released
by accepted mixing contributes buoyancy production. The velocity and TKE
diffusion coefficients and dissipation retain their original dependence on
`mixing_length_m`. Setting `mix_scalars=False` in the standalone closure
disables both scalar contributions.

## Ocean process configuration and order

The supplied YAML enables the existing research ocean process suite. Parameters
match the earlier integrated trade-wind experiment, including its 1e13 m4/s
rotational biharmonic sink; these are explicit experimental coefficients, not
calibrated climate values.

```yaml
gm_redi: true
gm_length_m: 10000.0
gm_efficiency: 0.1
gm_kinetic_fraction: 0.5
redi_diffusivity_m2_s: 100.0
redi_positive_transport: true
eddy_initial_energy_J_kg: 0.1
eddy_substeps: 10
eddy_dissipation: true
eddy_decay_days: 30.0
backscatter: true
backscatter_viscosity_m2_s: 10000.0
backscatter_days: 1.0
backscatter_fraction: 0.25
biharmonic_viscosity_m4_s: 10000000000000.0
ale_remap: true
```

Each physics interval advances atmospheric dynamics, then the ocean/ice
substeps. Every ocean substep includes existing phase/drag/mechanics/TKE mixing
and backscatter inside the SSPRK3 stages, followed by the configured GM–Redi
substeps and exact exponential eddy decay to heat. GM diffusivity is
`efficiency * length * sqrt(2 * kinetic_fraction * eddy_energy)`; it starts
near 316 m2/s with this reservoir. There is no continuous energy injection or
diffusivity floor. GM–Redi exchanges actual finite Hamiltonian work with the
reservoir; backscatter transfers funded energy into resolved flow, and the
biharmonic sink returns lost KE to the reservoir.

Shared atmospheric exchange and the final ice phase solve then run. ALE follows
**once per physics interval**, using the existing conservative PLM remap and
column-energy/entropy thermal projection. Its target is the initial stretched
layer **fractions of current column depth**: it preserves freshwater/free-surface
changes and does not restore the initial water mass or flatten the layers to
equal thickness. Passive tracers, TKE and eddy energy are remapped conservatively;
ice/snow/cold-content tensors are retained. Remap energy residuals remain in
the numerical budget, never counted as external forcing.

The optional positive Redi path limits whole local stencil-row fluxes separately
for salinity/passives/TKE/eddy energy, using available donor inventory. Signed CT
retains its original diffusion. The same limited flux enters the finite-energy
ledger. This prevents the rotated stencil from withdrawing TKE from an empty
layer without clipping state or adding a floor. The old standalone GM–Redi
default remains unchanged. Positivity is not a full maximum principle, and
inadmissible thermodynamics or unfunded energy conversions still reject.

To reproduce the previous reduced campaign, set `gm_redi`, `eddy_dissipation`,
`backscatter`, and `ale_remap` to `false`, and `eddy_initial_energy_J_kg: 0.0`.
`backscatter: false` also disables its biharmonic sink; use viscosity/fraction
zero with backscatter enabled for a sink-only case. Old YAML files inherit the
new process defaults, but retain any timesteps explicitly written in those files.
Update those entries or copy the supplied YAML to use the new timestep choices.
**Start a fresh run after this update:** existing checkpoints reject changed
source/configuration, including these process switches.

## Prognostic ice temperature and energy

For category k, the new tensor is `E_k = cp_i rho_i V_k (T_k - 273.15)` in J/m²
of horizontal cell area. `cp_i=2100 J/(kg K)` applies to the whole frozen
column, including its labelled snow subset. The combined Hamiltonian is the
existing ocean–ice–snow energy plus `sum(A E_k)`. Cold content is nonpositive;
absent categories carry zero. This is a **single thermal node** per category,
used as surface temperature, not a resolved vertical temperature/brine model.

Surface exchange uses that prognostic T for turbulent fluxes and emission.
The common radiation column is partitioned conservatively: shortwave by tile
area times absorptivity, longwave with unit emissivity and a common downwelling
flux inferred from the same cached net. Rain drains to liquid; intercepted snow
supplies its sensible enthalpy. Vapor exchange includes sublimation/deposition
latent heat through the existing frozen-mass energy datum.

Conduction through ice and porous snow is backward Euler:

```
C = cp_i rho_i V
K = area / (h_ice/k_ice + h_snow/k_snow)
E_trial = (E_old + Q_surface + dt K T_base_C) / (1 + dt K/C)
E_new = min(E_trial, 0)
```

The zero-C limit is the melting complementarity constraint, not discarded heat.
The reciprocal receiver transfers conduction and all surplus to ocean/phase
through its local first-law solve, subtracting the change in ice storage.
No energy is counted twice or removed by a temperature floor. Melting includes
the cold content's warming cost in the existing scalar phase-energy root; its
analytic derivative is independently tested. New ice joins the zero-C node
reference and is then cooled by conduction. Snow melts first as before.

Cold content uses the same donor advection and thin-to-thick ridging transfers
as the frozen carrier, inside the same SSPRK3 stages. It is conserved under
horizontal redistribution. Ocean/ice drag still deposits lost KE into TKE.
The phase/momentum/thermal boundary remains first-order split. Upstream AM2
energy defects and finite-step dynamics errors remain visible.

Limitations include the existing idealized liquidus, compression-only ice
mechanics, no brine, no resolved ice/snow thermal profile, and uncalibrated
mesoscale closures. Radiation climatologies retain the previous
local rectangular sampling approximation. Full-year stability and physically
credible climate statistics require the actual local experiment.

## ALE entropy rejection diagnostics

The thermal projection checks column energy and entropy using the temperature reconstructed from stored layer heat content. If it fails, `run.log` gives the worst column, residual and iteration count. `last_good_restart.nc` holds the last committed state.

## CPU geographic decomposition

See [CPU workers and halos](../../docs/RESIDENT_COUPLED.md) for process counts, thread allocation, halo width and restart usage.

### Experimental split-explicit ocean dynamics

On a matched-shelf mesh, add these arguments to the ordinary campaign launch.

```sh
--ocean-dynamics-integrator split_explicit --ocean-dt 1200 --barotropic-dt 150
```

The same three settings are available in YAML as `ocean_dynamics_integrator`, `ocean_dt` and `barotropic_dt`. The two times are in seconds. Use `partial_cell_layers: true`, `shelf_redi: true` and `matched_shelf_momentum: true`. Both single-process and resident CPU campaigns support these settings. Keep the usual integer cadence relationships between the 3-D step, mixing, mesoscale and physics. Compare with `ssprk43` at a shorter ocean step using the same initial state and explicit mixing and mesoscale cadences.

The fast variables are sea-level displacement and depth-integrated normal transport per unit edge length. Each outer step freezes the sum of the instantaneous open layer thicknesses on each edge. Its wave Hamiltonian per unit reference density is

```math
H_f = \tfrac12 \sum_i A_i g \eta_i^2
    + \tfrac12 \sum_{e:D_e>0} d_{c,e}d_{v,e} Q_e^2/D_e .
```

The fast solve pairs the native gradient and divergence, with zero transport through closed faces. Kick–drift–kick substeps divide the outer step evenly and satisfy both the requested maximum and a mesh-dependent gravity-wave stability bound. For fixed openings and zero forcing this scheme conserves a modified quadratic energy. The physical Hamiltonian has a time-discretization error.

One native tendency predicts the slow depth-integrated forcing. Two corrections reevaluate native TRiSK rotation at the estimated mean transport and repeat the 2-D solve. Four 3-D stages then use the fast mean transport for volume, tracers and advected energy reservoirs. A common velocity offset in the open layers preserves vertical shear. The fast mean surface pressure replaces the corresponding term in the native momentum tendency. The accepted layer thicknesses supply the next sea level, and the accepted layer velocities and openings supply the next transport. There is no separate restart field. Changes in openings, the slow forcing approximation and finite stage durations can produce a residual in the full nonlinear energy budget. Compare that residual, sea level, velocities and shelf behavior when increasing the outer step. Internal waves, tracer outflow and sea ice can still limit that step.
