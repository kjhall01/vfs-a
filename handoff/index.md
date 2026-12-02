# Current package documentation

The [standalone geography editor](../topography/README.md) edits native cell elevations, coastline and bathymetry in a local browser.

The experimental CPU campaign flag `--compile --fixed-mesh-transport` selects ordered cell gathers for atmospheric tracer and cloud transport. See [verification and timing](../docs/PASS4_RESULTS.md#ordered-atmospheric-transport-on-cpu).

The [vertical momentum option](../workflows/coupled/CAMPAIGN.md#vertical-transport-of-atmospheric-momentum) enables full-column donor-cell transport with local heat recovery in the coupled atmosphere.

Use the [coupled restart and surface-output guide](../workflows/coupled/CAMPAIGN.md#outputs-and-restarting) to continue in place, change input paths or configure precipitation, evaporation and SST averages.

The [coupled Earth setup](../workflows/coupled/EARTH_SHELF.md#run-the-coupled-shelf-and-native-edge-ice-drag-together) uses `workflows/coupled/campaign.py` with the 395-day YAML preset and explicit mesh, geography, PyAM21 and radiation arguments.

The [closed shelf-face results](../docs/PASS4_RESULTS.md#closed-shelf-faces) cover moving openings, momentum on reopening, heat accounting and wet-edge peak diagnostics. See the [Earth-shelf campaign configuration](../workflows/coupled/EARTH_SHELF.md#experimental-shelf-momentum) to enable the experiment.

The [day-43 cloud-area replay](../docs/PASS4_RESULTS.md#cloud-area-roundoff-in-the-day-43-earth-shelf-exchange)
documents a verified roundoff adjustment in the PyAM21 adapter. Resume a campaign
from main `3555b7f` using its checkpoint, original inputs and configuration,
`--resume-compatible-manifest OLD_RUN/manifest.json`, and a new output directory.

The [climate plot list](../vfs_plotting/PLOTS.md) includes importable functions for coupled snapshot and restart summaries.

Start with the [repository guide](../README.md) to choose a campaign or standalone component.

The [native vapor-floor check](../workflows/coupled/VAPOR_CORRECTION.md#native-atmospheric-interfaces)
funds low vapor after the physics-to-interface mapping and when resuming older
coupled checkpoints. Both vapor corrections emit campaign warnings. The
[checkpoint replay](../docs/PASS4_RESULTS.md#native-vapor-funding-and-atmospheric-timestep-replay)
includes an atmosphere-only SSPRK3 and SSPRK(4,3) comparison.

The [coupled limiter diagnostics](../docs/PASS4_RESULTS.md#coupled-reservoir-limiters)
cover GM loop closure, TKE deferrals, supply-limited sea-ice sublimation,
post-transport backscatter funding and ocean carrier substeps. Checkpoints
from main `59b11db` or the Redi branch at `a894d0e` can resume with their
original inputs, configuration, checkpoint and compatible manifest.

The [Redi energy limiter](../docs/PASS4_RESULTS.md#locally-funded-redi-mixing)
reduces mixing where its finite work exceeds locally available eddy energy.
The campaign logs affected intervals and saves retry counts, reduced and blocked
row counts, and the largest rejected specific-energy deficit. To continue a run
from main `59b11db`, keep its original inputs and configuration and supply
`--resume OLD_RUN/last_good_restart.nc --resume-compatible-manifest OLD_RUN/manifest.json --output NEW_RUN`.

The [column vapor repair](../workflows/coupled/VAPOR_CORRECTION.md) documents the transfer, budgets and compatible Earth campaign restart.
The [campaign package cleanup](../docs/PASS4_RESULTS.md#campaign-package-cleanup) records the maintained import paths, retired experiments and restart comparison.

[Native mesh plotting](../docs/NATIVE_MESH_PLOTTING.md) draws scalar fields from a coupled snapshot or live mesh on a Robinson map or a rotatable 3D globe.

The [Earth I/O guide](../workflows/coupled/EARTH_SHELF.md#existing-inputs-and-netcdf-output)
covers NetCDF4 snapshots, complete restarts, diagnostics, and conversion of
existing ordered mesh and geography files.

The [coupled Earth presets](../workflows/coupled/EARTH_SHELF.md) now advance
bathymetry-dependent wet layer counts throughout the ocean. The pilot guide
includes a 40 m bathymetry build and the one-day pilot command. The
campaign script loads VFS and ocean physics from its checkout when an older
wheel is installed.

The [Earth shelf pilot](../workflows/coupled/EARTH_SHELF.md) initializes surface
pressure over land from the prescribed moist atmospheric profile. Start at day
zero to use this initialization.

The [land-column experiment](../workflows/coupled/LAND_COLUMNS.md) couples the archived grassland soil and snow equations to PyAM21, with conservative runoff delivery to stationary ocean slabs.

The [reduced thermal ice phase Hamiltonian](../verification/ocean/ice-phase-energy/README.md) gives the exchange energy, paired CPU checks and a reproducible accelerator benchmark.

[Quadratic GM funding](../docs/PASS4_RESULTS.md#local-gm-funding-on-the-mature-4096-cell-ocean)
reduced complete GM/Redi time by 2.83× in a four-thread CPU replay of the
day-21 ocean. The [operator notes and A100 benchmark command](../validation/temperature_coordinate/GMREDI.md#quadratic-funding-for-donor-gm-transport)
cover the opt-in scheme, local energy checks, and fallback.

The conservative PyAM21 adapter now funds exact-zero vapor from local cloud
water, with a nominal `1e-12 kg/kg` target and the original native energy target.
The [correction and checked restart instructions](../workflows/coupled/VAPOR_CORRECTION.md)
cover the historical dcda5cd transition and the separate transition from the
merged ocean performance stack (#113). Installed-wheel focused checks:
116 passed; unchanged portable frozen comparisons: 142/93. Correction counts
and transferred mass are explicit campaign diagnostics. Private checkpoint
data and diagnostics are excluded from the repository.

The [coupled performance baseline and PR map](../tools/PROFILE_COUPLED.md#consolidated-coupled-performance-baseline) covers the integrated ocean and atmospheric optimizations, optional timesteps, profiler and measured CPU timings.


The [fresh two-substep coupled campaign](../workflows/coupled/FULL_DEPTH_4096.md#fresh-30-day-run-with-two-gmredi-substeps) runs the 4,096-cell, full-depth seasonal aquaplanet from day zero.

The 4,096-cell campaign can resume the 231,600 s checkpoint with the audited
cloud-fraction endpoint check. See the [failure replay and verification](../docs/PASS4_RESULTS.md#cloud-fraction-cancellation-in-the-coupled-campaign)
and the [campaign restart instructions](../workflows/coupled/FULL_DEPTH_4096.md).

The user reported successful real-table float64 runs on T4 (eager, two days,
2103.09 s) and L4 (regional Inductor, two days, 1310.93 s). These are user logs,
not locally executed GPU or full-field equivalence checks. The L4 continuation
then rejected at the PyAM21 endpoint/tendency guard, with last committed time
249600 s (day 2.888889). No failing checkpoint is available locally yet, and no
numerical correction or tolerance change is justified from that log alone.
`tools/diagnose_pyam21_endpoint.py` captures the rejected one-interval replay on
the original runtime, retaining source/runtime fingerprint checks and all solver
checks. It reports per-field errors/tolerances and saves a small column-physics
replay bundle. It does not change any fingerprinted model source.

The GPU draft now also exposes `--dtype float32|float64` and `--device mps`
(explicit float32 required). CPU float64 defaults and the four-interval merged
baseline are bitwise unchanged. CPU float32 eager/compiled integration, disk
restart and all configured processes are tested. Mixing and drag use documented
dtype-aware roundoff thresholds with unchanged float64 values. Float32 remains
experimental: the 32-cell/default-timestep comparison differs by up to
0.0753 J/kg in specific eddy energy after 4800 s. CUDA/MPS and actual optical
tables remain unexecuted here. See [precision evidence](../verification/atmosphere/pyam21/campaign/precision/README.md)
and [generic GPU instructions](../workflows/coupled/GPU.md).

PR #90 is merged at `969400ef0ae1f900fc148907d46a2541d0f149ff`, following the
user's reported successful two-day seasonal 16384-cell Mac run. A subsequent
single-device CUDA pass adds campaign `--device cpu|cuda|cuda:N`, host
`--threads`, explicit geometry/state placement, CPU-stored checkpoints restored
to the selected device, deterministic CUDA execution policy and synchronized
timing. Full physical settings, float64, solver tolerances and upstream sources
are retained; multi-GPU execution is not implemented.

Installed-wheel checks: **110 passed, two CUDA skips**, with native CPU Inductor
enabled. Frozen **142/93** comparisons pass. Five CPU states spanning four full
1200-second intervals agree with the merged base across **240 tensors and 127
scalar/metadata leaves**, bitwise. The 32-cell comparison uses 24/12 levels,
hourly analytic radiation through the real fresh/cache/cache/fresh scheduler,
ten mixing/eddy substeps and all configured processes. No CUDA hardware or real
optical tables are available here. The new real-table CPU/CUDA comparison driver
and eager/compiled CUDA tests must be run on a GPU before claiming GPU support
qualified or reporting a speedup. See [GPU instructions](../workflows/coupled/GPU.md)
and [evidence](../verification/atmosphere/pyam21/campaign/cuda/README.md).

The second uploaded campaign failure at second 38400 exposed an ALE
active-constraint stall. A stored candidate can violate entropy while the
linearized prediction remains inside tolerance; the resulting sub-ulp step
changes no temperature and repeats for 24 iterations. Once stored entropy
violates its bound, the solver now retains a zero entropy activation threshold
for that column through the remaining solve. Final acceptance tolerances,
iteration cap and physical configuration remain unchanged.

A deterministic 16-column case changes from 24-iteration rejection to acceptance
in four iterations. A nearby state of the actual column 16266 changes from a
24-iteration rejection to acceptance in three, with maximum energy residual
0.00685802 of tolerance. The unmodified uploaded checkpoint passes Linux under
both solvers; the exact Mac rejection is not claimed reproduced. Corrected
eager and native compiled diagnostic replays advance 38400→39600 using original
cached radiation, without fresh optics. A reusable one-interval diagnostic now
captures the pre-ALE state. Installed-wheel checks: **107 passed, 1 optional GSW
skip**; frozen **142/93** comparisons pass. Mac/fresh-table seasonal rerun and
long-run stability remain unverified. See [active-constraint evidence](../verification/ocean/ale-active-set/README.md).

The full coupled campaign now has opt-in `--compile` / `--no-compile` and
YAML `compile: false`. Nine full-graph Inductor regions cover shared
atmosphere/ocean/ice mesh operators, atmospheric mixture-energy gradients and
Roquet thermodynamics. State checks, limiting, nonlinear solver control,
PyAM21 column/radiation control and I/O remain eager; physical configuration
is unchanged. Per-instance setup avoids global monkey-patching. Compilation
policy is logged and included in restart identity; no silent eager fallback.
The campaign CLI consistently disables gradient tracking, while its Python
build/advance APIs retain their existing behavior.

Installed-wheel focused checks: **74 passed, 1 optional GSW skip**, followed by
**one passing native Inductor test** covering analytic radiation fresh/cache/fresh,
independent budgets and bitwise compiled restart. Native qualification is now
required in installed-wheel CI. Frozen **142/93** comparisons pass. The new
`validation/coupled_compile/run.py` measures complete intervals, separates setup
and warmup, compares fields/budgets, and checks compiled replay.
Radiation-off benchmarks complete with bitwise compiled replay: 256 cells
(6000 s) and the user's hash-matched 16384 mesh (4800 s). At 16384, steady
median interval time is 82.753 s eager / 65.454 s compiled (1.264× throughput;
two intervals per mode after two warmups on this Linux host). Final numerical
energy residual differs by 6.08e-10 J/m², with zero recorded water/salt drift.
A separate 512-cell/default-Lloyd pilot rejects in eager ocean mixing during
interval five; it is retained as a failed pilot, not a successful benchmark.
Real-table radiation, Mac/GPU performance, long-run stability and full-coupling
backward execution remain unqualified. See [compilation evidence](../verification/atmosphere/pyam21/campaign/compilation/README.md).

The user's later ALE rejection at second 67200 prompted a stored-temperature
acceptance fix in the research remapper. The loop had checked temporary T,
while the final check reconstructed T from h*T; a deterministic cold-column
case crosses the entropy tolerance solely at that boundary. Both checks now
use stored T, retaining the same energy/entropy tolerances and iteration cap.
The counterexample changes from a three-iteration final rejection to four
accepted iterations. Failures report column, normalized residual and iterations.
External installed-wheel checks: **99 passed, 1 optional GSW skip**; frozen
142/93 comparisons pass. The uploaded checkpoint and hash-matched 16384 mesh
advance 67200→68400 s with cached original radiation on Linux, under both old
and corrected remappers. No fresh optical tables were called, and the exact
Mac rejection was not reproduced. This does not validate a longer seasonal run
or migrate old restart fingerprints. See [evidence](../verification/ocean/ale-cold-columns/README.md).

The user's six-hour real-data campaign reports near-roundoff water/salt, an
upstream energy residual equivalent to -2.035 W/m² and a peak column radiation
residual of 17.362 W/m². An isolated test confirms a radiation/host pressure-grid
mass mismatch in the previous coupling. `HostRadiationDriver` now conservatively
transfers native SW/LW layer heating onto current host masses after scheduling,
preserving the native cache/fluxes and retaining genuine package defects. The
positive-lid cap is explicitly assigned to the top host layer. Signed cumulative
radiation and remaining upstream residuals are now separate CSV columns.
External installed-wheel checks: 105 passed, 1 real-data skip; 142/93 frozen
comparisons pass. Analytic 12/24/40-level errors fall from 3.14–5.92 W/m² to at
most 1.71e-13 W/m², with identical fluxes. Real-table rerun remains pending; the
reported 2.035 W/m² loss is not yet fully attributed. See
[mapping evidence and limitations](../verification/atmosphere/pyam21/campaign/radiation-grid/README.md).

PR #89 is merged as `116eed948874c4ffc7e2464618cc80dc3eec0d1b` after its final CI
passed. The subsequent seasonal-radiation attempt is blocked before initialization
by missing GFDL `sea_esf` tables in this runtime. The user's downloaded-data run
exposed a second setup omission: BOMEX has a blank aerosol dataset and no optical
model list. Radiation-on setup now reads both band flags, the Shettle–Fenn dataset,
optical filename and complete model list from the pinned ASTEX namelist. The
regression reaches upstream `AerosolOptics` file I/O, beyond the package-level
validator which missed these fields. Radiation-off behavior is unchanged; caller
overrides remain explicit. See the [attempt and configuration evidence](../verification/atmosphere/pyam21/campaign/radiation-setup/README.md).
This is not evidence of an executed real-radiation run.

The [coupled campaign ocean follow-up](../verification/atmosphere/pyam21/campaign/ocean-processes/README.md)
explicitly schedules GM–Redi with energy feedback, eddy decay, funded backscatter
and budgeted biharmonic dissipation, and post-exchange adaptive thermal ALE.
The YAML uses the requested ocean/physics 1200 s, atmosphere 240 s, radiation
3600 s and ten mixing/eddy substeps. A separate opt-in conservative Redi flux
limiter prevents near-zero TKE undershoots; standalone defaults are preserved.
External installed-wheel focused checks: 202 passed, 2 optional-dependency skips;
142/93 frozen comparisons pass. A 256-cell radiation-off six-hour check completes.
The former 20-hour atmospheric rejection was traced to the coupling wind map:
unweighted diagnostic reconstruction amplified finite impulses onto tiny edges.
The shared kinetic-weighted fit and exact transpose fix that defect; a fresh
full-ocean radiation-off two-day run completes at the requested timesteps
(endpoint maximum air wind 23.179 m/s; 1440 GM–Redi substeps, 144 ALE calls).
Current focused checks: 173 passed, 1 skipped;
142/93 frozen comparisons and bitwise preflight pass. See the
[debugging evidence and remaining limits](../verification/atmosphere/pyam21/campaign/momentum-map/README.md).
Real radiation, the user's 16,384-cell mesh and full-year stability remain
unqualified. An exactly calm/zero-gust upstream surface degeneracy is diagnosed
separately with an early error; no floor is added. Process activity and budgets
are explicit in startup logging, diagnostics and restarts.

The [shared atmosphere–ocean–ice exchange](../workflows/coupled/README.md) now
provides a common interval ledger, tiled moving-surface AM2 fluxes, reciprocal
native impulses and local full-H transfer into the research Roquet ocean/ice/snow.
The [365-day campaign](../workflows/coupled/CAMPAIGN.md) now adds a prognostic
category thermal store, conservative transport, conduction and phase-energy
closure, plus scheduled NetCDF and validated full-state restarts. The older
example retains its explicit skin input for reproducibility. Installed-wheel
portable suite: 1400 passed, 3 skipped; 142/93 frozen comparisons pass. Radiation-off
runs complete six hours at 32 cells and one hour at the default 256 cells.
The campaign also accepts saved generators via `--mesh`, with automatic cell
count/no extra relaxation, persistent `run.log`, and terminal `--verbose`. The standalone adapter uses restart
schema 4 and consistent cached net LW. All changes remain outside packages.
[Actual SeaEsfRad setup](../workflows/pyam21/RADIATION.md) constructs upstream
radiation with hashed external data and explicit climatology sampling, but actual
execution remains **unverified**: GFDL data acquisition failed from this runtime.
See [current coupled evidence](../verification/atmosphere/pyam21/coupled/README.md).


The experimental [PyAM21 workflow](../workflows/pyam21/README.md) now defaults to
conservative layer-energy transfer into the native atmospheric full Hamiltonian.
The explicit surface ledger includes water enthalpy, kinetic/potential energy and
water momentum. A local analytic-Jacobian CP entropy solve transfers AM2 energy
while retaining any upstream imbalance. The original temperature mapping is
available as `energy_mode="legacy"`; modes cannot share restart payloads.
Actual upstream endpoints and remaining-amount donor mapping avoid condensate
exhaustion cancellation without a floor or state clipping. All changes remain
outside `vfs/`; physics/cloud memory, bounded dynamics and package defaults are
unchanged. CPU float64 and a stationary prescribed-SST ocean only; gravity is
explicitly 9.8. This earlier prescribed-SST qualification is supplemented by the shared exchange
work above; real radiation remains unqualified.
See [energy contract](../workflows/pyam21/ENERGY.md) and
[current verification](../verification/atmosphere/pyam21/energy/README.md).

The opt-in [coupled freshwater boundary](../validation/sea_ice/FRESHWATER.md)
adds rain, whole-cell snowfall, open-water evaporation, snow-first sublimation
and prescribed river discharge to `SnowOceanIce.step`. It changes actual liquid
mass while retaining salt and accounts for incoming momentum/enthalpy, latent
cooling and work against overlying ice in the shared Hamiltonian. River receivers
and velocities are explicit; land hydrology and atmospheric bulk laws are absent.
Installed-wheel portable suite: 1330 passed, 2 skipped; both frozen comparisons
pass. Seven six-hour CPU float64 experiments retain water/salt budgets near
roundoff and peak accumulated energy residual below 1.75e-6 J/m². See
[evidence and limitations](../verification/ocean/sea-ice/freshwater/README.md).

The opt-in [snow-on-ice wrapper](../validation/sea_ice/SNOW.md) now adds
accumulation, snow-first melt, category transport/ridging, insulation and albedo.
Snow mass is a labelled subset of total frozen ice-equivalent volume; it is not
counted twice in the shared Hamiltonian. Porous depth affects surface physics,
while mechanics retain ice-equivalent geometry. Snowfall includes an explicit
incoming mass/energy ledger and applies only to existing ice-covered area.
See [verification](../verification/ocean/sea-ice/snow/README.md).

The opt-in [coupled ocean–ice wrapper](../validation/sea_ice/COUPLED.md) now
composes actual Roquet ocean dynamics with category transport, ice loading,
bounded zero-work rotation, wind, reciprocal midpoint drag to ocean TKE,
compression and category phase/momentum exchange. All use the same full-H
functional; packaged defaults remain unchanged. It is compression-only research
ice, without shear rheology or calibrated thickness distribution. See
[coupled evidence](../verification/ocean/sea-ice/coupled/README.md) for budget,
melting, coastal, timestep and installed-wheel checks. CPU float64 only.

The opt-in [GM–Redi research operator](../validation/temperature_coordinate/GMREDI.md)
now requires a prognostic mesoscale-energy reservoir, distinct from turbulent
TKE. One full Roquet Hamiltonian supplies totals, discrete conjugates and finite
work; local conservative energy fluxes pair with reservoir exchange for both
GM and Redi. Redi refreshes slopes after GM. See [energy qualification](../verification/ocean/gmredi/ENERGY_RESERVOIR.md).
Unaffordable local withdrawals and negative rotated-diffusion updates reject;
positivity-preserving Redi and exact neutral geometry remain open; the optional
first backscatter stage is described below.

The [GM–Redi optimization](../verification/ocean/gmredi/optimization/README.md)
shares per-call geometry, avoids redundant stencil tensors and reuses validation
of unchanged fields. Redi slope refresh and local funding checks remain intact.
Reference comparison covers all outputs in 18 five-step cases, plus backward
sensitivity. Installed-wheel regression: 1186 passed, 2 skipped.

The [factored Redi pass](../verification/ocean/gmredi/factored/README.md) replaces
expanded edge/stencil/tracer arrays with column derivatives, edge averaging and
the matching conservative transpose. The same transpose supplies Hamiltonian
energy inflow; the original absolute-stencil timestep bound is retained.
Reference states agree at roundoff, and operator/transpose/variance checks
cover both coastal and open geometry. Combined installed-wheel coverage is
1190 passing tests with 2 skipped, using the established portable fixture policy.
Closure time decreases 28–48% across two CPU timing pairs; closure-only peak
process memory decreases 26%, while full-process peak remains about 3.3 GB.
Production defaults remain unchanged.

The [energy feedback pass](../verification/ocean/gmredi/feedback/README.md)
adds optional `EddyMixingLength` GM strength and `EddyDissipation` directly to
full-H thermal energy. The kinetic fraction, length, efficiency and decay time
are explicit uncalibrated choices. No implicit seed/floor or TKE transfer is
introduced. Prescribed behavior matches all 487 reference tensors bitwise.
Fifteen front/channel experiments retain local closure within 3.64e-12 J/kg;
the short channel run is not baroclinic-instability/climate qualification.
Installed-wheel portable suite: 1203 passed, 2 skipped. At 16384×40,
prescribed/feedback-plus-decay closure medians are 2.420/2.497 s; estimated
full-step difference is about 0.4%, within timing variation. CPU float64 only.

The [dynamics memory pass](../verification/ocean/dynamics-memory/README.md)
shortens temporary tensor lifetimes in production ocean transport and the
research temperature integrator. Arithmetic, bounds, energy pairing and returned
reports are preserved. All 486 captured state/tendency/ledger/backward tensors
match the preceding installed wheel bitwise. This pass does change production
transport source; its candidate is tested through a rebuilt installed wheel.
Portable suite: 1203 passed, 2 skipped. Dynamics peak RSS at 16384×40 falls
3.298 → 2.669 GB (19.1%); timing samples overlap (medians 18.442/17.966 s).
These are uncompiled CPU float64 measurements, not GPU/backward-memory claims.

The [donor-reference work pass](../verification/ocean/donor-work/README.md)
skips discarded inner FCT budgets when the selected reference scheme is donor.
It retains all returned fluxes/bounds/checks and the outer energy-consistent
higher-order corrections. All 486 captured output/backward tensors are bitwise
identical to the preceding memory-optimized wheel.

The [documentation index](../docs/README.md) describes the atmospheric and ocean
APIs, state ownership, stepping, forcing and verification scope. The stratified
ocean API is available on main. Run `examples/ocean_stratified.py` for explicit
stepping and adaptive remapping. See [ocean scope](../docs/OCEAN_INTEGRATION.md)
for feasibility constraints and outstanding qualification.

The [rotation/PV audit](../verification/ocean/ROTATION_PV_AUDIT.md) identifies
shared corner-association/intersection inconsistencies and a separate variable-
thickness PV-flux mismatch. It includes the recovered 16,384-cell atmosphere
mesh. The [JW-A initial-balance check](../verification/ocean/JWA_ROTATION_BALANCE.md)
shows 23.6% lower momentum RMS for the geometric comparison with energy closure
retained. The explicit compatible rotation option below implements the correction.
The [equiangular grid](../docs/EQUIANGULAR_GRID.md) provides global integrals,
matched C-grid grad/div/curl/scalar Laplacian and collocated wind/stress adapters.
It is a diagnostics grid, not a dynamical-core mesh. `from_coordinates` supports
centered and ERA5-style pole-sampled global layouts while retaining array order.
See [dataset diagnostic qualification](../docs/EQUIANGULAR_VALIDATION.md).

The explicit `rotation_scheme="compatible"` mesh option supplies the corrected
geometry and PV/carrier-flux rotation to dry/moist atmosphere and active ocean.
See [usage](../docs/COMPATIBLE_ROTATION.md) and
[validation](../verification/ocean/ROTATION_CORRECTION.md). Historical defaults
remain reproducible; long-run and coastal PV behavior remain unqualified.

The [forced-column campaign](../verification/ocean/COLUMN_CAMPAIGN.md) records
32 cases against merged main: all 26 active scalar-mixing cases reject, while
six momentum/TKE controls reach 48 h. Next task: energy-affordable adjacent-layer
scalar mixing with positive local TKE; retain guards and rerun the fixed matrix.
No production code changes accompany this evidence. Installed-wheel regression:
985 passed, one CUDA skip.

The [energy-limited mixing candidate](../verification/ocean/ENERGY_LIMITED_MIXING.md)
reduces conservative adjacent-layer exchanges to affordable Hamiltonian work.
All 20 one-hour forcing/startup cases complete; exact-zero TKE still cannot
bootstrap turbulence. Active profile convergence remains unqualified.

The [sustained mixing campaign](../verification/ocean/SUSTAINED_MIXING.md)
records 23/23 completed 48-hour cases with tight budgets. TKE profiles remain
timestep/vertical-resolution sensitive, and local weak-TKE layers depend strongly
on the numerical trial factor. Next: qualify a less factor-sensitive coupled
exchange or physics subcycling before physical entrainment claims.
See the [surface TKE startup design](../verification/ocean/TKE_STARTUP_DESIGN.md)
for a proposed prescribed energy flux. No source is added in this branch.

The [mixing cost experiment](../verification/ocean/MIXING_COST.md) reuses
sweep-invariant thermodynamics with exact default-trajectory agreement. A research
analytic work predictor reduces frozen-input CPU closure cost, but leaves timestep
sensitivity essentially unchanged; it is not a supported default. Next candidate:
a bounded predictor/corrector of coupled momentum/TKE/scalar coefficients, judged
by runtime at matched profile accuracy. No physical surface TKE source is added.

The [coupled column prototype](../verification/ocean/COUPLED_COLUMN.md) couples
end-TKE diffusivities, native momentum loss, conservative scalar transport, TKE
transport and dissipation. It is research-only. A cautiously damped solve completes
one-hour dt150/300/600 wind runs, but is expensive; accelerated solves fail the
longer matrix. No supported solver replacement or larger-step qualification is
claimed. Next: robust coupled residual solve, then matched-accuracy cost tests.

The [linear-EOS control](../verification/ocean/LINEAR_EOS_CONTROL.md) separates
linear density, constant-cp calorics and exact affine mixing-work evaluation.
Linearization alone does not cure accelerated failures. Exact affine work completes
five of six one-hour cases, but dt600 and the 48-hour attempt still reject. Next:
cancellation-safe JMD95 work evaluation before assuming the local TKE design or
nonlinear solver alone is responsible. Supported runtime code remains unchanged.

Earlier handoff entries below are historical records, not current instructions.

---

# Current ocean handoff — adaptive thermal ALE allocation

This branch follows draft #41 at 6dec5c01ab3353f33fbb9bd39a85bf5c394dc748.
Read [ADAPTIVE_THERMAL_ALE.md](../verification/ocean/ADAPTIVE_THERMAL_ALE.md).
The research-only AdaptiveThermalRemapper performs layerwise mass-weighted
linearized projections with full nonlinear local Hamiltonian and entropy checks.
It resolves the three weak-stable cases rejected by the uniform allocation,
without changing tolerances, target grids or provisional conservative fields.
All 16 audits and eight feasibility cases complete. Matched 8/32/64-layer waves
(.05 period, 197 remaps) retain essentially unchanged salinity-projection errors
and roundoff-level column energy closure. The method is not a certified global
optimizer and rejects rank/domain/nonconvergence failures.

Validation: installed-wheel portable suite 816 passed/one CUDA skip; 164 legacy
ocean tensors exact; 142 moist and 93 dry portable comparisons pass. No runtime,
rotation, atmosphere, fixture or default changes. No GPU/long-run claim.
Next: qualify repeated resets near neutral stratification and front cycles, then
consider thermocline-aware weights or target-grid adaptation with explicit budgets.

---

# Current ocean handoff — conditional Hamiltonian ALE closure

This branch follows #40. Read [HAMILTONIAN_ALE.md](../verification/ocean/HAMILTONIAN_ALE.md).
The research HamiltonianRemapper follows potential-enthalpy remapping with a
column-local nonlinear energy solve. Column kinetic ownership uses the actual
interpolation transpose; thermal and dynamic-enthalpy terms use the original H.
The explicit vertical allocation is a uniform temperature increment per column.
Salt, passives, thickness and momentum retain their provisional conservative values.

Short 8/32/64-layer waves complete 197 remaps with accumulated remap energy changes
about −0.00010/+0.00022/+0.00017 J/m² (previously +88/−132/−167 J/m²). Per-column
energy residuals are around roundoff. Wave errors remain essentially unchanged.
This corrects only remap energy, not finite-timestep drift.

IMPORTANT SCOPE: the root must also satisfy column entropy nondecrease. Three weak
stable stratification cases in the explicit feasibility sweep fail this condition
and are rejected without state mutation or fallback. This is a conditional research
projection, not a universally feasible production remapper. No claim that every
possible allocation fails follows from this particular policy's rejection.

Validation: 799 installed-wheel portable tests passed, one CUDA skip; 164 legacy
ocean tensors exactly unchanged; atmosphere portable comparisons pass. Sixteen
focused tests include energy ownership, independent derivatives, domain/entropy
rejection and combined-step accounting. Rotation/runtime/defaults unchanged.
Next work: feasibility-aware grid/allocation choices and longer wave qualification,
while preserving the failure evidence. Leave draft/unmerged. No GPU/climate claim.

---

# Current ocean handoff — potential-enthalpy remap experiment

This branch follows #39 and adds an explicitly selected research EnthalpyRemapper.
Read [ENTHALPY_ALE.md](../verification/ocean/ENTHALPY_ALE.md). It conservatively
projects potential enthalpy and salt, then reconstructs the existing entropy state.
The density EOS, Hamiltonian, sharp-front solver, momentum remap and grid policy
are unchanged. All installed runtime files and atmosphere remain unchanged.

In short wave trajectories, the dominant ~63 kJ/m² reference-thermal loss disappears:
total remap energy change is +88 J/m² at eight layers, −132 J/m² at 32, and −167 J/m²
at 64. These remaining dynamic-enthalpy changes are not negligible relative to the
tiny wave energy. Entropy is produced by the mixed thermodynamic state and explicitly
accounted. The wave accuracy tradeoff remains visible; no total-energy-conserving
or universally entropy-stable PLM claim is made.

Wave comparisons use column SALINITY content so both remap variants share a
conserved observable. Runs cover 0.05 period; they are not full-period qualification.
Validation: 783 installed-wheel portable tests passed, one CUDA skip; 164 legacy
ocean tensors exactly unchanged. Twenty focused tests include repeated remaps,
complete-step entropy accounting and one derivative check. Leave draft/unmerged.
The next step is a local full-Hamiltonian treatment of the remaining mechanical
energy changes, together with wave and mixing accuracy checks; no global heat fix.

---

# Current ocean handoff — entropy ALE integration

This branch combines draft #38's entropy/salt sharp-front candidate with the
unchanged vertical remap machinery from #32. Read
[ENTROPY_ALE.md](../verification/ocean/ENTROPY_ALE.md) before interpreting success.
The new research wrapper conserves native entropy/salt/passive contents and edge
momentum, and reports energy and temperature-content changes separately. It does
not turn remapping into energy-conserving physical mixing. Rotation remains frozen.

Original-remap full-period wave RMS improves with vertical refinement: approximately
0.442/0.268/0.191/0.155/0.137 at 4/8/16/32/64 layers, versus 0.0627 without remap.
Energy defects do not decrease monotonically. Integrated entropy/ALE trajectories
are explicitly short (0.05 period); they exercise actual remapping, not just a
non-triggering grid policy. Reference-thermal energy loss is an unresolved issue.
Smooth single-remap temperature RMS decreases from 0.0703°C at eight layers to
0.00319°C at 64. Layer count alone is not a qualification criterion.

Validation: 763 installed-wheel portable tests passed, one CUDA skip; all 164
legacy ocean tensors exactly unchanged; 142 moist/93 dry atmosphere portable
comparisons pass. Nine new integration tests and the original 18 ALE tests pass.
Next scientific work should address the remap's thermodynamic energy defect and
required-remap wave accuracy, then longer integrated runs. No climate, GPU,
long-backward or atmosphere-coupling qualification. Leave draft and unmerged.

---

# Current ocean handoff — sharp-front transport research

The sharp-front pass builds on draft #37 (`bf5ad5cb8887ec05d26e0566dde0c636daf0676a`).
Read [the report](../verification/ocean/SHARP_FRONT.md) for derivation and measured limitations.
Rotation, kinetic reconstruction, installed runtime, defaults, fixtures and tolerances remain frozen.
A local flux-correction target controls entropy, salt and passives; a matched Hamiltonian
work budget blends active corrections toward the parent when needed for zero-velocity continuity.
Passive local bounds survive this blend; active local bounds are conditional. Temperature
has no maximum principle. No post-step clipping or ocean import from atmosphere is added.

The isolated 64-cell sharp front stays within SP 34–36 and passive 0–1 to roundoff,
compared with parent SP 33.235–36.773 and passive maximum 1.279. Smooth-profile
observed orders fall to about 1.6–1.7. A two-hour, 32-cell, three-layer active comparison
also preserves these SP/passive bounds; temperature still overshoots its initial range.
Energy drift improves from −43.05 to −5.52 J/m² on timestep halving. Numerical entropy
production is recorded explicitly and is not a calibrated physical mixing closure.

Validation: installed-wheel portable suite 736 passed, one CUDA skip; all 164 legacy
ocean tensors exactly unchanged; atmosphere portable comparisons pass (142 moist,
93 dry tensors). Fourteen focused tests cover independent energy derivatives/work,
Euler/SSP budgets, global admissibility, passive local bounds and single-edge zero
crossings with other faces limited. No GPU, long-run, full backward or ALE qualification.
Next work is broader front-candidate wave/jet qualification and the smooth-extrema
accuracy tradeoff; smaller rotation residuals are not a prerequisite. Draft and unmerged.

---

# Current ocean handoff — frozen-candidate qualification

This branch measures draft #36 at
`705720c79e38c2f07de39d45a33c9ede50707b87`; it does not change the candidate.
Read [the campaign report](../verification/ocean/QUALIFICATION_CAMPAIGN.md)
and its compact per-case JSON evidence before interpreting conservation as
accuracy. The campaign covers three-period nonlinear internal waves, seven-day
Williamson jets, one-day flat/sloping stratified rest, and isolated smooth/sharp
scalar transport. CPU float64 only; no GPU or backward qualification.

Smooth transport converges at approximately second order, but sharp fronts
oscillate beyond their initial extrema. Passive nonnegativity is not a maximum
principle. Rotating-jet drift persists under timestep refinement even though
energy loss improves; the fine initial tests show slower kinetic/rotation convergence than pressure.
Initial-balance tests extend to 65,536 cells, plus a mesh-relaxation comparison.
Flat/sloping stratified rest stays near roundoff. These findings remain exposed,
not corrected or assigned subjective acceptance thresholds in this branch.

Next numerical work should separately address sharp-front limiting with the
Gibbs/work/entropy pairing intact, and joint rotation/kinetic reconstruction
consistency. Then rerun these frozen cases before active runtime promotion,
baroclinic-growth qualification and ALE composition. ALE #32 remains separate;
no coupled atmosphere claim follows. All installed runtime files, defaults,
fixtures and tolerances are unchanged. No oversized artifacts are uploaded.

---

# Current ocean handoff — Gibbs/entropy transport candidate

Dependent on #35 at `c3e9d6cdf39f4d978ed30cfb9dc22d660f7c4e39`, branch
`ocean/entropy-compatible-transport`. New research state stores entropy and
salt contents, with explicit temperature recovery for unchanged JMD95 density.
The physical Hamiltonian is the same as #35. Surface calorics are derived from
GSW/TEOS-10; this is explicitly borrowed thermodynamic physics, not a new EOS.

Read [provenance, derivation, budgets and limits](../verification/ocean/ENTROPY_TRANSPORT.md).
Ocean-owned Gibbs face means cancel reference-caloric pressure; entropy-flux
changes are attached to actual salt-flux changes, adapting atmospheric ideas
without imports. Positive limiter work is mechanically paired; negative work
becomes nonnegative heat. The tilted-layer entropy failure in #35 is removed.

New per-incidence amount allowances recover the high trace as an individual
edge's velocity vanishes, even while other edges remain limited. Tests cover
that stronger limit as well as whole-flow rest. Positive salt, nonnegative
passives, energy work and every Euler entropy-source ledger are checked.

Scope: strictly **0 < SP < 42**, interior reference temperatures, nonnegative
passives; no salt floor. Exactly fresh active water is unsupported. Limiting
enforces admissibility, not local extrema; full stages leaving the nonlinear
caloric domain are rejected. No automatic dt retry or exact finite-step energy
claim. Equal heat allocation is numerical, not a calibrated mixing closure.

Installed-wheel portable: **717 passed, one CUDA skip**, including 20 new
tests. All 164 legacy-ocean tensors exactly equal; atmospheric portable checks
pass. Independent pressure refinement is about second order; 0.05-period
internal-wave errors decrease at 64/256 cells. Temporal energy refinement is
about third order in the tested short case. Long-wave/jet, GPU, performance and
full backward qualification remain open. All 100 runtime Python files, defaults,
fixtures and tolerances are unchanged. Keep drafts unmerged; ALE #32 separate.

Next: transport accuracy/overshoots, sustained wave phase/damping and rotating
balance; assess the per-face budgets' diffusion, then decide opt-in runtime
promotion and ALE composition. The new stepper remains a research candidate.

---

# Previous ocean handoff — seawater calorics and enthalpy coordinates

Dependent on #34 at `81481b0b81dcd193666dde86db265b82b7c70d61`, branch
`ocean/seawater-caloric-reference`. All 100 installed runtime Python files
remain unchanged. New research code fits one surface Gibbs potential to GSW
3.6.23 evaluations and derives enthalpy, entropy and heat capacity analytically.
Temperature scale and reference-composition salinity conversion are explicit.
JMD95 still supplies density; this is not a switch to full TEOS-10 dynamics.

Read [derivation, independent reference checks and limits](../verification/ocean/SEAWATER_CALORICS.md).
A small research state stores potential enthalpy content and recovers theta
for JMD95. Analytic transformed covectors and a matched centered force close
spatial work; signed thermal conversion tracks the nonconservative thermal
inventory contribution. Salt, volume and passive inventories remain conserved.
The same energy/entropy definitions also drive a separate thermodynamic
exchange reference. No forward autograd or atmospheric imports are added.

The tilted-layer counterexample still decreases entropy with calibrated
calorics. Do not promote this as a complete bounded active runtime stepper.
Positive salt alone also fails to guarantee joint thermodynamic admissibility:
the extreme exchange test is rejected outside the declared reference domain.

Installed-wheel portable suite: **697 passed, one CUDA skip**, including 17
new tests; 164 ocean comparison tensors exactly equal; atmospheric portable
comparisons pass. Independent GSW measurement runs outside the checkout and
is required in hosted CI. Reference data and compact results are committed;
all uploaded files stay below 128 KiB. No default, fixture, tolerance or ALE
change. Keep drafts unmerged. GPU, long runs and performance are unqualified.

Next: a joint enthalpy/salinity/geometry face construction with both the
Hamiltonian work identity and entropy inequality, plus full Euler caloric
admissibility, before runtime adoption and ALE composition.

---

# Previous ocean handoff — thermal work and entropy audit

Dependent on #33 at `ae8d1a1348fd154bc5a9c0fcda8b296eeac95664`, branch
`ocean/thermodynamic-work-closure`. All runtime files remain unchanged; new
research code/tests use explicit constant-cp and idealized composition entropy.
JMD95 density is retained. These calorics are not empirical seawater validation.

Read [the derivation, counterexamples and next boundary](../verification/ocean/THERMAL_WORK.md).
Signed thermal conversion closes instantaneous energy work without a force jump
at zero velocity, while accounting explicitly for changed temperature content.
However, that equal-endpoint thermal allocation decreases entropy on tilted
layers. Do not promote it as a bounded active ocean stepper.

A separate fixed-geometry thermodynamic exchange reference conserves spatial
energy/salt and produces nonnegative entropy, including a limited salt outflow
budget. It is not an advective-limiter repair. Large finite Euler stress updates
can still decrease entropy; do not infer a finite-step law from the spatial proof.

Installed-wheel portable suite: 680 passed, one CUDA skip; 21 new tests. The
164-tensor ocean capture is exact, and atmospheric portable comparisons pass.
No new runtime default, fixture, tolerance or ALE change. Keep drafts unmerged.
Next: validated reference calorics and matched thermodynamic face/exchange
operators, with stage positivity and entropy accounting, before runtime adoption.

---

# Previous ocean handoff — bounded horizontal transport first pass

Base main `5841cda8b4585418b18f0ba0486315870b1a59b2` includes JMD95 #31.
The independent `ocean/bounded-transport-first-pass` branch adds ocean-owned
donor/FCT volume/content ledgers, actual-carrier Euler budgets, all-face bounds,
and a research composition with the existing centered JMD95 momentum tendency.
It borrows atmospheric transport ideas without importing atmospheric code.
T and S are independent concentrations; no sum-to-one species constraint.

Read [derivation, measurements and limits](../verification/ocean/BOUNDED_TRANSPORT.md).
Installed-wheel suite: 659 passed, one CUDA skip; 17 new tests. The 164-tensor
legacy-ocean comparison is exact and atmospheric portable comparisons pass.
The active research composition preserves scalar bounds and inventories but
has a measured energy residual. The diagnostic all-mechanical pairing closes
work and reintroduces a zero-velocity force jump; it is never installed in a step.
No new active runtime stepper, default change, thermal reservoir or fixture change.

Keep this draft unmerged. Next: derive a physical thermodynamic treatment of
limiter work, preserving T/S inventories and continuous forces, before promoting
a bounded active stepper. ALE #32 remains separate; its composition and energy
accounting are later work. Long active runs, GPU and performance are unqualified.

---

# Previous ocean handoff — active JMD95 Hamiltonian candidate

User-directed numerical extension of #30, on `ocean/jmd95-hamiltonian`.
New opt-in JMD95Dynamics/JMD95Energy use active potential T and practical S,
a fixed-datum buoyancy integral, analytic fixed-content energy derivatives,
and centered energy-paired scalar fluxes/pressure. Use checked_ssprk3 explicitly
for full-Euler stage rejection. No atmosphere imports in the new ocean modules;
all pre-existing runtime files, defaults, fixtures and tolerances are unchanged.

Read [derivation, evidence, reproduction and limits](../verification/ocean/JMD95_HAMILTONIAN.md).
Installed-wheel suite: 642 passed, one CUDA skip; nine new tests.
Spatial work closes to roundoff; independent pressure refinement is about second
order; short internal-wave errors decrease with refinement; temporal order is
about three. This is adiabatic, centered, unforced and experimental: no bounded
mixing, heat budget, Poisson/Jacobi proof, long-run or GPU qualification.
The rotation/kinetic reconstruction issue from #28 remains open.
Keep the dependent draft unmerged. Next: rotating/many-period stratified tests
and a separately derived bounded/mixing energy budget.

---

# Current ocean handoff — three bounded milestones, no runtime adoption

Main baseline: `e959b7005832a5041e082b6e300838e15bfbaa9e` (merged #26/#27).
Draft #28 diagnoses rotating reconstruction; draft #29 establishes actual-carrier
admissibility limits. This dependent design derives linear-Boussinesq gravitational
energy and matching active-content work **outside the numerical package**.
Read [the derivation, independent probes and review gates](../verification/ocean/BOUSSINESQ_ENERGY_DESIGN.md).
Local installed-wheel suite: 633 passed, one CUDA skip. No active timestep,
new selectable model, default change, atmospheric numerical/policy change,
fixture replacement or tolerance change. Original evidence is retained.

Priorities: review joint rotation/kinetic consistency; introduce an explicit
per-stage acceptance policy without clipping; validate proposed active pressure
accuracy and rest before implementing a separately selected stratified candidate.
No long-run, GPU/compile or long-backward qualification. Keep drafts unmerged.

---

# Current ocean handoff — transport admissibility after balance diagnosis

Baseline remains `e959b7005832a5041e082b6e300838e15bfbaa9e`. Draft #28
records spatial reconstruction limitations without changing production. This
dependent milestone demonstrates why positive h and conservation are insufficient
for passive bounds, and derives the actual carrier-outflow restriction.
Read [the stage results and next implementation boundary](../verification/ocean/TRANSPORT_ADMISSIBILITY.md).
Local installed-wheel suite: 627 passed, one CUDA skip. Archived defaults,
atmospheric runtime/policy, fixtures and tolerances are unchanged. Do not merge
or promote a new ocean default. Next: explicit per-stage acceptance design,
and a separate active Boussinesq energy/transport derivation before implementation.

---

# Current handoff — ocean rotating-flow investigation

Starting main: `e959b7005832a5041e082b6e300838e15bfbaa9e`; GitHub and ancestry
confirm #26/#27 merged. Original atmospheric worktrees remain untouched.
The reference ocean remains default. Runtime and fixtures are unchanged.
Installed-wheel local validation: 619 passed, one CUDA skip; both atmospheric
portable tools and ocean examples pass. The 64-cell five-day replay is exact;
larger regenerated meshes reproduce reported errors without claiming bitwise
geometry equivalence. Reconstruction moment defects persist; no correction is
promoted. Actual-carrier transport admissibility is the next independent milestone.
Read [rotating-flow diagnosis](../verification/ocean/ROTATING_BALANCE.md).
Older draft/unmerged entries below are historical snapshots.

---

# Current handoff — Williamson rotating-balance measurements

Recovered publication work on 31 October 2026: 615 installed-wheel tests pass,
one CUDA skip; original artifact hashes and a new frozen-input replay are exact.
See `verification/ocean/recovery_results.json` and the recovery section of the
report below. The publication subset omits four artifacts over 128 KiB; read
`verification/ocean/publication_omissions.json`. The full environment manifest and detailed replay report are also omitted;
original artifact hashes, scientific JSON summaries and 64-cell frozen inputs
are retained. Original local evidence remains unchanged.
#26 and its dependent verification publication remain drafts for review.

The separate verification branch leaves every runtime file unchanged. Read
[the measured errors, balance terms and limitations](../verification/ocean/WILLIAMSON.md).
Five-day thickness/normal-velocity RMS errors decrease over 64/256/1024 cells,
but initial rotation and kinetic-gradient consistency is weak/nonmonotonic.
Energy cancellation does not establish balanced-flow accuracy. Investigate this
separately before promoting the candidate or extending its scientific claims.
Integration remains draft #26, based on corrected atmospheric main. Keep both
integration and verification unmerged for review.

---

# Current handoff — ocean integration onto corrected atmospheric main

This branch integrates the reviewed ocean #23/#24 history onto main
`4ec610ed25c818e60863a8f8b772107b33f9251c` (including #18/#19 and #25).
Ocean runtime is byte-identical to #24 head `8936334`; all non-ocean runtime
is byte-identical to starting main. The archived ocean remains the default;
constant-density energy pairing is explicit and T/S remain passive there.

Read [integration evidence](../verification/ocean/INTEGRATION.md). Atmospheric
regression remains `corrected-gibbs-v1`; historical fixtures and tolerances are
unchanged. Scientific drivers now require an explicit pinned `--ocean-revision`
in addition to the existing structural/numerical pins for this combined package.
Unknown or modified files are still rejected. No shared numerical code changes.

Williamson rotating-balance verification belongs to a separate dependent change.
Keep these drafts unmerged for review. Earlier handoffs below are historical
snapshots; their merge-status statements describe their original dates.

---

# Current handoff — atmospheric integration and versioned references

Main is 6c5bf938503b357ba01c50ab99ae7e2cc770e90a (#25). Ocean #23/#24 are not ancestors of main.
This isolated stack preserves the original #18/#19 commits and artifacts; no ocean changes or expanded campaigns.
Investigation and numerical correction remain separate. See verification/ATMOSPHERIC_INTEGRATION.md.

Current regression uses **corrected-gibbs-v1**, pinned to integrated runtime
`d972f55683bf40b4edf35d1f5193949ff420cb0d`. Historical scientific baseline and
fixtures remain unchanged. Local installed-wheel suite: 585 passed, one CUDA
skip; both original-to-integrated captures match exactly (419 tensors each).
See the integration report for commands, quantities, provenance and CI status.

## Historical numerical-fix handoff (superseded reference policy)

# Current handoff — proposed paired Gibbs numerical fix

The separately authorized fix is implemented at
`a7facc1bcdb88f7dc9c10f4fb6059f29b0a9bac7`, dependent on open #18.
Read [results, pairing audit and reproduction commands](../verification/GIBBS_FIX_RESULTS.md).
Only `gibbs_means.py` changes at runtime: total-density logarithmic mean times
average condensate fraction, with entropy/composition/specific-volume traces
recomputed together. No limiter, ledger, defaults, fixture or tolerance edits.

All 22 old/new C5 cases completed; constant-composition drift falls from up to
5.897e-6 to 5.465e-16. Deformational nonmonotonic convergence remains unresolved.
C2 sweeps and unaffected dry/centered/ARK4 captures are exact; C3/C4, zero-cloud
one-sided derivatives and existing smooth/active-limiter gradients are recorded.
The candidate is not an internal partial-density mean; the limiter and energy
pairing audit and changed limiter activity are explicit in the results.

Installed-wheel macOS and hosted Linux each report 570 passed, two historical
moist-reference failures and one CUDA skip. Required CI remains red; no failures
are reinterpreted as passes. Six examples and dry portable comparisons complete.
Keep the fix unmerged for review and decide reference policy separately.
Baseline remains `8f5edc749bdd6fe3e0c54b74122d5ec8ab2a8648`; manifests require an
explicit pinned numerical-revision opt-in. No GPU, rollout or IMEX backward
qualification. Historical evidence below remains intact.

---

# Historical handoff — constant-composition face investigation

Separate investigation branch follows #17; no production or fixture changes.
Read the [derivation and bounded probes](../verification/CONSTANT_COMPOSITION_DERIVATION.md)
and the separate, **unimplemented** [numerical-fix proposal](../verification/CONSTANT_COMPOSITION_FIX_PROPOSAL.md).

Candidate condensate weights are total-density logarithmic mean times arithmetic
endpoint condensate fraction. Recompute the entire existing entropy/fraction/
specific-volume tuple. Algebra proves constant-q preservation and the discrete
Gibbs identity; 114 small CPU float64 faces and production toy CP ledgers support
it numerically. Exact zeros and one-sided clouds need no floor or composition
switch. Five focused tests include finite one-sided composition derivatives. Local
installed-wheel suite: 568 passed, one CUDA skip; both portable tools passed.
The coupled candidate is not an internal mean of condensate partial densities;
that limitation and the density-only logarithmic-mean incompatibility are explicit.

Do not activate this candidate, update the baseline, or change frozen fixtures.
Full model work/energy/ledger/gradient checks and small C5 reruns are required in
a separately authorized numerical-fix PR. This does not explain all Case 4 errors.
Numerical baseline remains `8f5edc749bdd6fe3e0c54b74122d5ec8ab2a8648`, with only the
already approved #16 interface extraction recorded separately. No large runs,
GPU qualification or broad transport redesign were attempted.

---

# Historical handoff — C5 horizontal transport evidence, dependent on #16

PRs #13/#14 merged; #16 extraction is ready for review and remains unmerged.
Its required Linux CI passed; downloaded artifacts show 551 portable tests passed,
one CUDA skip, and two separately recorded informational exact-fixture failures.
This dependent branch adds no runtime changes. Numerical baseline remains
`8f5edc749bdd6fe3e0c54b74122d5ec8ab2a8648`; approved interface commit remains
`ae132773e621671f70bfa6a698eebb1a82cffa94`.

Read [C5 methods](../verification/INCREMENT_1C.md) and
[results](../verification/INCREMENT_1C_RESULTS.md). The installed production
transport is exercised with prescribed edge wind at t, t+dt, t+dt/2; wind is
replaced before each Euler and at the final time, carrier/entropy/species evolve.
Independent cell-average references and every-stage incidence audits accompany
16/64/256-cell runs with 120/240 positive steps. Local suite: 563 passed, one
CUDA skip. All 22 development runs completed; smooth/empty-cloud limiting,
inventories, bounds, quadrature uncertainty and dt sensitivity are recorded.

**Negative result:** constant composition drifts in full-period probes, with
maximum stage error 5.897e-6 kg/kg. Frozen Gibbs gas logarithmic means versus
condensate arithmetic means already provide a minimal counterexample. Both CP
interfaces must enter error norms. Do not hide the bottom-interface error or
change the core; a separate derivation/fix proposal is required. Deformational
return errors are nonmonotonic across these coarse grids. C5 is not qualified.

Keep both PRs unmerged. Next queued work remains terrain-rest construction;
vertical/combined transport and larger campaigns remain pending. Do not claim
coupled energy closure, IMEX backward, GPU or atmospheric rollout qualification.

---

# Historical handoff — approved SSPRK3 extraction (#16)

PRs #13 and #14 are merged. Numerical baseline remains
`8f5edc749bdd6fe3e0c54b74122d5ec8ab2a8648`. The sole runtime change is the
approved stage-sequence extraction at
`ae132773e621671f70bfa6a698eebb1a82cffa94` in `bounded_moist.py`.
Read [extraction evidence](../verification/SSPRK3_EXTRACTION_RESULTS.md).
The atmospheric wrapper still validates and returns the same state and ledgers.
The manifest verifier accepts only the original blob or this exact approved
blob, rejecting all other runtime modifications. Keep #16 unmerged for review.

Next: dependent C5 prescribed horizontal transport harness using actual timed
production Euler maps, not copied RK formulas or invented candidate fluxes.
Replace prescribed wind at all RHS times and final output; evolve carrier,
entropy and species. Record discrete divergence and reference quadrature error.
Keep terrain-rest construction queued afterward. No coupled energy, GPU,
IMEX backward or long-rollout qualification follows from this work.

---

# Historical handoff — verification increments 1a and 1b

Baseline remains `8f5edc749bdd6fe3e0c54b74122d5ec8ab2a8648` (merged PR #12).
PR #13 is increment 1a: geometry/provenance and the full C1–C12 tracker.
Its updated head e657729 passed both required hosted runs and remains unmerged
for review. No numerical package source, fixtures or tolerances changed.

Increment 1b is developed separately, dependent on #13. Read the
[tracker](../verification/README.md), [1b methods](../verification/INCREMENT_1B.md)
and [1b results](../verification/INCREMENT_1B_RESULTS.md).
It adds scalar-energy AD/analytic/FD sweeps (C2), component work matrices including
fixed-lid reservoir and bounded heat (C3), and observation of the three actual
production Euler stages with independent incidence/inventory audits (C4).
The shared manifest approach archives drivers, geometry, prognostic inputs,
directions and actual stage diagnostics. No RK formulas are duplicated.

Small 16/3 and 32/4 cell/layer CPU float64 cases run first. Local installed-wheel
suite: 548 passed, one CUDA skip. Broad campaign qualification remains pending.
No IMEX backward, rollout or GPU support is inferred from these diagnostics.

Next queued work is prescribed horizontal/vertical/combined transport (C5), then
physically consistent terrain-rest construction (C6). Do not treat the current
nonuniform-terrain diagnostic states as balanced rest. C10 integrated budgets,
C11 Held–Suarez statistics and C12 repeat/restart equivalence remain explicitly
pending. Numerical defects require separate reproductions/proposed fixes;
keep the runtime frozen, and do not silently expand benchmark physics.

---

# Previous handoff — implementation freeze for verification

Final bounded cleanup follows merged PRs #9–#11. Read the concise
[README](../README.md), [cleanup results](../docs/FINAL_CLEANUP_RESULTS.md), and
[verification handoff](../docs/VERIFICATION_HANDOFF.md). Conda packaging is deferred.
Recommend freezing the implementation after review, not another stylistic refactor.

IMEX has only the analytic ARK4 operator: obsolete operator/compile fields are
removed, default configs work, and public steppers preserve their effective
solver settings. Bounded moist heat release is intrinsic; release_as_heat is
removed from constructors, with its inactive branches deleted. Tensor-only
numerical paths no longer use v(x); standalone Field boundaries remain intact.
The pinned Held–Suarez archive comparison is now a committed developer tool.
No equations, stage formulas, species ledgers, boundary accounting or fixtures
were changed. Class-instance ownership and gradient connections remain.

Installed-wheel local CPU float64: 536 passed, 1 CUDA skip; portable tools pass
235 retained tensors. Existing 298 pre/post captures and full solver records,
15 additional default-step/bounded-gradient tensors, and 132 Held–Suarez archive
comparisons are exact. All explicit/ARK4/forcing example commands run; the moist
ARK4 example uses smooth positive composition, not the bounded sharp-cloud case.
Frozen exact/hosted outcomes are reported separately in results and the PR.

The next phase needs reproducible benchmark drivers, references and convergence
metrics. JW initialization and HS forcing exist; topographic rest requires a
consistent pressure setup, standalone dry tracer transport is absent, and a
hydrostatic mountain-wave case needs specification/initialization and attention
to the fixed lid and absent absorbing/open boundaries. No new benchmark physics
was added. IMEX backward, long-rollout/GPU and general limiter-switch derivatives
remain unqualified. Report missing capability work separately from verification.

---

# Historical handoff — readable retained atmospheric paths

The three dependent readability PRs start from merged PR #8: #9 removes obsolete
public paths; #10 consolidates retained equations and ownership; the final slice
reconciles current guidance. Read [current paths and timestep traces](../docs/CURRENT_PATHS.md),
[state/model examples](../docs/STATE_OWNERSHIP.md), and
[changes and evidence](../docs/READABILITY_RESULTS.md). Earlier reports are indexed
under [history](../docs/HISTORY.md), not current API instructions.

DryAtmosphere owns conservative dynamics with DrySSPRK3 or DryIMEX instances.
Moist default is bounded SSPRK3 with heat; centered ARK4 is an explicit choice
without species bounds. Required centered/donor/limiter ingredients and wave,
solver, preconditioner and transfer infrastructure remain. External dry method
binding/recipes are gone. ScalarTransportState names shared entropy/theta contents
without dry thermodynamic disguise, conversion or hidden state ownership.

Local installed wheel: 519 passed, 1 CUDA skip; both portable tools (235 retained
quantities) and examples pass. All 298 pre/post tensors and complete ARK4 solver
diagnostics exactly equal merged PR #8. Fixture files and retained tolerances
are unchanged; 100 removed canonical-core paths are explicitly retired. Frozen
exact mode fails separately on this macOS CPU. GitHub outcomes are recorded in
the results and PR descriptions, not inferred from local checks. No IMEX backward,
full-rollout or accelerator qualification follows from this refactor.

Held–Suarez thermal relaxation and Rayleigh drag remain as a standalone
[source](../docs/HELD_SUAREZ.md), with a runnable forced-step example and separate
thermal/drag budget contributions. Explicitly sum it with conservative dynamics
at each SSPRK3 stage; model(state, dt) alone remains unforced. No registry,
process framework, legacy dycore or forced IMEX support is restored. Local updated
wheel: 527 passed, 1 skip; both portable tools and all three examples pass.
Original forcing method ASTs and 132 tensor comparisons are exact, including
forced stages, energy and representative gradients. Hosted results are in PRs.

Next specific readability work, if requested: inspect the remaining dry State
uncached diagnostic/I/O conveniences and clarify their model/external boundaries;
review long analytic pressure-derivative blocks against their adjoint expressions.
Do not combine that work with numerical changes, performance optimization or a
scientific verification campaign. Development remains on GitHub.

---

# Historical handoff — scientific readability, supported-path scope slice

Start from merged PR #8 (849ccb8). Read [the pre-edit map](../docs/SIMPLIFICATION_MAP.md)
and [current paths](../docs/CURRENT_PATHS.md). First branch simplify/supported-paths
removes pressure-prototype solvers, ARK2/3 selectors and CenteredSSPRK3 model
selection; shared ARK4 machinery moves to dry_ark.py/tableau.py without changes
to the retained formulas. Bounded explicit remains default, release_as_heat=True;
centered ARK4 is explicit opt-in and has no bounded species guarantee.

Capture tools/capture_readability.py records retained outputs/stages/ledgers and
gradients outside fixtures. Same-environment pre/post: 298 tensors and complete
solver diagnostics exactly equal. Local installed wheel: 601 passed, 1 CUDA skip;
335 portable fixture tensors and both examples pass. IMEX backward is untested.

Next dependent implementation work: simplify dry equation ownership and remove
superseded dry recipes after extracting required helpers; replace entropy in
mtheta_i with a named shared scalar-transport input. Preserve the baseline capture
and constants/arithmetic/gradients. Final PR reconciles current and historical
guidance. No numerical or performance campaign.

---

# Historical handoff — tensor-only State ownership

PR #7 is merged. The focused branch `cleanup/state-tensor-ownership` makes dry
State/PrognosticFields expose plain tensors, matching the existing MoistState
boundary. Compatible Field inputs unwrap by identity; standalone Field remains
for placement-aware mesh/regridding. Dry IMEX accesses were adjusted mechanically.
No operators, arithmetic order, fixtures, tolerances, bounded ledger, moist
steppers or private entropy-adapter method bodies were changed.

Read [ownership rules, dry/moist examples and validation](../docs/STATE_OWNERSHIP.md).
Models own geometry (including column topography), dynamics and stepping setup;
states borrow geometry and share prognostic tensors. Dry model binding now rejects
unrelated geometry. Explicit state_to_model preserves gradients; mismatched
stepping dtype/device and implicit tracer casts are rejected. Derived dry fields
are available through model.physical_fields(state), with legacy State diagnostic
methods retained as uncached compatibility helpers. Xarray stays external.

Local installed wheel after PR review: 603 passed, 1 CUDA skip; both portable tools and examples
pass. All 335 capture tensors plus 47 additional forward/gradient tensors are
exactly equal pre/post on the same CPU environment. Frozen-fixture exact mode
still fails separately on this macOS host. No new accelerator/full-rollout claim.
GitHub check status is recorded separately in the PR. Development remains on GitHub.

PR #8 review follow-up fixes coarse Schur tracer restriction to use axis -3 for
[..., cell, full, tracer]. Three regression cases exercise actual transfers
with zero, one and two batch axes and check exact weighted values/shape without
input mutation. This covers coarse construction, not a complete batched solver.
Retained consumers were audited; other Field metadata accesses serve explicit
Field operations or schema metadata, not state tensors. Operators are unchanged.

Remaining legacy boundaries: private entropy in mtheta_i, dry State convenience
methods/attrs/restart shell, and the older dry recipe configuration. Keep future
cleanup of those interfaces separate from numerical changes and verification.

---

# Historical handoff — bounded tensor tolerance and one-step gradients

PR #6 was merged after confirming both required CPU checks at its final head.
The separate branch `fix/bounded-tensor-tolerance`,
[PR #7](https://github.com/kjhall01/vfs-a/pull/7), changes only bounded_transfer's
flux-sum validation to the equivalent tensor-valued inequality, preserving the
128*eps scale, finite-error rejection, operators, defaults and species ledger.
There is no detach, disabled-autograd workaround or limiter redesign.

Read [the fixed gradient failure, measurements and remaining limits](../docs/BOUNDED_GRADIENT_LIMITATION.md).
Backward now completes through one bounded SSPRK3 step for wind, ps, entropy
and water. Smooth CPU float64 directional checks use three finite-difference
sizes with inactive limiter margins. A sharp-cloud case also agrees along the
tested support-preserving directions with stable active masks and subcycle counts.
A controlled switch has different left/right derivatives: autograd follows the
selected branch, not a globally smooth limiter. The donor-count scalar-conversion
warning remains. No further backward exception appeared in these probes.

Installed-wheel results and any hosted CI evidence are recorded in the linked
document, separately from frozen-fixture exact failures. Same-environment
pre/post forward captures are exact; fixtures and portable tolerances are unchanged.
No full-rollout, arbitrary-switch, higher-derivative, IMEX-backward or accelerator
backward qualification is claimed. Positive vapor remains required; no floor,
new physics, integration scheme or scientific verification campaign was added.

Next work must distinguish fixed-branch derivatives from switch behavior; do not
turn this narrow fix into a limiter redesign or broad backward-support claim.
Development remains on GitHub.

---

# Historical handoff — moist module ownership and explicit steppers

PR #5 is merged. The ownership branch is `api/moist-module-ownership`, published as
[PR #6](https://github.com/kjhall01/vfs-a/pull/6).
Read the [module API](../docs/MOIST_MODULE_API.md) and
[validation results](../docs/MOIST_MODULE_RESULTS.md).
MoistAtmosphere registers mesh, column and dynamics once; dynamics owns kernel.
BoundedGibbs and the explicit stepper instances are plain non-owning collaborators.
Components cannot be replaced/deleted; borrowed references are checked before
advancement. IMEX binds its solver once and retains per-step wave construction.

Default bounded SSPRK3 still delegates to the exact existing Euler amount ledger
with release_as_heat=True. CenteredSSPRK3 and CenteredIMEX (existing ARK2/3/4
objects) are explicit opt-ins. There is no bounded IMEX option, generic RHS
substitution or duplicated RK formula. Centered IMEX rejects inadmissible stages;
it does not provide bounded species transport. Positive vapor remains required,
with no new floor. Private entropy adaptation and dry APIs remain unchanged.

Move the module before initialization. state_to_model explicitly converts only
prognostic tensors on identical shared geometry, retaining gradients. state_dict
is not a simulation restart: geometry layout and numerical/stepper configuration
must be reconstructed separately. See the API for supported ownership operations.

The [pre-existing gradient limitation](../docs/BOUNDED_GRADIENT_LIMITATION.md)
blocks gradient-enabled bounded timesteps even though diagnostics and conversion
retain gradients. Its allclose assertion remains unchanged; any fix must be a
separate narrow change. Local CPU float64 forward regression, short diagnostic
and centered one-step gradient probes, and one MPS float32 smoke are distinct
results, not full-rollout/accelerator numerical qualification. CUDA is unavailable.

Next: review this ownership PR and, separately, address the allclose scalar
validation failure without changing tolerance semantics or hiding gradients.
No new physics, integration scheme or scientific verification campaign belongs
in this change. Development remains on GitHub.

---

# Historical handoff — centered moist readability

`moist_conservative.py` now expands packed statements, uses consistent formatting
and names energy/transport intermediates explicitly. Follow the
[updated reading guide](../docs/BOUNDED_MOIST_READING_GUIDE.md#inside-the-centered-moist-base)
from tendency through the private adapter, mixture energy gradients, matched
momentum assembly and total-energy diagnostics. Function boundaries specify
units and staggering; familiar mathematical symbols remain defined locally.

The private State.mtheta_i buffer still aliases MoistState.entropy_content.
Inherited theta accessors mean specific entropy only on this adapter; it must
not escape to dry thermodynamic diagnostics or I/O. No tensor copies/detaches,
state redesign, new helper layer or cache were introduced. Arithmetic, evaluation
order, defaults, gradient connections and fixtures are unchanged. The bounded
wrapper's species amount ledger, release_as_heat=True and strictly positive
vapor requirement remain intact; no new floor or verification campaign is added.

The guide records local and hosted validation separately. Next: document the dry
RHS call order and wider State/Field ownership. Any adapter redesign or reuse of
intermediates needs a separate numerical/gradient review. CPU float64 checks do
not qualify GPU, long-run or full backward behavior.

Earlier handoffs below are historical snapshots.

---

# Historical handoff — bounded moist readability

Read [the bounded-step guide](../docs/BOUNDED_MOIST_READING_GUIDE.md) for the
execution order from MoistAtmosphere.step through SSPRK3, Euler transport,
Gibbs traces, species ledger limiting and heat allocation. Source comments now
state intermediate shapes, units, staggering and conservation roles; descriptive
locals distinguish Gibbs correction, limiter correction and RK stage states.

This is comments/docstrings/local renaming only. No operator, expression,
operation order, default, state convention, fixture or exact/portable policy
changed. Euler water still comes directly from the exact species amount ledger.
MoistAtmosphere retains release_as_heat=True and strictly positive input vapor;
no state floor is added. Existing transfer lower bounds remain unchanged.

The guide records validation and the boundary for any later structural work.
No scientific verification campaign, GPU/long-run/full-backward qualification,
new abstraction layer or caching/reorganization is included. Next readability
work remains the dry RHS call order and State/Field ownership guide; any
structural simplification needs its own numerical/gradient review.

Earlier handoffs below are historical snapshots.

---

# Historical handoff — atmospheric package scope

Development remains on GitHub. This scope-reduction PR removes ocean, land, ice,
surface-process, coupling, coupled graph orchestration and ML-specific code from
the distributed package. See [scope/migration/results](../docs/SCOPE_REDUCTION.md)
and [dependency trace](../docs/SCOPE_DEPENDENCIES.json). Removed code remains in
Git history; there is no second legacy package.

Retained: spherical geometry/mesh generation, dry/moist dycores, explicit and
existing experimental implicit integrators, conservation/differentiable
diagnostics, atmospheric initialization and I/O. Shared State/Field/configuration,
model/process support, ETOPO terrain ingestion and IMEX mesh hierarchy remain
because retained paths use them. The obsolete surface dependency extra is gone.

Numerical expressions/defaults, fixtures and integrators are unchanged. The
bounded amount ledger, release_as_heat=True MoistAtmosphere configuration and
strictly positive vapor requirement remain; no floor is added. Portable is the
required installed-wheel gate; exact is separate and retains failure status.
CPU float64 results do not qualify GPU, long runs or full backward rollouts.

Next: explain the dry RHS method index/call order, document State/Field ownership,
and annotate the bounded Euler/Gibbs/heat ledger sequence. Keep those focused
readability changes separate from kernel changes or scientific verification.
Earlier handoffs below are historical snapshots.

---

# Historical handoff — GitHub development and CI

Development is now on https://github.com/kjhall01/vfs-a. See
[CONTRIBUTING.md](../CONTRIBUTING.md) for the small test extra, local setup,
installed-wheel checks and focused PR preparation. The new GitHub Actions
workflow targets Ubuntu CPU/Python 3.12/PyTorch 2.15.0+cpu and runs the suite,
both baseline tools and examples/moist_atmosphere.py outside the checkout.
Portable mode is required in the full pytest suite and both tools. Exact mode
remains the default locally and runs separately in CI with failures reported
explicitly as informational outcomes. The public Linux CPU wheel was successfully downloaded.

See [CI setup results](../docs/CI_SETUP_RESULTS.md) for the initial local checks.
GitHub commit 911aada subsequently had one passing and one failing run with
identical recorded versions/source trees. The
[CI investigation](../docs/CI_911AADA_INVESTIGATION.md) includes all 335 tensor
differences from four Linux CPUs and macOS, controlled dispatch experiments,
and the reviewed quantity-specific portable tolerances. The
[portable implementation](../docs/PORTABLE_REGRESSION.md) now uses an exhaustive
path manifest, separate species scales and independent physical/discrete/ledger
checks. See [validation results](../docs/PORTABLE_REGRESSION_RESULTS.md) for
local and hosted outcomes separately. Exact comparison expressions remain
unchanged. Original CPU models were not logged.
The separate audit/ci-911aada branch collects diagnostic evidence only.
No numerical operators, defaults, state conventions or integrators changed.
MoistAtmosphere retains release_as_heat=True and its bounded species amount
ledger. Vapor remains strictly positive with no floor; exact-zero-water dry
equivalence is not established. GPU, long-run and full backward behavior remain
untested. Package publication and license selection still require direction.

Earlier sections below are historical snapshots.

---

# Historical handoff — extraction pass 4

Read docs/PASS4_RESULTS.md and docs/PHYSICAL_FIELDS_API.md first.
Earlier sections below are history.

Added MoistAtmosphere (composition, no new state type) and a physical-field
initialization/diagnostic/step workflow. Geometry and pressure ownership,
units, staggering, broadcasting and tensor boundaries are explicit.
Numerical kernels are unchanged. Run examples/moist_atmosphere.py.

Important finding: the inherited moist adapter rejects zero vapor. The facade
now requires positive vapor up front, with no floor. Zero condensates work.
This is NOT a demonstrated exact-zero-water reduction to the dry core.

Next: move this snapshot to GitHub and iterate on API/docs there. Before any
public distribution, select a license and review legacy package metadata.
Xarray initialization/regridding and a friendly dry facade remain later work.
Keep the separate scientific verification campaign and kernel changes explicit.

---

# Current handoff — extraction pass 3

Read [pass-3 results](../docs/PASS3_RESULTS.md), then [README](../README.md).
Earlier sections below are historical snapshots, not current next-step instructions.

Removed the six dry mixins. DryHydrostaticDynamics directly inherits nn.Module;
99 ordinary equation functions are explicitly bound in its class body.
Shared dry/conservative/moist numerical expressions and defaults are unchanged.
335 fixture tensors match exactly; 66 tests pass, including small dry/moist IMEX
checks. These checks do not establish production implicit performance or stability.

Next: define the small public model/state boundary and recognizable-variable
tensor initialization, preserving the current kernel and bounded amount ledger.
Then add explicit xarray adapters, including independent surface pressure and
topography DataArrays. Do not silently regrid or detach tensors. Legacy optional
modules and Field/state/configuration infrastructure still ship.
Checkpoint 54, pass 1, and pass 2 remain unchanged.

---

# Current handoff — extraction pass 2

Read [pass-2 results](../docs/PASS2_RESULTS.md), then [README](../README.md).
Pass 1 history follows below. Original checkpoint 54 and pass 1 are unchanged.

Current: default atmospheric imports reduced from 63 to 29 modules; optional
named exports resolve lazily; wildcard exports intentionally narrowed; learned
PGF imports only on selection. BoundedGibbs is now one explicit class, retaining
all update expressions. 142 tensors match exactly; 33 focused tests pass.

Do not describe this as a completed package downsizing: optional code still
ships and six dry mixins/state configuration remain. Next dedicated pass should
extract those dependencies with focused fixtures before public initialization
API work. No numerical defaults or implicit algorithms changed.

---

# Current handoff — extraction pass 1

Read [results](../docs/PASS1_RESULTS.md), then [README](../README.md).

Implemented: bounded moist extraction into four package modules; preserved
existing package numerical files byte-for-byte except adding an explicit export
in atmosphere/__init__.py. A single package tree is installed; no research tree
is shipped or imported. The old broad package contents remain for later cleanup.

Public entry: `from vfs.atmosphere import BoundedGibbs`; instantiate with
`MoistConservativeDynamics()` and `release_as_heat=True` for the campaign baseline.
Use its own `step(state, dt)`. Generic explicit integration of its dt-aware RHS
is not a substitute for the cancellation-safe species Euler update.

Next pass: reduce inherited/root import scope and simplify the dry/kernel
structure incrementally. Preserve old baseline fixtures and add coverage when
changing another path. The friendly MoistAtmosphere/physical-field constructor,
xarray/DataArray adapters (including pressure/terrain), and regridding remain
planned work. TrajectoryWriter/averaged output is deferred. Existing implicit
methods remain experimental and unchanged. User will set up GitHub after a few
passes; no GitHub operation or public release occurred here.

User priorities: teachable, hackable, inspectable, object-oriented, research QOL;
geometry/meshes, dry and moist atmosphere, explicit/implicit methods, tensor
conservation diagnostics and explicit I/O. No column-physics integration now.

---

# Historical handoff — structural ownership stack, unmerged

---

# Review follow-up: selected-density output

Use Ocean.to_latlon(state, remapper, fields="all") for model output. It supplies
the selected dynamics density, while legacy state-only output explicitly labels
its linear-EOS convention. See verification/ocean/OUTPUT_METADATA.md. #23 also
receives the Celsius label correction independently. #25 proposes integration
of the structural stack into main. Numerical kernels and fixtures are unchanged;
Gibbs reference policy and nn.Module migration remain separate tasks.

# Published ocean drafts

[Reference extraction #23](https://github.com/kjhall01/vfs-a/pull/23) targets
`structure/io-ownership`; [energy candidate #24](https://github.com/kjhall01/vfs-a/pull/24)
targets the extraction branch. Both remain drafts and unmerged. At publication,
#20–#22 were marked merged, but main contained only the first ownership stage;
coordinate completion of that stack before retargeting #23. No other agent's
branch or shared runtime was modified. See the [publication and exact tree
provenance](../verification/ocean/PR_DRAFTS.md). This status supersedes the older
structural-stack status in the handoff snapshots below.

# Current ocean handoff — explicit constant-density numerical candidate

The dependent `ocean/constant-density-energy` branch adds an ocean-owned H,
analytic derivatives, paired Bernoulli/continuity and metric-skew rotation.
Read the [derivation, usage and measured limitations](../verification/ocean/CONSTANT_DENSITY.md).
The archived reference remains the default and its 1,416-array comparison is
unchanged. Temperature/salinity are passive in the new candidate; no active
stratification or remapping closure is claimed.

Final installed-wheel CPU float64: 575 passed, one CUDA skip. Maximum measured
normalized semidiscrete H rate is 9.2721e-17; wave slopes 1.9434/1.8986;
SSPRK3 temporal orders 2.9942–3.0002. Shared and atmospheric runtime is unchanged.
Do not merge this numerical change with the extraction or promote its default
without reviewing the distinct evidence. Full structural integration into main
remained pending at publication.

---

# Current ocean handoff — extracted reference, dependent on structural stack

The ocean branch restores the archived layered solver on PR #22's pinned head,
without changes to shared runtime or atmospheric equations. Read the
[ocean boundary and coordination record](../verification/ocean/README.md) and
[results](../verification/ocean/RESULTS.md). New ordinary imports are
`from vfs.ocean import Ocean, OceanState, OceanColumn, OceanDomain`.

All 1,416 donor capture arrays match exactly. Installed-wheel portable suite:
566 passed, one CUDA skip. Atmospheric 298-tensor/solver and 74-output captures
are exact; existing fixtures/tolerances remain unchanged. This is extraction,
not Hamiltonian closure. Numerical corrections belong to a separate dependent
change. Leave the structural stack and ocean changes unmerged for review.
Atmospheric ownership and #18/#19 baseline policy below remain in force.

---

# Current handoff — structural ownership stack, unmerged

Atmospheric campaigns are paused. Structural baseline is merged main
`3f806a947e2ff8a5947953137a96af02861d083f`; #18/#19 remain separate and unmerged.
PR #20 owns dry state/model and pressure column in atmosphere. Dependent #21
separates atmospheric ARK4 systems from shared RK/GMRES. The final dependent
slice separates initialization/output interpretation from shared remapping/I/O.
Read [package map and migration notes](../docs/PACKAGE_OWNERSHIP.md) and
[validation](../docs/STRUCTURAL_RESULTS.md).

Final local wheel: 559 passes, one CUDA skip; portable fixtures and six examples
pass. 298 dynamics tensors and all solver records, plus 74 output/initialization
tensors, match the unchanged baseline exactly. The source audit preserves 457
relocated executable definitions. Historical moist/dry exact fixture failures
remain separately reported. #20/#21 hosted CI passed; final-slice status is
reported in its PR. No new GPU, IMEX-backward, rollout or scientific claims.

Ocean archive was inventoried but no ocean physics/state restored. Only its
existing output adapter is separated. Shared implementation modules have no
component state imports. Old imports are thin compatibility surfaces; new code
uses owner paths. Gibbs means, bounded ledgers, fixtures, tolerances and supported
ARK4 settings are unchanged. Follow the explicit #19 rebase notes in the package
map; scientific source guards require reviewed structural mapping, not bypasses.
Leave the entire structural stack unmerged for review.

---

# Historical handoff — approved SSPRK3 extraction (#16)

PRs #13 and #14 are merged. Numerical baseline remains
`8f5edc749bdd6fe3e0c54b74122d5ec8ab2a8648`. The sole runtime change is the
approved stage-sequence extraction at
`ae132773e621671f70bfa6a698eebb1a82cffa94` in `bounded_moist.py`.
Read [extraction evidence](../verification/SSPRK3_EXTRACTION_RESULTS.md).
The atmospheric wrapper still validates and returns the same state and ledgers.
The manifest verifier accepts only the original blob or this exact approved
blob, rejecting all other runtime modifications. Keep #16 unmerged for review.

Next: dependent C5 prescribed horizontal transport harness using actual timed
production Euler maps, not copied RK formulas or invented candidate fluxes.
Replace prescribed wind at all RHS times and final output; evolve carrier,
entropy and species. Record discrete divergence and reference quadrature error.
Keep terrain-rest construction queued afterward. No coupled energy, GPU,
IMEX backward or long-rollout qualification follows from this work.

---

# Historical handoff — verification increments 1a and 1b

Baseline remains `8f5edc749bdd6fe3e0c54b74122d5ec8ab2a8648` (merged PR #12).
PR #13 is increment 1a: geometry/provenance and the full C1–C12 tracker.
Its updated head e657729 passed both required hosted runs and remains unmerged
for review. No numerical package source, fixtures or tolerances changed.

Increment 1b is developed separately, dependent on #13. Read the
[tracker](../verification/README.md), [1b methods](../verification/INCREMENT_1B.md)
and [1b results](../verification/INCREMENT_1B_RESULTS.md).
It adds scalar-energy AD/analytic/FD sweeps (C2), component work matrices including
fixed-lid reservoir and bounded heat (C3), and observation of the three actual
production Euler stages with independent incidence/inventory audits (C4).
The shared manifest approach archives drivers, geometry, prognostic inputs,
directions and actual stage diagnostics. No RK formulas are duplicated.

Small 16/3 and 32/4 cell/layer CPU float64 cases run first. Local installed-wheel
suite: 548 passed, one CUDA skip. Broad campaign qualification remains pending.
No IMEX backward, rollout or GPU support is inferred from these diagnostics.

Next queued work is prescribed horizontal/vertical/combined transport (C5), then
physically consistent terrain-rest construction (C6). Do not treat the current
nonuniform-terrain diagnostic states as balanced rest. C10 integrated budgets,
C11 Held–Suarez statistics and C12 repeat/restart equivalence remain explicitly
pending. Numerical defects require separate reproductions/proposed fixes;
keep the runtime frozen, and do not silently expand benchmark physics.

---

# Previous handoff — implementation freeze for verification

Final bounded cleanup follows merged PRs #9–#11. Read the concise
[README](../README.md), [cleanup results](../docs/FINAL_CLEANUP_RESULTS.md), and
[verification handoff](../docs/VERIFICATION_HANDOFF.md). Conda packaging is deferred.
Recommend freezing the implementation after review, not another stylistic refactor.

IMEX has only the analytic ARK4 operator: obsolete operator/compile fields are
removed, default configs work, and public steppers preserve their effective
solver settings. Bounded moist heat release is intrinsic; release_as_heat is
removed from constructors, with its inactive branches deleted. Tensor-only
numerical paths no longer use v(x); standalone Field boundaries remain intact.
The pinned Held–Suarez archive comparison is now a committed developer tool.
No equations, stage formulas, species ledgers, boundary accounting or fixtures
were changed. Class-instance ownership and gradient connections remain.

Installed-wheel local CPU float64: 536 passed, 1 CUDA skip; portable tools pass
235 retained tensors. Existing 298 pre/post captures and full solver records,
15 additional default-step/bounded-gradient tensors, and 132 Held–Suarez archive
comparisons are exact. All explicit/ARK4/forcing example commands run; the moist
ARK4 example uses smooth positive composition, not the bounded sharp-cloud case.
Frozen exact/hosted outcomes are reported separately in results and the PR.

The next phase needs reproducible benchmark drivers, references and convergence
metrics. JW initialization and HS forcing exist; topographic rest requires a
consistent pressure setup, standalone dry tracer transport is absent, and a
hydrostatic mountain-wave case needs specification/initialization and attention
to the fixed lid and absent absorbing/open boundaries. No new benchmark physics
was added. IMEX backward, long-rollout/GPU and general limiter-switch derivatives
remain unqualified. Report missing capability work separately from verification.

---

# Historical handoff — readable retained atmospheric paths

The three dependent readability PRs start from merged PR #8: #9 removes obsolete
public paths; #10 consolidates retained equations and ownership; the final slice
reconciles current guidance. Read [current paths and timestep traces](../docs/CURRENT_PATHS.md),
[state/model examples](../docs/STATE_OWNERSHIP.md), and
[changes and evidence](../docs/READABILITY_RESULTS.md). Earlier reports are indexed
under [history](../docs/HISTORY.md), not current API instructions.

DryAtmosphere owns conservative dynamics with DrySSPRK3 or DryIMEX instances.
Moist default is bounded SSPRK3 with heat; centered ARK4 is an explicit choice
without species bounds. Required centered/donor/limiter ingredients and wave,
solver, preconditioner and transfer infrastructure remain. External dry method
binding/recipes are gone. ScalarTransportState names shared entropy/theta contents
without dry thermodynamic disguise, conversion or hidden state ownership.

Local installed wheel: 519 passed, 1 CUDA skip; both portable tools (235 retained
quantities) and examples pass. All 298 pre/post tensors and complete ARK4 solver
diagnostics exactly equal merged PR #8. Fixture files and retained tolerances
are unchanged; 100 removed canonical-core paths are explicitly retired. Frozen
exact mode fails separately on this macOS CPU. GitHub outcomes are recorded in
the results and PR descriptions, not inferred from local checks. No IMEX backward,
full-rollout or accelerator qualification follows from this refactor.

Held–Suarez thermal relaxation and Rayleigh drag remain as a standalone
[source](../docs/HELD_SUAREZ.md), with a runnable forced-step example and separate
thermal/drag budget contributions. Explicitly sum it with conservative dynamics
at each SSPRK3 stage; model(state, dt) alone remains unforced. No registry,
process framework, legacy dycore or forced IMEX support is restored. Local updated
wheel: 527 passed, 1 skip; both portable tools and all three examples pass.
Original forcing method ASTs and 132 tensor comparisons are exact, including
forced stages, energy and representative gradients. Hosted results are in PRs.

Next specific readability work, if requested: inspect the remaining dry State
uncached diagnostic/I/O conveniences and clarify their model/external boundaries;
review long analytic pressure-derivative blocks against their adjoint expressions.
Do not combine that work with numerical changes, performance optimization or a
scientific verification campaign. Development remains on GitHub.

---

# Historical handoff — scientific readability, supported-path scope slice

Start from merged PR #8 (849ccb8). Read [the pre-edit map](../docs/SIMPLIFICATION_MAP.md)
and [current paths](../docs/CURRENT_PATHS.md). First branch simplify/supported-paths
removes pressure-prototype solvers, ARK2/3 selectors and CenteredSSPRK3 model
selection; shared ARK4 machinery moves to dry_ark.py/tableau.py without changes
to the retained formulas. Bounded explicit remains default, release_as_heat=True;
centered ARK4 is explicit opt-in and has no bounded species guarantee.

Capture tools/capture_readability.py records retained outputs/stages/ledgers and
gradients outside fixtures. Same-environment pre/post: 298 tensors and complete
solver diagnostics exactly equal. Local installed wheel: 601 passed, 1 CUDA skip;
335 portable fixture tensors and both examples pass. IMEX backward is untested.

Next dependent implementation work: simplify dry equation ownership and remove
superseded dry recipes after extracting required helpers; replace entropy in
mtheta_i with a named shared scalar-transport input. Preserve the baseline capture
and constants/arithmetic/gradients. Final PR reconciles current and historical
guidance. No numerical or performance campaign.

---

# Historical handoff — tensor-only State ownership

PR #7 is merged. The focused branch `cleanup/state-tensor-ownership` makes dry
State/PrognosticFields expose plain tensors, matching the existing MoistState
boundary. Compatible Field inputs unwrap by identity; standalone Field remains
for placement-aware mesh/regridding. Dry IMEX accesses were adjusted mechanically.
No operators, arithmetic order, fixtures, tolerances, bounded ledger, moist
steppers or private entropy-adapter method bodies were changed.

Read [ownership rules, dry/moist examples and validation](../docs/STATE_OWNERSHIP.md).
Models own geometry (including column topography), dynamics and stepping setup;
states borrow geometry and share prognostic tensors. Dry model binding now rejects
unrelated geometry. Explicit state_to_model preserves gradients; mismatched
stepping dtype/device and implicit tracer casts are rejected. Derived dry fields
are available through model.physical_fields(state), with legacy State diagnostic
methods retained as uncached compatibility helpers. Xarray stays external.

Local installed wheel after PR review: 603 passed, 1 CUDA skip; both portable tools and examples
pass. All 335 capture tensors plus 47 additional forward/gradient tensors are
exactly equal pre/post on the same CPU environment. Frozen-fixture exact mode
still fails separately on this macOS host. No new accelerator/full-rollout claim.
GitHub check status is recorded separately in the PR. Development remains on GitHub.

PR #8 review follow-up fixes coarse Schur tracer restriction to use axis -3 for
[..., cell, full, tracer]. Three regression cases exercise actual transfers
with zero, one and two batch axes and check exact weighted values/shape without
input mutation. This covers coarse construction, not a complete batched solver.
Retained consumers were audited; other Field metadata accesses serve explicit
Field operations or schema metadata, not state tensors. Operators are unchanged.

Remaining legacy boundaries: private entropy in mtheta_i, dry State convenience
methods/attrs/restart shell, and the older dry recipe configuration. Keep future
cleanup of those interfaces separate from numerical changes and verification.

---

# Historical handoff — bounded tensor tolerance and one-step gradients

PR #6 was merged after confirming both required CPU checks at its final head.
The separate branch `fix/bounded-tensor-tolerance`,
[PR #7](https://github.com/kjhall01/vfs-a/pull/7), changes only bounded_transfer's
flux-sum validation to the equivalent tensor-valued inequality, preserving the
128*eps scale, finite-error rejection, operators, defaults and species ledger.
There is no detach, disabled-autograd workaround or limiter redesign.

Read [the fixed gradient failure, measurements and remaining limits](../docs/BOUNDED_GRADIENT_LIMITATION.md).
Backward now completes through one bounded SSPRK3 step for wind, ps, entropy
and water. Smooth CPU float64 directional checks use three finite-difference
sizes with inactive limiter margins. A sharp-cloud case also agrees along the
tested support-preserving directions with stable active masks and subcycle counts.
A controlled switch has different left/right derivatives: autograd follows the
selected branch, not a globally smooth limiter. The donor-count scalar-conversion
warning remains. No further backward exception appeared in these probes.

Installed-wheel results and any hosted CI evidence are recorded in the linked
document, separately from frozen-fixture exact failures. Same-environment
pre/post forward captures are exact; fixtures and portable tolerances are unchanged.
No full-rollout, arbitrary-switch, higher-derivative, IMEX-backward or accelerator
backward qualification is claimed. Positive vapor remains required; no floor,
new physics, integration scheme or scientific verification campaign was added.

Next work must distinguish fixed-branch derivatives from switch behavior; do not
turn this narrow fix into a limiter redesign or broad backward-support claim.
Development remains on GitHub.

---

# Historical handoff — moist module ownership and explicit steppers

PR #5 is merged. The ownership branch is `api/moist-module-ownership`, published as
[PR #6](https://github.com/kjhall01/vfs-a/pull/6).
Read the [module API](../docs/MOIST_MODULE_API.md) and
[validation results](../docs/MOIST_MODULE_RESULTS.md).
MoistAtmosphere registers mesh, column and dynamics once; dynamics owns kernel.
BoundedGibbs and the explicit stepper instances are plain non-owning collaborators.
Components cannot be replaced/deleted; borrowed references are checked before
advancement. IMEX binds its solver once and retains per-step wave construction.

Default bounded SSPRK3 still delegates to the exact existing Euler amount ledger
with release_as_heat=True. CenteredSSPRK3 and CenteredIMEX (existing ARK2/3/4
objects) are explicit opt-ins. There is no bounded IMEX option, generic RHS
substitution or duplicated RK formula. Centered IMEX rejects inadmissible stages;
it does not provide bounded species transport. Positive vapor remains required,
with no new floor. Private entropy adaptation and dry APIs remain unchanged.

Move the module before initialization. state_to_model explicitly converts only
prognostic tensors on identical shared geometry, retaining gradients. state_dict
is not a simulation restart: geometry layout and numerical/stepper configuration
must be reconstructed separately. See the API for supported ownership operations.

The [pre-existing gradient limitation](../docs/BOUNDED_GRADIENT_LIMITATION.md)
blocks gradient-enabled bounded timesteps even though diagnostics and conversion
retain gradients. Its allclose assertion remains unchanged; any fix must be a
separate narrow change. Local CPU float64 forward regression, short diagnostic
and centered one-step gradient probes, and one MPS float32 smoke are distinct
results, not full-rollout/accelerator numerical qualification. CUDA is unavailable.

Next: review this ownership PR and, separately, address the allclose scalar
validation failure without changing tolerance semantics or hiding gradients.
No new physics, integration scheme or scientific verification campaign belongs
in this change. Development remains on GitHub.

---

# Historical handoff — centered moist readability

`moist_conservative.py` now expands packed statements, uses consistent formatting
and names energy/transport intermediates explicitly. Follow the
[updated reading guide](../docs/BOUNDED_MOIST_READING_GUIDE.md#inside-the-centered-moist-base)
from tendency through the private adapter, mixture energy gradients, matched
momentum assembly and total-energy diagnostics. Function boundaries specify
units and staggering; familiar mathematical symbols remain defined locally.

The private State.mtheta_i buffer still aliases MoistState.entropy_content.
Inherited theta accessors mean specific entropy only on this adapter; it must
not escape to dry thermodynamic diagnostics or I/O. No tensor copies/detaches,
state redesign, new helper layer or cache were introduced. Arithmetic, evaluation
order, defaults, gradient connections and fixtures are unchanged. The bounded
wrapper's species amount ledger, release_as_heat=True and strictly positive
vapor requirement remain intact; no new floor or verification campaign is added.

The guide records local and hosted validation separately. Next: document the dry
RHS call order and wider State/Field ownership. Any adapter redesign or reuse of
intermediates needs a separate numerical/gradient review. CPU float64 checks do
not qualify GPU, long-run or full backward behavior.

Earlier handoffs below are historical snapshots.

---

# Historical handoff — bounded moist readability

Read [the bounded-step guide](../docs/BOUNDED_MOIST_READING_GUIDE.md) for the
execution order from MoistAtmosphere.step through SSPRK3, Euler transport,
Gibbs traces, species ledger limiting and heat allocation. Source comments now
state intermediate shapes, units, staggering and conservation roles; descriptive
locals distinguish Gibbs correction, limiter correction and RK stage states.

This is comments/docstrings/local renaming only. No operator, expression,
operation order, default, state convention, fixture or exact/portable policy
changed. Euler water still comes directly from the exact species amount ledger.
MoistAtmosphere retains release_as_heat=True and strictly positive input vapor;
no state floor is added. Existing transfer lower bounds remain unchanged.

The guide records validation and the boundary for any later structural work.
No scientific verification campaign, GPU/long-run/full-backward qualification,
new abstraction layer or caching/reorganization is included. Next readability
work remains the dry RHS call order and State/Field ownership guide; any
structural simplification needs its own numerical/gradient review.

Earlier handoffs below are historical snapshots.

---

# Historical handoff — atmospheric package scope

Development remains on GitHub. This scope-reduction PR removes ocean, land, ice,
surface-process, coupling, coupled graph orchestration and ML-specific code from
the distributed package. See [scope/migration/results](../docs/SCOPE_REDUCTION.md)
and [dependency trace](../docs/SCOPE_DEPENDENCIES.json). Removed code remains in
Git history; there is no second legacy package.

Retained: spherical geometry/mesh generation, dry/moist dycores, explicit and
existing experimental implicit integrators, conservation/differentiable
diagnostics, atmospheric initialization and I/O. Shared State/Field/configuration,
model/process support, ETOPO terrain ingestion and IMEX mesh hierarchy remain
because retained paths use them. The obsolete surface dependency extra is gone.

Numerical expressions/defaults, fixtures and integrators are unchanged. The
bounded amount ledger, release_as_heat=True MoistAtmosphere configuration and
strictly positive vapor requirement remain; no floor is added. Portable is the
required installed-wheel gate; exact is separate and retains failure status.
CPU float64 results do not qualify GPU, long runs or full backward rollouts.

Next: explain the dry RHS method index/call order, document State/Field ownership,
and annotate the bounded Euler/Gibbs/heat ledger sequence. Keep those focused
readability changes separate from kernel changes or scientific verification.
Earlier handoffs below are historical snapshots.

---

# Historical handoff — GitHub development and CI

Development is now on https://github.com/kjhall01/vfs-a. See
[CONTRIBUTING.md](../CONTRIBUTING.md) for the small test extra, local setup,
installed-wheel checks and focused PR preparation. The new GitHub Actions
workflow targets Ubuntu CPU/Python 3.12/PyTorch 2.15.0+cpu and runs the suite,
both baseline tools and examples/moist_atmosphere.py outside the checkout.
Portable mode is required in the full pytest suite and both tools. Exact mode
remains the default locally and runs separately in CI with failures reported
explicitly as informational outcomes. The public Linux CPU wheel was successfully downloaded.

See [CI setup results](../docs/CI_SETUP_RESULTS.md) for the initial local checks.
GitHub commit 911aada subsequently had one passing and one failing run with
identical recorded versions/source trees. The
[CI investigation](../docs/CI_911AADA_INVESTIGATION.md) includes all 335 tensor
differences from four Linux CPUs and macOS, controlled dispatch experiments,
and the reviewed quantity-specific portable tolerances. The
[portable implementation](../docs/PORTABLE_REGRESSION.md) now uses an exhaustive
path manifest, separate species scales and independent physical/discrete/ledger
checks. See [validation results](../docs/PORTABLE_REGRESSION_RESULTS.md) for
local and hosted outcomes separately. Exact comparison expressions remain
unchanged. Original CPU models were not logged.
The separate audit/ci-911aada branch collects diagnostic evidence only.
No numerical operators, defaults, state conventions or integrators changed.
MoistAtmosphere retains release_as_heat=True and its bounded species amount
ledger. Vapor remains strictly positive with no floor; exact-zero-water dry
equivalence is not established. GPU, long-run and full backward behavior remain
untested. Package publication and license selection still require direction.

Earlier sections below are historical snapshots.

---

# Historical handoff — extraction pass 4

Read docs/PASS4_RESULTS.md and docs/PHYSICAL_FIELDS_API.md first.
Earlier sections below are history.

Added MoistAtmosphere (composition, no new state type) and a physical-field
initialization/diagnostic/step workflow. Geometry and pressure ownership,
units, staggering, broadcasting and tensor boundaries are explicit.
Numerical kernels are unchanged. Run examples/moist_atmosphere.py.

Important finding: the inherited moist adapter rejects zero vapor. The facade
now requires positive vapor up front, with no floor. Zero condensates work.
This is NOT a demonstrated exact-zero-water reduction to the dry core.

Next: move this snapshot to GitHub and iterate on API/docs there. Before any
public distribution, select a license and review legacy package metadata.
Xarray initialization/regridding and a friendly dry facade remain later work.
Keep the separate scientific verification campaign and kernel changes explicit.

---

# Current handoff — extraction pass 3

Read [pass-3 results](../docs/PASS3_RESULTS.md), then [README](../README.md).
Earlier sections below are historical snapshots, not current next-step instructions.

Removed the six dry mixins. DryHydrostaticDynamics directly inherits nn.Module;
99 ordinary equation functions are explicitly bound in its class body.
Shared dry/conservative/moist numerical expressions and defaults are unchanged.
335 fixture tensors match exactly; 66 tests pass, including small dry/moist IMEX
checks. These checks do not establish production implicit performance or stability.

Next: define the small public model/state boundary and recognizable-variable
tensor initialization, preserving the current kernel and bounded amount ledger.
Then add explicit xarray adapters, including independent surface pressure and
topography DataArrays. Do not silently regrid or detach tensors. Legacy optional
modules and Field/state/configuration infrastructure still ship.
Checkpoint 54, pass 1, and pass 2 remain unchanged.

---

# Current handoff — extraction pass 2

Read [pass-2 results](../docs/PASS2_RESULTS.md), then [README](../README.md).
Pass 1 history follows below. Original checkpoint 54 and pass 1 are unchanged.

Current: default atmospheric imports reduced from 63 to 29 modules; optional
named exports resolve lazily; wildcard exports intentionally narrowed; learned
PGF imports only on selection. BoundedGibbs is now one explicit class, retaining
all update expressions. 142 tensors match exactly; 33 focused tests pass.

Do not describe this as a completed package downsizing: optional code still
ships and six dry mixins/state configuration remain. Next dedicated pass should
extract those dependencies with focused fixtures before public initialization
API work. No numerical defaults or implicit algorithms changed.

---

# Current handoff — extraction pass 1

Read [results](../docs/PASS1_RESULTS.md), then [README](../README.md).

Implemented: bounded moist extraction into four package modules; preserved
existing package numerical files byte-for-byte except adding an explicit export
in atmosphere/__init__.py. A single package tree is installed; no research tree
is shipped or imported. The old broad package contents remain for later cleanup.

Public entry: `from vfs.atmosphere import BoundedGibbs`; instantiate with
`MoistConservativeDynamics()` and `release_as_heat=True` for the campaign baseline.
Use its own `step(state, dt)`. Generic explicit integration of its dt-aware RHS
is not a substitute for the cancellation-safe species Euler update.

Next pass: reduce inherited/root import scope and simplify the dry/kernel
structure incrementally. Preserve old baseline fixtures and add coverage when
changing another path. The friendly MoistAtmosphere/physical-field constructor,
xarray/DataArray adapters (including pressure/terrain), and regridding remain
planned work. TrajectoryWriter/averaged output is deferred. Existing implicit
methods remain experimental and unchanged. User will set up GitHub after a few
passes; no GitHub operation or public release occurred here.

User priorities: teachable, hackable, inspectable, object-oriented, research QOL;
geometry/meshes, dry and moist atmosphere, explicit/implicit methods, tensor
conservation diagnostics and explicit I/O. No column-physics integration now.

## Optional equiangular real-data validation

`validation/equiangular_wb2/run.py` reads explicitly selected local or WB2 fields.
It checks regional budgets and ordering invariance, compares against independent
spherical finite differences and WB2 formula replay, and reports coarse-scale
sensitivity. Cloud and plotting dependencies remain outside the package. Offline
tests use synthetic data; hosted CI copies the validation code but downloads no
ERA5 data. See `validation/equiangular_wb2/README.md` for reference conventions.

The optional [polar and energy/tracer mapping audit](../validation/polar_energy/README.md) distinguishes analytic point/area references, ERA5 pole-input sensitivity, and
nonconservative interpolation defects from nonlinear energy reconstruction.
Full active thermodynamic mappings remain unqualified.

## Optional ocean TKE

[TKEOcean](../docs/OCEAN_TKE.md) composes the existing stratified ocean with
a prescribed-length vertical closure and an explicit h*k state. Native shear
loss, column buoyancy work and dissipative heat have separate energy ledgers.
Original dynamics/defaults/fixtures remain unchanged. The column buoyancy
allocation, timestep rejection, first-order splitting and absence of boundary
forcing are explicit limits; see [qualification](../verification/ocean/TKE.md).

## Local ocean buoyancy work

The TKE scalar exchange now uses adjacent-layer pair solves with a per-layer
energy ledger. Each interface charges only adjacent TKE reservoirs; geometric
half-layer weights replace the column-wide allocation. The interface energy
transport is reported separately from mixing work. Original #51 evidence is
preserved; see [local qualification](../verification/ocean/LOCAL_TKE_BUOYANCY.md).

## Ocean boundary stress

`OceanBoundaryStress` adds explicit edge-normal wind stress and optional flat-bed
quadratic drag to `TKEOcean`. Wind work is external; all native drag KE loss goes
to bottom-layer TKE before mixing/dissipation. No surface TKE flux or sloping-bed
stress is implemented. See [API](../docs/OCEAN_BOUNDARY_STRESS.md) and
[qualification](../verification/ocean/BOUNDARY_STRESS.md) for scope and evidence.

## Bottom drag over varying depth

Horizontal bottom stress now accepts stationary varying bathymetry, retaining
native work/TKE allocation and wet-cell column/domain depth consistency checks.
There is no slope-normal traction or slope-area correction. Smooth along/across
slope refinement and a varying-depth wind/TKE example are documented in
[bathymetric drag qualification](../verification/ocean/BATHYMETRIC_DRAG.md).

## Prescribed ocean radiation

`OceanSurfaceHeating` accepts net shortwave and signed non-solar surface heat,
using current layer thicknesses for two-band absorption. Bottom transmission is
explicitly exported or deposited in the lowest water layer. Signed thermal
inversion shares the existing JMD95/caloric machinery; legacy TKE heating is
exactly preserved in pinned comparisons. Available standalone or in `TKEOcean`
before vertical mixing. See [guide](../docs/OCEAN_RADIATION.md) and
[qualification](../verification/ocean/RADIATION.md). Atmospheric flux calculation,
freshwater exchange and separate surface TKE input remain absent.

## Prescribed freshwater and surface heat exchange

`OceanSurfaceExchange` applies tensor-only precipitation/evaporation,
sensible/latent heat and explicit water-carried energy/momentum inputs.
Top-layer thickness changes; salt/nonvolatile passive contents stay fixed.
The top thermal solve closes actual column Hamiltonian increments. The TKE
wrapper retains extensive TKE through this operation. No atmospheric bulk law
or automatic water enthalpy conversion is supplied. See
[guide](../docs/OCEAN_SURFACE_EXCHANGE.md) and
[qualification](../verification/ocean/SURFACE_EXCHANGE.md).

## JMD95 conservative-path work research

`validation/ocean_column/path_work.py` integrates analytic thermodynamic
conjugates along conservative h0/SP exchanges. It preserves the midpoint energy
flux/local allocation and all parent coupled-solver guards. Eight one-hour
JMD95 controls complete, while the matched accelerated finite-work case rejects
at 40 minutes. The cautious finite-work endpoint agrees closely. TKE retains
substantial timestep sensitivity. See [evidence](../verification/ocean/PATH_WORK.md).
This is research-only; supported runtime defaults and tolerances are unchanged.
The requested 48-hour run rejects after 6 hours: local budget residual 5.25097
(limit 1) despite converged iterates. Do not integrate as a qualified long-run
closure. Installed-wheel suite: 1017 passed, one CUDA skip; portable fixtures pass.

## Rejected-step local-budget diagnostic

The six-hour rejection is still converging and passes at iteration 92 with
unchanged gates. A tiny negative direct candidate at 34.375 m invalidates the
whole direct solve, while the positive iterate's largest residual is at 15.625 m.
Crucially, some accepted replays close the frozen ledger but fail a fresh
end-TKE coefficient/work residual by thousands of tolerance units. This is
nonlinear consistency, not demonstrated loss of total H. Do not fix with clipping
or simply increase the default cap. Next require refreshed residual acceptance
and improve the constrained solve. See [diagnostic](../verification/ocean/LAYER_BUDGET.md).
Research-only observer/probes; installed suite 1020 passed, one CUDA skip;
final focused checks 10 passed. No supported runtime changes.

## Refreshed-budget research solve

`ConsistentPathClosure` recomputes complete momentum/scalar/TKE physics from a
candidate end TKE before acceptance, and commits that refreshed state and heat.
Budget-normalized Anderson acceleration is optional; positivity and full-H/entropy
guards are unchanged. The pinned rejected input passes with an independently
verified fresh residual. All ten one-hour controls pass; TKE timestep sensitivity
remains about 29% for dt300 versus dt75. Fixed-input CPU cost is about 1.89 times
legacy, so no general speed claim is made. See [evidence](../verification/ocean/REFRESHED_SOLVE.md).
Supported runtime and legacy research defaults are unchanged. Installed-wheel
suite: 1023 passed, one CUDA skip; portable fixtures pass.
The dt300/16-layer wind case completes 12 hours with final energy residual
1.60e-11 J/kg, using 7637 iterations / 8381 full trials. Cost spikes during weak-
TKE transitions; further solver efficiency and longer/temporal qualification
remain necessary. Do not treat this as supported-runtime integration.

## Semi-implicit mixing candidate

`LaggedClosure` / `SubcycledLaggedClosure` use a bounded positive coefficient
predictor, one native momentum solve, shared scalar tridiagonal factors, and an
ordered TKE-transport / actual-buoyancy-work / dissipation split. Funding retries
reduce scalar conductances; all energy/entropy/positivity guards remain. No
supported runtime or defaults changed. See [qualification](../verification/ocean/SEMIIMPLICIT_MIXING.md).
The dt300/four-substep case completes twelve hours without column-wide deferrals:
1727 trials versus 8381 coupled, energy residual -1.20e-10 J/kg. On a 162-cell
weak-turbulence mesh, eight semi-implicit substeps are closer in velocity/TKE/T
to the fine reference than two coupled substeps and use 36% less measured CPU.
Coarse-step errors, limiter sensitivity and larger/global/GPU scaling remain
open. Retain rejected funding controls and coupled reference; do not automatically
merge experimental alternatives. Installed suite: 1030 passed, one CUDA skip;
portable fixtures and seven focused tests pass.

## Higher-resolution mixing campaign

The [32–64-layer and larger-mesh campaign](../verification/ocean/RESOLUTION_CAMPAIGN.md)
qualifies the research semi-implicit candidate with longer forcing, fixed
physical initial profiles and native spherical batches. Conservation, numerical
reference errors, limiter activity and cost are reported separately. Supported
runtime and defaults remain unchanged. Installed-wheel regression: 1,031 passed,
one CUDA skip; portable Gibbs and dry comparisons passed.

## Mixing profile and cost budget

The [mixing profile](../verification/ocean/MIXING_PROFILE.md) attributes 96.9%
of instrumented 1,024-by-64 mixing time to thermodynamic kernels. Unprofiled
mixing costs 123.63 CPU s versus 22.25 s for one dynamics step or 109.64 s for
five dt60 steps. A proposed 20% two-block budget allows 27.41 s for mixing at
the latter cadence; that combined schedule remains unqualified. The report
proposes cached thermodynamic work, residual-controlled warm starts and
derivative-only heating before frozen-conjugate trial approximations. No
physical formulation, supported runtime, defaults or tolerances are changed.

## Optimized mixing thermodynamics

The opt-in research `fast_thermodynamics=True` path retains JMD95, the same
Hamiltonian work and guards, and reduces the 1,024-by-64 four-substep mixing
median from 106.15 to 29.94 CPU s (3.55×). Long 64-layer forced columns agree
with the original to about 4.1e-13 TKE relative L2 or better. Public defaults
remain unchanged; an internal validation hook reuses residual-checked physical
fields. Installed suite: 1,052 passed, one CUDA skip, plus a separately passing
composed-step regression; both portable fixture checks pass. See
[implementation and evidence](../verification/ocean/FAST_THERMODYNAMICS.md).

## CPU performance campaign

`validation/performance/run.py` provides isolated-process CPU/float64 timings for
dry/moist dynamics, active ocean dynamics with horizontal TKE transport, vertical
mixing, and forced full-ocean compositions with/without explicit post-physics ALE.
See `validation/performance/README.md` for Mac thread sweeps, installed-wheel
execution, actual timestep/SYPD accounting and the scope of research closures.
This adds no runtime physics or new timestep qualification.

## Ocean stage work reuse

The [stage reuse pass](../verification/ocean/STAGE_REUSE.md) shares physical
reconstruction, Gibbs faces, JMD95 gradients and donor transport only within one
unchanged RHS input. No persistent cache, formula, tolerance or guard changes.
Interleaved CPU dynamics timings improve about 1.9× at 128×16 and 1024×64;
full forced/ALE cases improve about 1.1–1.23× with bitwise state/report agreement.
Recent ocean merges did not modify atmospheric or shared-geometry sources.
Independent endpoint validation and expensive inversions still dominate much of
the remaining dynamics cost. No Mac/GPU/global-rollout qualification is claimed.
Validation: installed-wheel portable suite 1061 passed / one CUDA skip, including
frozen sharp-front/coastal equality and five stage-reuse/gradient/rejection tests;
corrected-Gibbs and dry portable fixtures pass. Timing variation is retained in
the report rather than interpreted as atmospheric speed changes.

## Validated ocean field reuse

The [field reuse pass](../verification/ocean/FIELD_REUSE.md) carries validated
physical reconstructions through dynamics stages and standard boundary operators,
prepares immutable layer connectivity, and shares repeated local gathers. The
default keeps the established inversion; optional `warm_start=True` uses a
residual-checked previous temperature with fallback. Warm starts retain the EOS
and tolerance but can change roundoff and roundoff-sensitive limiter diagnostics.
No cross-call thermodynamic cache is retained. Custom ocean/composition subclasses
keep their public stepping path. Rebuild after geometry/device/layer changes.
1024×64 dynamics exploratory medians: 14.65 → 9.56 s/step, or 6.42 s with warm
starts, relative to the stage-reuse parent. This is CPU/float64 evidence, not a
Mac, GPU, long-run or full-model backward qualification.
Final installed-wheel portable suite: 1074 passed, one CUDA skip, one existing
warning; both portable fixture checks pass. Default state/report captures agree
bitwise in four comparisons. Thirteen new residual/derivative/geometry/protocol
checks pass; inference geometry without mutation counters falls back to ordinary
indexing. Warm inversion remains opt-in, with short-run roundoff differences
reported explicitly. Oversized tensor captures are omitted.

## Ocean energy quadrature and kernel fusion

`StratifiedOcean(..., quadrature_order=2|3)` exposes a cheaper discrete energy:
four or nine quadrature locations per layer, versus the unchanged default 16.
All derivatives and diabatic energy operations retain the selected rule. The
[quadrature campaign](../verification/ocean/ENERGY_QUADRATURE.md) compares fixed
physical states through 6000 m against orders 8/12 and independently checks
energy gradients/work. Deep order-2 pressure differences reach 6.58e-6 relative
L2; the error does not vanish by increasing layer count alone. Surface Gibbs
arithmetic is separated into a pure kernel with public domain guards unchanged.
An opt-in `compile_thermodynamics()` method owns compiled kernels per model;
individual-kernel attribution remains in the research harness. No Mac speedup,
long-run stability, full-model backward or wave-growth qualification is claimed.

Final per-model compiled full-step samples (1024×64, dt60, four mixing substeps,
one CPU thread) improve eager q4 61.25 s to 18.70 s with q4 or 14.83 s with q2.
These are short samples beyond #72, not Mac or long-run qualification. Final
installed-wheel suite: 1084 passed, one CUDA skip; both portable fixtures and
three compiled CLI smoke cases pass. Defaults remain eager q4. Compact evidence
and source/wheel hashes are retained; oversized tensor captures are omitted.

## Temperature-coordinate first pass

Research-only `validation/temperature_coordinate/TemperatureOcean` (class in
model.py) evolves h*T with the same full Hamiltonian and a chain-rule transform
of the current entropy RHS. No inverse-temperature calls in dynamics. Four new
checks plus ten quadrature checks pass; compiled 128×16 dynamics short samples
improve 0.1177 -> 0.0803 s. See validation/temperature_coordinate/README.md for
energy derivatives, sharp-front dt refinement and limits. No TKE, heating,
forcing or ALE conversion yet; no defaults changed. Previous TKE packing probe
files remain separate, uncommitted work and are not part of this candidate.

## Temperature-native heating and vertical TKE mixing

`validation/temperature_coordinate/physics.py` adds prescribed layer-energy
heating/cooling and a temperature-storage subclass of the existing research
lagged closure. Shared numerical kernels and acceptance budgets are retained;
only storage/reconstruction hooks differ. All entropy inversions and the
enthalpy roundtrip baseline are removed from this path. Enthalpy inversions for
mixing candidates and energy-path work remain. No production default changes,
surface boundary adapter, ALE conversion or full-ocean qualification.

The 1024×64 compiled heating+mixing sample is effectively unchanged in speed
(10.074 -> 10.034 s). Inverse counts drop from 15 entropy + 36 enthalpy to zero
entropy + 32 enthalpy. Endpoint temperatures agree to 4.59e-15°C RMS; energy
minus supplied heat is -5.93e-12 J/kg in both. See the temperature-mixing campaign
for raw timings, limits and validation. Separate uncommitted packing probe files
remain untouched.
Final outside-checkout portable regression: 1102 passed, one CUDA skip, one
existing warning. Production package remains the installed unchanged wheel;
candidate research helpers and tests were copied into the check workspace.

Energy-evaluation optimization candidates are tracked in
[ENERGY_EVALUATION_BACKLOG.md](../verification/ocean/ENERGY_EVALUATION_BACKLOG.md):
T/S-path work without intermediate inversions, surface thermal-solver integration,
required-output kernels, endpoint reuse, invariant geometry/reference hoisting,
and explicitly tested heat-source composition. These are a backlog, not completed
optimizations or promised speedups.

The optional [temperature-native complete composition](../validation/temperature_coordinate/COMPOSITION.md)
now includes prescribed surface forcing, stress, TKE mixing and adaptive ALE.
Three-point T/S work avoids intermediate enthalpy inversions. Supported defaults
remain unchanged. Small complete-step timing improves 2.55×, but the noisy
1024×64 sample improves only 1.09×; neither is a global throughput guarantee.
See [evidence and limits](../verification/ocean/throughput-composition/README.md).

Installed-wheel, outside-checkout portable regression: **1115 passed, one CUDA
skip**, one existing warning. Thirteen new composition checks pass.

An alternating 1024×64 follow-up (three samples each, same compiled kernels)
measures 21.728 → 9.709 s including ALE, **2.24×**. The earlier noisy
single-sample comparison remains recorded; no Mac/global extrapolation.

## Separate linear-density ocean configuration

`validation/temperature_coordinate/linear.py` supplies the opt-in `LinearOcean`
research composition: affine density, constant-cp calorics, matching Hamiltonian
forces, exact fixed-geometry scalar-mixing work, algebraic heating, prescribed
surface fluxes and adaptive ALE. JMD95 defaults are unchanged. Read
[configuration and equations](../validation/temperature_coordinate/LINEAR.md)
and [qualification](../verification/ocean/linear-configuration/README.md).
The inherited local TKE funding retries and acceptance constraints remain.
No claim of realistic seawater thermodynamics, globally admissible large steps,
GPU qualification or climate accuracy follows from this configuration.

The [matched-buoyancy EOS campaign](../verification/ocean/matched-eos/README.md)
compares the linear candidate with JMD95 using identical initial h/u/S and
matched midpoint density anomalies. It includes full internal-wave periods,
rotating-flow mesh refinement, and forced-column vertical refinement. It is a
model comparison, not climate validation; fixed-alpha cold/warm response errors
and unresolved mixed-layer resolution sensitivity are explicitly documented.

The separate [Roquet freezing configuration](../validation/temperature_coordinate/ROQUET.md)
uses published polynomial density coefficients and explicit CT/SA initialization.
Its layer Hamiltonian, finite mixing work and heating root are analytic. Caloric
entropy remains an explicitly idealized model coordinate, not full TEOS entropy.
See [qualification](../verification/ocean/roquet/README.md), including cold/contrast
runs, matched waves/columns, source conventions and unresolved limitations.

## Roquet timestep campaign

`validation/timestep/run.py` sweeps macro-dt with independent workers, preserved
failure/progress records and optional saved mesh generators. The default target
is 16384 cells, 40 stretched layers and 4000 m depth. Refined reference agreement,
endpoint field errors and cumulative budgets are required before a tested dt is
qualified; screen completion alone never qualifies it. Mixing substeps have an
explicit maximum physical duration. See `validation/timestep/README.md` and
`verification/ocean/timestep/README.md`. No model defaults or guards change.

The timestep runner now accepts `--compile` for selected Roquet tensor kernels
and `--verbose` for live per-step timing/ETA/budget output, also retained in logs.
Domain checks remain eager; compiler errors never silently fall back. The
coordinator tees worker output while preserving timeout enforcement. Compilation
startup is included in setup/run timings, so initial ETA is not warmed throughput.

The donor-reference optimization measured 18.433 → 17.233 s per step
(6.5% less time) and 2.654 → 2.600 GB peak RSS (2.0% less) at 16384×40,
one-thread eager CPU float64. See the [measurement report](../verification/ocean/donor-work/README.md).

The [transport reuse pass](../verification/ocean/transport-reuse/README.md)
skips overwritten target amounts/fluxes in the energy-constrained path and
reuses correction products and local antidiffusive sign splits. Public target
ledgers remain complete. All 486 comparison tensors, including backward
sensitivities, match `214da28` bitwise. Installed-wheel suite: 1203 passed,
2 skipped; both frozen-fixture comparisons pass.

Median step time falls **17.359 → 15.063 s (13.2%)**. Peak process RSS falls **2.658 → 2.574 GB (3.2%, 85 MB)**.
Measured at 16384×40, one-thread eager CPU float64, three timed steps.

## Historical finite-step backscatter prototype (superseded)

The opt-in [backscatter prototype](../validation/temperature_coordinate/BACKSCATTER.md)
uses rotational negative viscosity, the existing adjoint curl pair and the full
Roquet Hamiltonian's mechanical metric. Exact finite kinetic work debits the
mesoscale reservoir, with an explicit fraction/exponential-timescale allowance.
The conservative funding limiter uses one amplitude per layer; a depleted cell
can restrict remote cells in that layer. This is not yet a calibrated local,
resolution-aware closure and no new grid-scale dissipative operator is supplied.

Four 20-step channel cases, including coupled dynamics and strong funding caps,
retain local backscatter residuals below 7.11e-18 J/kg. All 486 default-path
comparison tensors remain bitwise identical. See the [verification report](../verification/ocean/backscatter/README.md)
for tests, measurements, usage and scientific limitations.

Backscatter installed-wheel regression: 1218 passed, 2 skipped; both frozen
comparisons pass. Unchanged defaults are bitwise verified including gradients.

## Instantaneous local backscatter

The [current formulation](../validation/temperature_coordinate/BACKSCATTER.md)
replaces the split kick with dt-independent Hamiltonian-paired momentum and
reservoir tendencies. A local vertex power limiter replaces the layer minimum.
`RoquetOcean(..., backscatter=...)` evaluates both sources within every SSPRK3
stage; source/transport positivity failures reject rather than clip. No finite
quadratic correction or hidden thermal repair remains. Existing defaults are
unchanged. The old `apply` API is removed; use `tendency` or model integration.

Independent full-H gradient contractions and a distant-forcing locality test
pass. Channel power residuals stay below 3.933e-23 W/kg; finite-step energy
errors are reported separately and approach third-order convergence in the
smooth isolated test. See [current evidence](../verification/ocean/backscatter/instantaneous/README.md).

Current installed-wheel regression: 1217 passed, 2 skipped; both frozen
comparisons and all 486 default-path bitwise comparisons pass.

## Integrated ocean evaluation (2026-11-14)

Seventeen low-resolution integrations completed (50,400 steps; 58 aggregate
model days), plus two expected rejection checks. Energy and inventories remain
well controlled, but backscatter strongly concentrates KE on short mesh edges;
physical spatial quality is not qualified. Stratified bathymetric rest has small
spurious currents that decrease with vertical refinement. No model methods were
changed. See [evaluation evidence](../verification/ocean/integrated/README.md)
and `validation/ocean_evaluation/README.md` for the reusable local runner.

## Budgeted biharmonic sink (2026-11-14)

`EddyBackscatter(..., biharmonic_viscosity=nu4)` adds opt-in rotational
biharmonic damping with nonnegative dissipation deposited into the mesoscale
reservoir. The full Hamiltonian supplies the metric. Local viscous energy
redistribution is explicit in the report; global pairing closes to roundoff.
No finite-step repair, floor, or altered default is introduced.

Installed-wheel CPU float64 suite: 1227 passed, 2 skipped; both frozen
comparisons pass. Six two-day coupled comparisons complete. At 128 cells the
peak-speed spike falls from 1.86 to .216 m/s and single-edge KE concentration
from 22.1% to 5.24%; at 256 cells the concentration falls from 38.3% to 7.58%.
This is a short-run improvement, not mesoscale calibration or climate skill.
See [implementation/evidence](../verification/ocean/backscatter/biharmonic/README.md).

## Global wave/trade-wind evaluation (2026-11-14)

Seven global CPU float64 integrations completed (11,520 steps, 23 model days):
a two-day rotating surface bump and five-day prescribed trade-wind aquaplanet,
with closure ablations and a finer-step wave control. The paired closure changes
wave elevation by ~0.025% relative to the finer-step baseline. Trade winds yield
~7.4 cm/s mean westward tropical surface flow; full-H-minus-wind-work residual is
~5.5e-9 J/kg. No model numerical methods changed. A new RMS broadcasting error
was corrected in analysis from snapshots; raw records and the identical-endpoint
repeat are retained. See [report](../verification/ocean/waves-and-trades/README.md)
for limits, figures and local higher-resolution commands.

## Stationary sea-ice foundation (2026-11-14)

[Ice columns](../validation/sea_ice/README.md) add fresh zero-layer phase change
and a conductive prescribed-air boundary against one combined ocean/ice
Hamiltonian. Latent and ice gravitational energy, liquid mass and salt retention
are explicit. Fifteen focused checks and two seasonal column integrations
qualify CPU float64 thermodynamics; [evidence](../verification/ocean/sea-ice/README.md).
No production defaults change. Nonzero ocean velocity is rejected: ice loading,
phase momentum exchange, transport and stress-work coupling are not implemented.
The archive's EVP must not be enabled without those derivations. This is a
research column component, not an ERA5-ready global sea-ice model.

## Compression/ridging mechanics (2026-11-14)

[Two-category ridging](../validation/sea_ice/RIDGING.md) adds an isolated ice
mechanics stage with ice KE and hydrostatic category-variance PE in the common
Hamiltonian. Compression-driven thin-to-thick volume transfer is paired with
its resisting stress; friction heats the ocean through the full-H thermal
conjugate. No finite-step energy repair or clipping occurs. Thirteen new tests
include independent full-H derivatives, coastal work, category birth, material
budgets, smooth-branch backward sensitivity and RK refinement. All 28 ice tests
pass. [Evidence](../verification/ocean/sea-ice/ridging/README.md).
This is not a coupled moving-ice model: transport/loading/drag/phase momentum
remain absent, the existing column phase API is unchanged, and only the thin
category can be redistributed. Full shear/VP/EVP and calibration remain open.
Installed-wheel portable suite: 1255 passed, 2 skipped; both frozen comparisons
pass. CPU float64 only; no GPU or long coupled ocean–ice validation.

## Ocean vertical mixing

[Paired fresh and day-21 replays](../docs/PASS4_RESULTS.md#roquet-vertical-mixing-from-interface-fluxes)
show 1.31–1.37× faster Roquet mixing on four CPU threads. The flux-based
funding check returns identical accepted states and budgets in these cases.

The [395-day Earth shelf instructions](../workflows/coupled/EARTH_SHELF.md#continue-the-30-day-earth-pilot-through-day-395) cover the 600 s atmospheric SSPRK(4,3) preset and the audited switch from the completed SSPRK3 pilot.
