# VFS documentation

## Using the models

| Topic | Guide |
| --- | --- |
| Installation and examples | [Repository README](../README.md) |
| Coupled Earth with partial ocean columns | [Earth pilot and NetCDF output](../workflows/coupled/EARTH_SHELF.md) |
| Coupled aquaplanet | [Campaign and restarts](../workflows/coupled/CAMPAIGN.md) |
| Plot fields on the native mesh | [Robinson maps and globes](NATIVE_MESH_PLOTTING.md) |
| Coupled performance | [Profiler guide](../tools/PROFILE_COUPLED.md) |
| Tensor shapes, units and geometry | [State ownership](STATE_OWNERSHIP.md) |
| Atmospheric initialization and output | [Physical fields](PHYSICAL_FIELDS_API.md) |
| Moist model and steppers | [Moist API](MOIST_MODULE_API.md) |
| Optional external AM2 column physics | [PyAM21 workflow and energy-audit scope](../workflows/pyam21/README.md) |
| Stratified ocean and vertical remapping | [Ocean API](OCEAN_INTEGRATION.md) |
| Prescribed ocean freshwater and heat exchange | [Surface exchange](OCEAN_SURFACE_EXCHANGE.md) |
| Coupled ocean–ice–snow freshwater and runoff | [Research freshwater boundary](../validation/sea_ice/FRESHWATER.md) |
| Ocean radiation and prescribed heating | [Surface heating](OCEAN_RADIATION.md) |
| Ocean wind stress and bottom drag | [Boundary stress](OCEAN_BOUNDARY_STRESS.md) |
| Optional prognostic ocean turbulence | [TKE closure](OCEAN_TKE.md) |
| Time integration in the standalone cores | [Timestep paths](CURRENT_PATHS.md) |
| Atmospheric thermal relaxation and drag | [Held–Suarez forcing](HELD_SUAREZ.md) |
| Horizontal rotation | [Compatible rotation](COMPATIBLE_ROTATION.md) |
| Latitude–longitude diagnostics | [Equiangular grid](EQUIANGULAR_GRID.md) |
| Modules and dependencies | [Package structure](PACKAGE_OWNERSHIP.md) |
| Bounded moist numerical operations | [Step reading guide](BOUNDED_MOIST_READING_GUIDE.md) |

## Checking results

[Verification](../verification/README.md) distinguishes regression checks from
physical accuracy measurements. [Ocean verification](https://github.com/kjhall01/vfs-a/blob/2fec020844bea9a2177d8ed18aaee3a43c8919bc/verification/ocean/README.md)
covers transport, balance, waves and remapping. The [portable regression policy](PORTABLE_REGRESSION.md)
defines the fixture comparison budgets. [Contributing](../CONTRIBUTING.md) gives
installed-wheel test commands.

Dated results, proposals and source provenance are indexed in [historical records](HISTORY.md).
They describe particular configurations; the guides above describe the package API.

The [equiangular dataset qualification](EQUIANGULAR_VALIDATION.md) covers
cell-centered and pole-sampled coordinates, vector diagnostics and polar errors.
