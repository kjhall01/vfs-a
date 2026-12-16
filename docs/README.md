# VFS documentation

## Using the models

| Topic | Guide |
| --- | --- |
| Installation and examples | [Repository README](../README.md) |
| Coupled Earth with partial ocean columns | [Earth pilot and NetCDF output](../workflows/coupled/EARTH_SHELF.md) |
| Coupled aquaplanet | [Campaign and restarts](../workflows/coupled/CAMPAIGN.md) |
| Independent atmosphere and ocean meshes | [Two-grid coasts, exchange budgets and restarts](../workflows/coupled/MULTIRESOLUTION.md) |
| Plot fields on the native mesh | [Robinson maps and globes](NATIVE_MESH_PLOTTING.md) |
| Coupled performance | [Profiler guide](../tools/PROFILE_COUPLED.md) |
| Tensor shapes, units and geometry | [State ownership](STATE_OWNERSHIP.md) |
| Atmospheric initialization and output | [Physical fields](PHYSICAL_FIELDS_API.md) |
| Moist model and steppers | [Moist API](MOIST_MODULE_API.md) |
| Optional external AM2 column physics | [PyAM21 workflow and energy-audit scope](../workflows/pyam21/README.md) |
| Stratified ocean and vertical remapping | [Ocean API](OCEAN_INTEGRATION.md) |
| Prescribed ocean freshwater and heat exchange | [Surface exchange](OCEAN_SURFACE_EXCHANGE.md) |
| Ocean radiation and prescribed heating | [Surface heating](OCEAN_RADIATION.md) |
| Ocean wind stress and bottom drag | [Boundary stress](OCEAN_BOUNDARY_STRESS.md) |
| Experimental atmospheric turbulence | [Native TKE closure](ATMOSPHERE_TKE.md) |
| Optional prognostic ocean turbulence | [TKE closure](OCEAN_TKE.md) |
| Time integration in the standalone cores | [Timestep paths](CURRENT_PATHS.md) |
| Atmospheric thermal relaxation and drag | [Held–Suarez forcing](HELD_SUAREZ.md) |
| Horizontal rotation | [Compatible rotation](COMPATIBLE_ROTATION.md) |
| Latitude–longitude diagnostics | [Equiangular grid](EQUIANGULAR_GRID.md) |
| Modules and dependencies | [Package structure](PACKAGE_OWNERSHIP.md) |
| Bounded moist numerical operations | [Step reading guide](BOUNDED_MOIST_READING_GUIDE.md) |

## Development

Run the installed-wheel tests as described in [Contributing](../CONTRIBUTING.md).
The [regression policy](PORTABLE_REGRESSION.md) describes the numerical comparisons.
For coupled parallel runs, see [CPU workers and halos](RESIDENT_COUPLED.md).
