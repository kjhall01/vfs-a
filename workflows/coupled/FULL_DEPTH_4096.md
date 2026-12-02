# 4,096-cell full-depth coupled aquaplanet (experimental)

## Fresh 30-day run with two GM/Redi substeps

Run the following from the repository root in the coupled environment, with PyAM21 installed. The example uses the saved 4,096-cell mesh, the PyAM21 source checkout and the Sea ESF tables. Substitute your input paths below.

```sh
python -u -I workflows/coupled/campaign.py \
  --config workflows/coupled/aquaplanet_full_depth_4096_gm2.yaml \
  --mesh "input-data/mesh_4096_exact_3000.npy" \
  --source "../PyAM21" \
  --radiation-data "input-data/sea_esf" \
  --output "runs/vfs-4096-gm2-fresh" --verbose
```

The campaign initializes at day zero. The preset uses 32 atmospheric levels up to 1 hPa, 60 ocean layers to 5,000 m, seasonal Sea ESF radiation, and all ocean and ice processes. Atmosphere and ocean dynamics run every 600 s. The coupling and radiation period is 1,200 s. Within each ocean step, GM/Redi runs twice at 300 s and vertical mixing retains ten substeps. The preset selects the locally funded donor-parcel GM scheme, CPU float64, four threads and regional compilation. The `gm_limiting_passes` and `gm_limited_interfaces` diagnostic columns accumulate the number of retry passes and the number of interfaces limited in accepted updates. An interface limited on successive substeps counts once per substep.

## Original full-depth preset

The original `aquaplanet_full_depth_4096.yaml` preset changes the vertical geometry while retaining moist atmosphere and PyAM21 clouds/convection/radiation, prognostic ocean dynamics, TKE mixing, GM–Redi, eddy dissipation, funded backscatter and biharmonic sink, adaptive ALE, moving sea ice, snow and prognostic ice temperature.

| Item | Setting |
| --- | --- |
| Horizontal grid | 4,096 generated Voronoi cells (10 Lloyd iterations) |
| Atmosphere | 32 levels, lid at 100 Pa (1 hPa) |
| Ocean | 60 levels, 5,000 m constant depth, uppermost 10 m |
| Precision | CUDA float64 |
| Timesteps | 240 s atmosphere, 300 s ocean, 1,200 s coupling, 3,600 s radiation |
| Ocean closures | All existing switches enabled (see YAML) |
| Output | Six-hour snapshots through day 14, daily thereafter; six-hour diagnostics, **daily** restart |
| Calendar | January 1, 2001 to January 1, 2002; prescribed seasonal and diurnal insolation |

The ocean starts from an analytic temperature profile with a 250 m thermocline scale and uniform salinity of 34 g/kg. The atmosphere starts with a 205 K upper temperature and extends to 1 hPa. The ocean has a flat bottom and covers the entire sphere.

## CUDA preflight

From the repository root with the coupled environment active:

```bash
python -m pip install -e .
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -u -I workflows/coupled/campaign.py \
  --config workflows/coupled/aquaplanet_full_depth_4096.yaml \
  --source ../PyAM21 \
  --radiation-data input-data/sea_esf \
  --device cuda:0 --dtype float64 --threads 4 --no-compile \
  --output runs/vfs-4096-full-depth-preflight \
  --preflight --verbose
```

With the preset alone the campaign generates 4,096 cells. An explicit `--mesh` supplies the grid instead.

Check that `status.json` says `preflight_passed`. This proves one interval and bitwise restart replay only; it is not a long-run stability test.

For continuation and output scheduling, see the [campaign guide](CAMPAIGN.md#outputs-and-restarting).
