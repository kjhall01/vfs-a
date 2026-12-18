# Evaluate a coupled campaign

From a checkout in the campaign environment, point the evaluator at the finished run directory.

```bash
RUN=runs/earth-campaign
python -m vfs_plotting.evaluate "$RUN"
open "$RUN/evaluation/index.html"    # macOS
```

The HTML report, figures, CSVs and NetCDF files are written to `RUN/evaluation/`. The report runs offline and opens directly in a browser. Inputs are read one file at a time. No integration, PyAM2.1 source tree, radiation tables, Dask cluster, external geography, or observational downloads are required. The `vfs-joint` environment includes the dependencies. For a separate plotting environment install the checkout with `python -m pip install '.[diagnostics]'`.

To compare the same season after a year of spin-up, make two reports.

```bash
python -m vfs_plotting.evaluate "$RUN" --start-day 0 --end-day 30 --output "$RUN/eval-first-month"
python -m vfs_plotting.evaluate "$RUN" --start-day 365 --end-day 395 --output "$RUN/eval-second-january"
```

Days are measured from the campaign clock origin. For a 395-day integration, choose a single 365-day window for an annual mean. The default summarizes the whole available run. Reusing an output directory replaces the current report and its named products. Use separate destinations for comparisons.

## Inputs and coverage

| Archive | Use |
| --- | --- |
| `diagnostics.csv` or `diagnostics.nc` | Global inventories, component extrema, numerical and upstream residual rates, and event times. The CSV takes precedence. Repeated timestamps retain the last row. Rates use elapsed seconds, including off-cycle restart samples. |
| `snapshots/state_*.nc` | Instantaneous atmosphere, ocean, ice and land fields. Time and geography come from the files. Files from `history/` and restart directories are excluded. |
| `averages/surface_*.nc` | Duration-weighted precipitation, evaporation, P−E and SST. Optional eastward/northward surface velocities are retained when available. Works with older files that omit them. |
| `configuration.json`, `status.json`, `run.log` | Final configuration and status, plus logged resume days. Earlier segments can have different settings. |

Each archive also works on its own. Averages use their recorded bounds, clipped to the requested window, and are split proportionally at CF calendar month boundaries. Snapshot fields represent the time nearest each sample, capped at half the scheduled spacing in either direction (six-hourly through day 14, daily afterward). Large holes stay uncovered. Where snapshots reach just beyond a requested boundary their nearest-sample support may still contribute. Snapshot time series include only samples inside the window.

If the average stream is absent, the evaluator can use the last coupling interval saved in each snapshot for P and E. A daily snapshot with a 1,200-second flux contributes **1,200 seconds** of coverage. When an average stream exists it is authoritative, including its gaps. Both rate fields use mm/day and P−E is positive for net precipitation. Check the report's monthly coverage before interpreting sparse samples as seasonal means. A single instant has no duration for a time mean.

## Figures and underlying data

| Question | Products |
| --- | --- |
| Is the run conserving? | `budgets.png`, `diagnostics.csv` and the signed and absolute time-mean numerical residuals in the report. The upstream residual is shown separately. The cumulative radiation contribution, when present in the diagnostics, is part of upstream. |
| Are high winds coherent through depth? | `atmosphere.png` shows temperature and eastward wind at the strongest **saved snapshot**, its native signed peak-edge profile, adjacent-layer shear and alternating triples. `snapshot_metrics.csv` includes the edge, pressure, location and peak among neighboring edges at the same level. `sections.nc` retains every sampled section and peak profile. |
| Are gyres and shelf currents organizing? | `surface.png` maps the top-100-m vector mean, SST and wet-global-mean-removed SST. `ocean-hotspots.png` and `ocean_hotspots.csv` locate the fastest edge reported at each diagnostic time and its vertical level (zero is the surface). Counts are occurrences in the diagnostics, including off-cycle records. |
| Is the equatorial Pacific developing a warm pool and tilted thermocline? | `pacific.png`, `mean-sections.png`, and time-dependent 5°S–5°N temperature sections. The west and east time series use 140–170°E and 120–90°W. D20 is the first downward 20°C crossing, interpolated between wet layer midpoints before averaging. Missing crossings stay missing. |
| When does ice grow or disappear? | `polar-maps.png`, `polar-series.png`, hemispheric area/extent/volume, peak slip and adjacent ice concentration/thickness. Ocean SST, upper-50/200-m heat content and proximity to freezing use wet cells poleward of 60°. Lid temperature uses all cells poleward of 70°. |
| Where is the water going? | `water-cycle.png` maps P, E and P−E and their zonal means by month. `land.png` shows soil water, snow, skin temperature and cumulative runoff when available. Land state means use land area. The campaign's land-water and runoff ledgers use global area. |
| Which fields can I reuse in xarray? | `monthly.nc` contains native-cell surface fields, atmospheric and Pacific sections, and per-field valid days. `snapshot_metrics.csv` and `sections.nc` retain the instantaneous history. `events.csv` links extrema to the nearest available state and gives the signed time offset in hours. `coverage.json` records sources and counts. |

Energy offsets and biases should be interpreted in light of initialization, forcing, and changes recorded on restart. This suite evaluates internal budgets, spatial structure, and evolution. Comparing a simulated climate to climatological observations requires independent reference data.

## Definitions

- All spatial means use native cell areas. Eastward and northward winds use the existing VFS least-squares reconstruction. Pressure sections use log-pressure interpolation between native levels, with out-of-column targets masked.
- Native velocities are edge-normal components. Each ocean level is reconstructed with closed faces masked before weighting by the actual portion of the layer in the upper 100 m. Horizontal arrows are the mean of the vector components. Their color gives the speed of that mean. The map displays nearest native cells on a longitude/latitude grid.
- An ice cell contributes to extent when its total concentration across categories reaches 15%. Area integrates the concentration itself. Volume integrates category-summed ice volume per grid area. Adjacent thickness at the fastest ice edge is total adjacent volume per area divided by total adjacent concentration. Ice speed and slip remain native edge-normal components. The 20 m/s alternating-wind screen and 0.25°C near-freezing band describe frequencies, not pass/fail criteria.
- Polar heat content uses `1025 × 3990 × Σ(CT × wet thickness × area) / wet cap area` with a 0°C reference, in J/m². This temperature-based inventory supports upper-ocean change estimates. Attribution to surface heating, advection, entrainment or ice phase change requires their fluxes or an instrumented replay. SST above freezing uses the campaign liquidus `−0.054 × surface salinity` in °C.
- P/E snapshot bounds and campaign calendars are read in numeric model seconds. Open derived files using `xr.open_dataset(path, decode_times=False)` to work directly with model seconds and numeric coverage days.
