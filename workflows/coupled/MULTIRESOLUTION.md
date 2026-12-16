# Two-grid aquaplanet

The atmosphere and PyAM21 step on one spherical Voronoi mesh. The ocean,
moving two-category ice and snow share a second mesh. The meshes can be
unaligned. Both cover the entire sphere and use the same radius. This pilot
starts from analytic aquaplanet conditions over a flat, 5 km deep ocean.
It runs in one CPU process with float64 and configurable PyTorch threads.
Land, bathymetry, checkpoint continuation, compilation, CUDA and distributed
workers remain outside this pilot. The [shared-grid campaign](CAMPAIGN.md)
retains its existing defaults and restart format.

## Run six hours

Run from the checkout with the [PyAM21 prerequisites](../pyam21/README.md)
and two paths to ordered, unit-sphere generators. Both mesh inputs supply
coordinates only. A NetCDF checkpoint used as a mesh source contributes no
state, time, land mask or bathymetry.

```bash
export PYTHONPATH="$PYAM21/src${PYTHONPATH:+:$PYTHONPATH}"
python -m workflows.coupled.multiresolution \
  --config workflows/coupled/aquaplanet_two_grid.yaml \
  --source "$PYAM21" --mesh "$MESH4096" --ocean-mesh "$MESH16384" \
  --output runs/two-grid-smoke --steps 9 --smoke-no-radiation
```

For a radiating run, use a fresh output directory and replace
`--smoke-no-radiation` with `--radiation-data "$SEA_ESF"`.
The radiation-off check is limited to one model day. For a generated pair,
omit `--mesh` and replace `--ocean-mesh "$MESH16384"` with
`--ocean-cells 16384`. Saved generators override the corresponding count
and skip further Lloyd iterations. Use the original mesh files for comparisons.

Each step is one full 2,400 s exchange interval in the
[preset](aquaplanet_two_grid.yaml). It uses 32 atmospheric levels at 600 s,
40 ocean layers at 1,200 s, split-explicit barotropic steps up to 150 s,
and radiation and ALE updates every 4,800 s. The preset enables upwind
atmospheric momentum, local upwind entropy, smooth column remapping,
atmospheric TKE, dynamic ocean convection, GM–Redi, bottom drag, penetrating
shortwave and eight ice stress substeps. A radiation-off run has no incoming
shortwave to distribute.

## What crosses the interface

1. [ExchangeGrid](../../vfs/geometry/exchange_grid.py) clips spherical
   polygons once, checks coverage against both native metrics, then scales
   each atmospheric row to its native area. A link with area $S$ between
   air cell $i$ and ocean cell $j$ contributes $S/A_i$ and $S/B_j$
   times the same amount per unit area to the two cells. The implementation
   stores only occupied pairs. Identically ordered, coincident generators
   use the shared receiver directly.
2. [PyAM surface physics](../pyam21/surface.py) evaluates bulk laws separately
   over exposed water and the two ice categories on each link. Only the
   bottom air variables are gathered. Area-weighted fluxes and derivatives
   feed one implicit solve per air column. Its common increments give the
   individual tile fluxes. Each link can spend its area share of frozen
   stock. If a limit binds, the humidity solve repeats with the capped flux.
3. One radiation column sees mean albedo and the emission-equivalent
   skin temperature $\langle T^4\rangle^{1/4}$. Tile absorption partitions the cached
   net shortwave. Emission differences redistribute longwave while preserving
   the cached column net. Open-water absorption then feeds ocean penetration.
   Rain drains into water. Snow follows the remaining ice cover and open water.
4. [The two native records](overlap.py) sum donor enthalpy, kinetic energy
   and momentum before reducing the mass fluxes. Opposing transfers can
   carry a net impulse even when their masses cancel. Tangent vectors use
   reciprocal parallel transport between cell centers. Native edge impulses
   use the transpose of each velocity reconstruction. Stress work on the
   air side uses the actual ocean and ice velocity midpoints from each
   substep, including ice edges that transferred their impulse to water.
   The surface keeps its native Hamiltonian edge-to-cell energy allocation.

## Read the results

- `configuration.json` records settings, mesh sizes, supplied generator
  hashes and intersection count. `status.json` records successful completion.
- `atmos/snapshots/` and `ocean/snapshots/` contain initial and final
  instantaneous NetCDF files on their native meshes. Final precipitation
  and evaporation describe the last exchange interval on the air mesh.
  These snapshots are for analysis only.
- `diagnostics.csv` starts at time zero. Its numerical energy residual is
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

Run `python -m pytest -q tests/test_exchange_grid.py tests/test_multiresolution.py`
with PyAM21 importable for geometry, virtual work, identical-mesh equivalence,
moving ice, water supply, energy and output checks. The radiation tests use
synthetic optics. Production SeaEsfRad tables are needed to check actual
radiative forcing.
