# Experimental atmospheric TKE

The coupled driver defaults to `atmosphere_turbulence: am2`. Use
`--atmosphere-turbulence tke` for the native one-equation experiment. It
requires float64. Both the atmosphere-only workers and the
[coupled CPU workers](RESIDENT_COUPLED.md) exchange the prognostic TKE
reservoir during advection. With atmosphere-only workers the parent still
runs the column closure.

## Restart experiment

The [day-847 campaign preset](../workflows/coupled/CAMPAIGN.md#fork-the-day-847-earth-run)
selects all four transport, remapping and turbulence options for a new run directory.

Fork a native NetCDF restart into a fresh directory. For a shelf campaign,
use the original configuration, PyAM21 checkout and radiation data.

```bash
python workflows/coupled/campaign.py \
  --source "$PYAM21" --config "$CONFIG" --radiation-data "$SEA_ESF" \
  --mesh "$RESTART" --geography "$RESTART" --resume "$RESTART" \
  --output "$NEW_RUN" --atmosphere-vertical-momentum upwind \
  --atmosphere-turbulence tke
```

Choose an end day beyond the checkpoint. For a controlled comparison
repeat with `am2`, keeping all other switches fixed. To evaluate the
combined treatment, add `--atmosphere-vertical-entropy local_upwind
--column-remap smooth` to **both** runs.

* A legacy NetCDF restart starts with zero atmospheric TKE, without any
  energy injection. Existing AM2 diffusivity memory decays on its normal
  timescale. The first intervals therefore retain some previous mixing.
  A checkpoint carrying TKE requires the TKE option on subsequent runs.
* For a fork using the checkpoint itself as the mesh, regenerated edge
  coordinates and cell areas use the same 2e-12 roundoff tolerance as
  component initial conditions. Cell ordering, connectivity, vertical
  coordinates and the clock still undergo their normal checks.
* Checkpoints and instantaneous snapshots carry `air_tke_energy` in J/m²
  on `(cell, air_interface)`. Divide by the CP control mass in kg/m² to
  recover specific TKE in J/kg. The global integral is included in
  campaign energy and reported separately as `atmosphere_tke_J_m2` after
  area normalization. The standalone moist-core energy excludes the
  extra workflow state.

## Energy exchanges

[AtmosphericTKE](../vfs/atmosphere/tke.py) uses pressure mass on the
Charney–Phillips (CP) levels. It sees native entropy and water before any
averaging to full levels. Each Runge–Kutta stage transports the extensive
energy with the CP carrier, donor values and the same convex combinations
as the atmosphere. The host retains the energy amount through the surface
mass update. Precipitation and evaporation carry zero subgrid TKE in this
first pass.

The AM2 driver retains Lock entrainment, convection, surface exchange,
implicit diffusion and the heating associated with those processes.
Its local Richardson-number mixing is disabled. After each physics
transfer the native scheme runs three substeps. A nonzero AM2 momentum
diffusivity suppresses the native column contribution to momentum
mixing there. A CP scalar pair is excluded if either bounding AM2 heat
flux interface has nonzero diffusivity. Edge stresses still combine the
contributions of both neighboring columns. No numerical upwind loss is
credited to TKE.

1. Compare two parcels at the same pressure, retaining their entropy
   and composition. This gives a frozen-composition stability estimate
   $N^2$. With height $z$ above the surface, the first-pass mixing
   length is $\ell=(1/(150\,\mathrm{m})+1/(0.4z))^{-1}$. The
   diffusivity in m²/s is
   $K=0.1\ell\sqrt{\bar e+\ell^2[0.2 S^2-N^2]_+}$.
   The shear and instability predictor allows growth from zero energy.
   It changes only the exchange rate.
2. Relax adjacent edge velocities with equal and opposite impulses.
   Allocate the finite kinetic energy loss to the two adjacent columns
   at the intervening CP node. Diffuse TKE conservatively between nodes.
3. Mix entropy, vapor, liquid, ice and cloud fraction by exchanging
   equal parcel masses. A pair affects up to three layers through the
   two-point Gauss reconstruction. Process every third pair together
   so the affected energy integrals do not overlap. Measure the actual
   hydrostatic enthalpy change, including the lid. Positive work can
   use only the two endpoint stores. Reduce and retry an unaffordable
   swap, then defer that pair if needed. Buoyant production is limited
   by both the energy released and the estimate
   $m_{swap}[-N^2]_+(\Delta z)^2$. Excess release becomes local heat.
4. Integrate $de/dt=-0.7e^{3/2}/\ell$ analytically and return the loss
   as heat. A finite secant temperature at the Gauss points converts
   the heat into entropy increments at the receiving CP nodes.

The energy identity for each CP store is
$\Delta E=P_{shear}+\mathrm{inflow}-W_{buoyancy}-D$.
`PhysicsReport.turbulence` carries the integrated terms, mixing heat,
limited-pair counts and residuals. The existing AM2 transfer report
continues to describe the upstream exchange before this separate substep.
The full campaign energy diagnostic includes both.

## Scope

This is a research closure. Its constants, equal scalar and momentum
diffusivity assumption, sequential exchange ordering and treatment of
cloudy stability need evaluation. It has no separate surface TKE source,
saturation adjustment during the pair swaps or wave parameterization.
The resolved surface stress remains in AM2. Stable layers can have
negligible turbulent exchange even with a large grid-scale temperature
jump. Diagnose alternating temperature errors independently of overall
vertical roughness.

The optional `local_upwind` entropy scheme uses a separate numerical
limiter. For a composition-corrected thermal entropy jump $d$, let
$G$ be the area-normalized Hamiltonian derivative with respect to CP
entropy content. Set $r=\mathrm{clip}(3\bar c_p\Delta G/(\bar G d),0,1)$
and scale the donor correction by $r^2(3-2r)$. The zero-jump correction
is zero. The factor three is a heuristic for the attenuated CP
alternating mode. Each accepted correction returns its energy release to
the same two levels. It adds no mechanical tendency and leaves the
bounded water ledger unchanged. This numerical dissipation is independent
of the turbulence switch. Finite Runge–Kutta error remains measurable.

Use `--energy-trace` to inspect the shear, buoyancy, dissipation, excess
mixing heat, limited-pair count and maximum local residuals recorded under
`details` at the atmosphere–surface exchange. A positive buoyancy work
entry means that the TKE reservoir supplied energy to the stratification.

## Verification

Run the targeted tests with the campaign dependencies installed.

```bash
python -m pytest -q tests/test_atmosphere_tke.py tests/test_coupled_tke.py
```

They cover a quiescent column, shear decay, moist overturn, a locally
energy-limited exchange, two explicit integrators, full-H accounting,
NetCDF restart replay, the initial zero-energy transition and the
independent entropy limiter.

A two-hour CPU float64 restart experiment used 4,096 cells, 32 atmospheric
layers, 40 ocean layers, SSPRK(4,3), 600 s atmospheric dynamics, 1,200 s
ocean dynamics and 2,400 s physics. Radiation was disabled, momentum
was upwind and both runs used the smooth remap and local entropy limiter.
Subtracting the initial numerical residual from the final one excludes
drift inherited from before the restart.

| Turbulence | RMS adjacent temperature jump (K) | Severe upper mode (% area) | Mean numerical residual (W/m²) |
| --- | ---: | ---: | ---: |
| AM2 | 16.61 | 9.95 | −0.000307 |
| Native TKE | 15.13 | 9.48 | −0.000302 |

RMS gives equal weight to each of the 32 differences and weights cells
by area. The severe flag requires four successive alternating jumps at
the lid, all exceeding 20 K in magnitude. Their initial coverage was
15.47%. This short cold start of the turbulence field leaves substantial
alternation. It does not establish radiative equilibrium, timestep
convergence, a calibrated boundary layer or accelerator performance.
