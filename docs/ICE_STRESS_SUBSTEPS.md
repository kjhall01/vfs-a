# Subcycled sea-ice stress and drag

Use `--ice-stress-substeps 16` or `ice_stress_substeps: 16` with `ice_ocean_drag: native_edge`. The count applies per atmospheric physics interval. Zero selects the original ocean-dynamics drag half steps and single surface impulse. The option can change on an ordinary in-place restart.

With a positive count, the campaign evaluates PyAM2.1 once, incorporates exchanged water and its momentum, then divides the open-water and ice wind impulses evenly among the requested substeps. At each substep it applies the two impulses, records their finite midpoint work, and applies one reciprocal native-edge drag update. The sum of drag intervals equals the physics interval. Dissipated kinetic energy enters surface-ocean TKE. The atmosphere receives the negative of the accumulated stress work. Ice geometry and atmospheric forcing are fixed during this surface-momentum solve. Transport, phase changes and ocean mixing still operate on their own schedules.

The regression tests exercise a thin ice cover under sustained wind, compare 4, 8 and 16 substeps with 128, check combined energy and edge momentum, and compare a two-ring resident campaign with serial across an ALE event. These checks cover CPU float64.

## Day-145 replay

The first 1,200 seconds from the 4,096-cell day-145 restart used 600-second ocean dynamics, upwind atmospheric momentum and radiation off. Speeds are absolute native edge-normal ice velocities in m/s at the end of the interval.

| Stress substeps | Previously fastest edge 11512 | Global maximum |
| ---: | ---: | ---: |
| 0 | 7.737 | 7.737 |
| 4 | 0.379 | 1.231 |
| 8 | 0.424 | 1.239 |
| 16 | 0.480 | 1.244 |
| 32 | 0.528 | 1.247 |

The maximum moves to edge 2733 in all four subcycled runs. The original edge remains sensitive to the momentum substep. This replay covers one interval.

Resident workers exchange the full drag state on the first and last substeps. During the interior substeps, a single packed halo exchange updates just the ice and surface-ocean edge velocities. Neighboring edge slip supplies the tangential speed in quadratic drag. Holding the halo velocities stale would change that force. TKE accumulates on owned cells and the final exchange refreshes it before the last drag deposit and surface energy solve.
