# Resident atmospheric dynamics on two CPU processes

Add `--resident-atmosphere --threads 8` to the normal coupled campaign to run
the atmospheric dynamics on two four-thread workers. The same settings are
available as `resident_atmosphere: true` and `threads: 8` in the configuration.
The flag defaults to false. The older `--continuity-halo` is a separate experiment.
The rest of the campaign uses the configured driver thread count.

Each worker owns half the cells by latitude and the horizontal edges whose
first endpoint it owns. It builds a local mesh in original global ID order.
Pressure, edge velocity, entropy, three water species and cloud advance through
the complete SSPRK3 or SSPRK43 timestep locally. Five overlapping rings allow
the native momentum, rotation, Gibbs flux and limiter kernels to evaluate their
composed stencil before a boundary exchange. Both ranks evaluate fluxes in the
overlap. Each cell and edge has one authoritative prognostic update. Workers
exchange those updates after each Euler map, including the extensive cloud
amount. Additional donor substeps exchange their mass ledgers. The limiter's
high-order acceptance decision, substep count and decision to correct traces
use both ranks' owned rows.

The driver stages global fields at the beginning and collects them at the end
of each atmospheric timestep. PyAM2.1 physics, ocean, ice, land and surface
exchange still use the driver's global mesh. The implementation uses Python
multiprocessing and PyTorch CPU tensors and supports forward simulation.

## Reproduce the comparison

Use a coastal checkpoint, its saved mesh, and the configuration that produced it.
This replay advances in memory with radiation and component overlap switched off.
The shipped profiler compares both serial thread counts with two worker processes,
rotates timing order, and excludes compilation warm-up, verification and file I/O
from each interval timer. Atmospheric timing includes validation and data transfers.

```sh
OMP_WAIT_POLICY=PASSIVE python -m tools.profile_resident_atmosphere \
  --config "$CONFIG" --mesh "$MESH" --restart "$CHECKPOINT" --source "$PYAM21" \
  --threads 8 --intervals 4
```

## Verification and throughput

A Linux AMD EPYC day-145 replay used 4,096 cells, 32 atmospheric levels,
40 ocean levels, float64, all-interface upwind vertical momentum, compiled
regional kernels and passive OpenMP waiting. Each rank owned 2,048 cells and
evaluated 2,618 including overlap. The initial four SSPRK43 Euler endpoints
and the final 600-second update agreed byte for byte for wind, pressure,
entropy, all three water species and cloud. The stage check compares cloud
amount during the RK sequence and cloud fraction after the blend.

Four consecutive 1,200-second coupled intervals, including an ocean layer
remap, produced byte-identical values in all 41 checkpoint tensors after
every interval. Global energy, water and salt agreed exactly between the
eight-thread control and the split path. The four-thread control's final salt
reduction differed by one float64 unit with identical underlying fields.

| CPU layout | Mean seconds per 600 s atmospheric step | Mean seconds per 1,200 s coupled interval |
| --- | ---: | ---: |
| One process, four threads | 1.835 | 13.195 |
| One process, eight threads | 1.782 | 14.334 |
| Two workers, four threads each; eight-thread driver | 1.696 | 13.667 |

The dycore times include both steps in each interval, averaged over eight
steps. The coupled mean includes the first remap in this short replay and
should not be taken as sustained throughput. The first three intervals
averaged 12.70, 13.66 and 13.23 wall seconds respectively. Mac performance
and long integrations remain unmeasured. The CPU forward tests cover
SSPRK3 and SSPRK43 and a three-substep donor transfer with limiting in
one partition. The serial portable moist and dry fixture checks passed.
