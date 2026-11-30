# Two-process atmospheric mass continuity

The coupled campaign enables the single-host Python prototype with
`--continuity-halo --threads 4` or `continuity_halo: true` in its configuration.
The default is off. The two spawned CPU workers divide the configured threads
between them during the continuity operator. The driver uses its usual thread
count for the other operations. Use `--no-continuity-halo` for the serial control.

Each worker owns half of the cells by latitude. The first endpoint owns each
edge. Workers read the neighboring pressure-thickness rows from the other
rank's shared memory, interpolate to owned edges and calculate oriented mass
flux once. After both ranks finish, each reads the boundary fluxes it needs
for the native divergence in original edge-slot order. The driver collects edge
thickness, flux and cell divergence. The rest of the atmospheric stage and
all other components run through the original operators. This prototype targets
forward simulations on one CPU host.

A 4,096-cell day-145 Earth restart used 32 atmospheric and 40 ocean levels,
full-column upwind momentum, float64, four threads total, standard regional
Inductor compilation, radiation off and component overlap off. On a Linux AMD
EPYC 9V74, a warmed continuity call took 0.52 ms serial and 7.35 ms split
(medians of three 30-call batches, including staging and collection).
Two independent runs each replayed the same three consecutive 1,200-second
coupled intervals after warm-up. Comparisons and file I/O were outside timings.

| Wall seconds per coupled interval | Serial | Two ranks |
| --- | ---: | ---: |
| First replay | 10.73 | 10.59 |
| Second replay | 10.12 | 10.31 |

In the second replay all 41 checkpoint tensors matched byte for byte after
each interval, and the global inventories matched exactly. The interval timings
do not establish an overall throughput gain. A larger group of operations
could reuse local state across calls and amortize the measured overhead.
Mac throughput and many-year evolution have not been measured.

Run the same in-memory comparison from the checkout using the campaign
configuration, saved generators and coastal restart of interest:

```sh
python -m tools.profile_continuity_halo --config "$CONFIG" --mesh "$MESH" \
  --restart "$CHECKPOINT" --source "$PYAM21" --threads 4 --intervals 3
```

