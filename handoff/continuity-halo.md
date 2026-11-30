# Atmospheric continuity halo experiment

The campaign accepts `--continuity-halo --threads 4` on CPU. The coupled
replay, numerical comparisons and timings are in the
[experiment results](../docs/CONTINUITY_HALO.md).

The subsequent [resident-atmosphere experiment](../docs/RESIDENT_ATMOSPHERE.md)
advances the full atmospheric dynamics timestep and transports cloud on both ranks.

The [resident coupled campaign](../docs/RESIDENT_COUPLED.md) advances the full
coastal interval on 2, 4 or 8 CPU workers. Seasonal radiation uses the campaign’s normal table path, cadence and NetCDF restart cache.
Use `--coupled-workers` to select the layout and the profiler’s `--total-threads` for a fixed-budget comparison.
