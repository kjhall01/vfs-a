# Profile the coupled campaign

`tools/profile_coupled.py` times the campaign's physical intervals, including atmosphere, ocean, ice, column physics, surface exchange and scheduled remapping. Use the same configuration, grid and inputs as the campaign you want to measure.

```bash
python -u tools/profile_coupled.py \
  --config workflows/coupled/earth_shelf_4096_395d_native_drag.yaml \
  --mesh "$MESH" --geography "$GEOGRAPHY" --source "$PYAM21" \
  --radiation-data "$RADIATION_DATA" \
  --warmup-intervals 4 --measure-intervals 24 --sample-io \
  --output runs/coupled-profile
```

Pass `--resume /path/to/restart.nc` to measure an evolved state. The profiler checks grid, clock, tensor layout and radiation mode. Use `--threads`, `--compile` or `--no-compile` to compare execution settings. Repeat `--set KEY=VALUE` to override a campaign option. For scaling across worker processes, use the [resident profiler](../docs/RESIDENT_COUPLED.md#compare-layouts-using-one-local-checkpoint).

| Output | Contents |
| --- | --- |
| `summary.txt` | Exclusive wall time and call counts by operator |
| `profile.json` | Timing aggregates, configuration, memory and throughput |
| `intervals.csv`, `intervals.jsonl` | Per-interval costs and scheduled events |
| `sample_snapshot.nc`, `sample_restart.nc`, `sample_diagnostics.json` | Output costs measured separately when `--sample-io` is set |

Compare runs from the same checkpoint with the same number of warmup and timed intervals. Choose a window that includes the slower scheduled events, such as radiation and ALE. Use exclusive time to rank component costs. Inclusive time includes each component's children.

On CUDA, interval timing synchronizes at the end of each interval. Add `--synchronize-stages` in a separate invocation for per-stage device timings. Use `--torch-trace-intervals 1` for an additional operator trace after the timed run.
