# Development archive

The [pre-cleanup source tree](https://github.com/kjhall01/vfs-a/tree/2fec020844bea9a2177d8ed18aaee3a43c8919bc) preserves the experiments with their original inputs, scripts and reports. For the model and current workflows, start with the [project guide](../README.md).

| Historical material | Location |
| --- | --- |
| Numerical measurements, coupled pilots, timing logs and benchmark outputs | [Verification archive](https://github.com/kjhall01/vfs-a/tree/2fec020844bea9a2177d8ed18aaee3a43c8919bc/verification) |
| Extraction comparisons, dependency inventories and old CI reports | [Development documentation](https://github.com/kjhall01/vfs-a/tree/2fec020844bea9a2177d8ed18aaee3a43c8919bc/docs) |
| One-off comparison scripts | [Historical tools](https://github.com/kjhall01/vfs-a/tree/2fec020844bea9a2177d8ed18aaee3a43c8919bc/tools) |
| Engineering handoffs, including campaign and halo experiments | [Handoff archive](https://github.com/kjhall01/vfs-a/tree/2fec020844bea9a2177d8ed18aaee3a43c8919bc/handoff) |

To reproduce an old command with its matching files, create a separate checkout from the repository root:

```bash
git worktree add --detach ../vfs-development-archive 2fec020844bea9a2177d8ed18aaee3a43c8919bc
```
