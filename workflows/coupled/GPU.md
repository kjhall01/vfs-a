# Full coupled campaign: device and precision

`--device cpu|cuda|cuda:N|mps` and `--dtype float32|float64` select execution
explicitly (YAML defaults: `device: cpu`, `dtype: float64`). The mesh, levels,
timestep schedule, forcing and enabled processes are retained.
`cuda:N` indexes the GPUs visible to the allocated process. The
entire atmosphere/column and ocean/ice calculation uses the same GPU and mesh.
No component is distributed across multiple GPUs in this pass.

| Device | Floating-point types | Example |
| --- | --- | --- |
| CPU | float64 (default), float32 | `--device cpu --dtype float64` |
| CUDA GPU | float64 (default), float32 | `--device cuda:0 --dtype float64` |
| Apple GPU / MPS | float32 | `--device mps --dtype float32` |

MPS cannot represent float64. Requesting that pair fails with a clear error;
there is no automatic downcast. Float16/bfloat16 are not supported by this
solver configuration. The Python `example` initializer also accepts an explicit
`device` and `dtype`; construction no longer changes the caller's default dtype.

The workflow retains seasonal/diurnal SeaEsfRad, RAS convection, clouds,
atmospheric mixing, Roquet ocean dynamics and TKE mixing, GM–Redi, eddy decay,
backscatter/biharmonic dissipation, adaptive thermal ALE, moving category ice,
snow and prognostic ice temperature as configured. CUDA never implicitly turns
off radiation or substitutes a simpler physics package. `--compile` remains an
independent option for the same nine tensor regions.

**Float32 is experimental.** Full-physics CPU float32 checks pass, but a 32-cell,
four-interval comparison at the default 1200/240/3600-second schedule has a
maximum scaled eddy-content difference of about 0.167 from float64 (maximum
specific eddy-energy difference 0.0753 J/kg). Completing
a run is not evidence that its precision is adequate for a climate campaign.
Use `--reference-dtype float64` in the comparison below. See the recorded
[precision measurements](https://github.com/kjhall01/vfs-a/blob/2fec020844bea9a2177d8ed18aaee3a43c8919bc/verification/atmosphere/pyam21/campaign/precision/README.md).

The lagged mixing budget uses `max(1e-9, 32*eps(dtype))`; reciprocal ice-drag
Newton convergence uses `max(1e-12, 32*eps(dtype))`. The FP32 value is
3.814697265625e-6. These checks otherwise demand sub-ulp convergence in FP32.
Float64 thresholds remain unchanged; explicit drag tolerances remain literal.
Neither adjustment changes fluxes, imposes a state floor or disables a guard.
The existing energy/entropy checks already scale with native dtype epsilon.

## Environment and inputs

Use a GPU notebook, terminal or batch job. An A100 is a suitable FP64 target.
Request one GPU; a four-GPU node type does not require using all four.
Use a CUDA-enabled PyTorch environment, and install this checkout
and its pinned optional dependency into that same environment:

```bash
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
python -m pip install .
python -m pip install -r workflows/pyam21/requirements.txt
```

Keep the upstream namelist checkout at revision
`e1bdfcc3b23c05adea80b35af880702bb85718eb`, as described in [CAMPAIGN.md](CAMPAIGN.md).
Transfer your existing `mesh_16384_exact.npy`, local YAML and extracted
`input_data/sea_esf` directory to storage available to the job. Do not use the
`+cpu` wheel from this repository's Linux CPU CI recipe in the GPU environment.

Set these paths to the transferred files, from the VFS repository root:

```bash
CONFIG=/path/to/aquaplanet-local.yaml
MESH=/path/to/mesh_16384_exact.npy
PYAM_SOURCE=/path/to/PyAM21
RADIATION_DATA=/path/to/input_data/sea_esf
DEVICE=cuda:0
DTYPE=float64
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

For MPS, set `DEVICE=mps` and `DTYPE=float32` instead. Use a PyTorch installation
with MPS support and check `torch.backends.mps.is_available()` rather than the
CUDA availability command above. Leave `PYTORCH_ENABLE_MPS_FALLBACK` unset;
unsupported MPS operators must be reported rather than silently moved to CPU.
The cuBLAS variable is only relevant to CUDA.

GPU execution requires deterministic PyTorch algorithms for exact same-device
restart replay. The CLI configures the cuBLAS workspace if unset, rejects an
incompatible setting, and restores the caller's deterministic-algorithm policy
on exit. Set the environment variable before starting Python, particularly in
Jupyter where CUDA may already have been used. Unsupported deterministic
operations fail visibly; there is no silent CPU or eager fallback.

## Preflight, then the two-day segment

First use eager GPU execution to isolate device placement from compiler behavior:

```bash
python -I workflows/coupled/campaign.py \
  --config "$CONFIG" --mesh "$MESH" --source "$PYAM_SOURCE" \
  --radiation-data "$RADIATION_DATA" \
  --device "$DEVICE" --dtype "$DTYPE" --threads 4 --no-compile \
  --output gpu-preflight --preflight --verbose
```

The preflight executes all components, including fresh real-table radiation,
writes a CPU-stored restart, reloads it onto the GPU and requires exact replay.
It writes `configuration.json`, `run.log`, `status.json` and `preflight_restart.nc`. Device and compilation details appear in the log.
Unavailable hardware is an explicit logged failure before model construction.

After qualification, start a fresh segment:

```bash
python -I workflows/coupled/campaign.py \
  --config "$CONFIG" --mesh "$MESH" --source "$PYAM_SOURCE" \
  --radiation-data "$RADIATION_DATA" \
  --device "$DEVICE" --dtype "$DTYPE" --threads 4 --no-compile \
  --output gpu-2day --stop-after-days 2 --verbose
```

Use the same flags and a new output directory on resume, adding
`--resume gpu-2day/restarts/restart_00172800.nc --stop-after-days 14` to advance
to absolute model day 14. Scheduler wall limits still apply. Choose a restart
cadence in the YAML appropriate to those limits before starting a long run;
an abrupt scheduler kill cannot run Python's last-good exception handler.

## Focused GPU regression tests

Run against an installed wheel from a copied test/workflow tree outside the
checkout, following the installed-wheel CI convention. For a quick development
check at the checkout root:

```bash
python -m pip install pytest
VFS_TEST_CUDA_COMPILE=1 python -m pytest tests/test_coupled_device.py -q
```

Use `VFS_TEST_MPS_COMPILE=1` for the optional MPS compilation case instead.
The device cases exercise eager and compiled full coupling, device ownership,
analytic radiation fresh/cache/fresh, independent budgets, disk restart and
NetCDF. They skip when the required hardware is absent; a skipped case is not GPU evidence.
The real-table comparison above is a separate required GPU check.

## Ownership, restart and performance limits

Geometry/data preprocessing and NetCDF/file access stay on CPU. Geometry moves
before physics maps and prognostic states are constructed; hot tensors remain
on the chosen device. Upstream table caches follow their input tensors' device.
The upstream climatology reader still interpolates prescribed records on the
host and transfers profiles, so this is not a claim of zero host work/transfers.

Checkpoints store tensors on CPU and `unpack` explicitly restores device
placement. NetCDF continuation verifies the grid, clock, tensor layout and precision before accepting the state.

Eager checks, iterative solves and scalar diagnostics still synchronize with
the host. They remain in place for this correctness pass; GPU speedup is not
guaranteed. Subsequent optimization should use the measured profile while
retaining the same budgets, checks and active physical processes.
