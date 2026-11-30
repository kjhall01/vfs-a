"""Replay a coastal checkpoint in memory with radiation off and compare both paths."""
import argparse
from dataclasses import replace
from pathlib import Path
import time

import torch
import yaml

from workflows.coupled import campaign as c


def compare(x, y, path):
    if torch.is_tensor(x):
        if x.dtype != y.dtype or x.shape != y.shape or not torch.equal(
            x.contiguous().reshape(-1).view(torch.uint8),
            y.contiguous().reshape(-1).view(torch.uint8),
        ):
            raise AssertionError(f"{path} differs")
        return 1
    if isinstance(x, dict):
        if x.keys() != y.keys():
            raise AssertionError(f"{path} keys differ")
        return sum(compare(v, y[k], f"{path}/{k}") for k, v in x.items())
    if x != y:
        raise AssertionError(f"{path} differs")
    return 0


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "mesh", "restart", "source"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--intervals", type=int, default=3)
    args = parser.parse_args()
    if args.intervals < 1:
        parser.error("--intervals must be positive")
    cfg = c.CampaignConfig(**yaml.safe_load(args.config.read_text()))
    cfg = replace(cfg, device="cpu", threads=args.threads, overlap_dynamics=False,
                  continuity_halo=True)
    cfg, xyz, info = c.load_mesh(cfg, args.mesh)
    geo = c.load_geography(args.restart, mesh_sha256=info["sha256"], xyz=xyz)
    a, initial, receiver, template = c.build(
        cfg, args.source, None, generator_xyz=xyz, geography=geo, smoke_no_radiation=True)
    kernel = a.model.dynamics.kernel
    halo = kernel.continuity_halo
    try:
        c.check_grid(args.restart, c.grid_coordinates(a, initial, receiver, template), c.clock_attrs(a))
        payload = c.read_checkpoint(args.restart)
        payload["air"]["radiation"] = None
        air, sea, _ = c.unpack(payload, a, receiver, template, None, verified_grid=True)
        states = {"serial": (air, sea), "halo": (air, sea)}
        for i in range(-1, args.intervals):
            results = {}
            for mode in (("serial", "halo") if i % 2 == 0 else ("halo", "serial")):
                kernel.continuity_halo = halo if mode == "halo" else None
                x, y = states[mode]
                start = time.perf_counter()
                x, y, _ = c.advance(a, x, receiver, y, cfg.physics_dt, cfg)
                elapsed = time.perf_counter() - start
                if i >= 0:
                    states[mode] = x, y
                    print(f"interval {i+1} {mode} {elapsed:.4f} s", flush=True)
                results[mode] = dict(checkpoint=c.pack(a, x, receiver, y, "replay", {}),
                                     inventories=c.inventories(a, x, receiver, y))
            count = compare(results["serial"], results["halo"], "state")
            print(f"matched {count} tensors and scalar values", flush=True)
    finally:
        halo.close()


if __name__ == "__main__":
    main()
