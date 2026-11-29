"""Compare two resident CPU ranks against both serial controls on a coastal checkpoint."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch
import yaml

from tools.profile_continuity_halo import compare
from workflows.coupled import campaign
from workflows.pyam21.dynamics import dynamics_fields
from workflows.pyam21.resident import FIELDS


def contents(state, cloud):
    return dict(cloud=cloud, **{key: getattr(state, key) for key in FIELDS})


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "mesh", "restart", "source"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--intervals", type=int, default=3)
    args = parser.parse_args()
    if args.threads < 2 or args.intervals < 1:
        parser.error("positive interval count and at least two threads required")
    cfg = campaign.CampaignConfig(**yaml.safe_load(args.config.read_text()))
    cfg = replace(
        cfg,
        device="cpu",
        threads=args.threads,
        overlap_dynamics=False,
        continuity_halo=False,
        resident_atmosphere=True,
    )
    cfg, xyz, info = campaign.load_mesh(cfg, args.mesh)
    geography = campaign.load_geography(
        args.restart, mesh_sha256=info["sha256"], xyz=xyz
    )
    adapter, initial, receiver, template = campaign.build(
        cfg,
        args.source,
        None,
        generator_xyz=xyz,
        geography=geography,
        smoke_no_radiation=True,
    )
    pool = adapter.resident_atmosphere
    try:
        campaign.check_grid(
            args.restart,
            campaign.grid_coordinates(adapter, initial, receiver, template),
            campaign.clock_attrs(adapter),
        )
        payload = campaign.read_checkpoint(args.restart)
        payload["air"]["radiation"] = None
        air, sea, _ = campaign.unpack(
            payload, adapter, receiver, template, None, verified_grid=True
        )
        print(
            "local cells and edges including ghosts", pool.partition_sizes, flush=True
        )
        stages = []
        dt, method = cfg.atmosphere_dt, cfg.atmosphere_dynamics_integrator
        ref = dynamics_fields(
            adapter.model,
            air.atmosphere,
            air.cloud_fraction,
            dt,
            method,
            exchange=lambda s, q: stages.append(contents(s, q)),
        )

        def verify_stage(s, q):
            compare(stages.pop(0), contents(s, q), "Euler")

        split = pool.advance(
            air.atmosphere, air.cloud_fraction, dt, method, observe=verify_stage
        )
        compare(contents(*ref), contents(*split), "RK")
        assert not stages
        print("All Euler endpoints and final RK blend match byte for byte", flush=True)

        modes = ("half", "full", "resident")
        states = {mode: (air, sea) for mode in modes}
        # Include ordinary adapter validation, packing and assembly in dycore timing.
        native = campaign.advance_dynamics

        def measured(*args, **kwargs):
            start = perf_counter()
            result = native(*args, **kwargs)
            atmosphere_times.append(perf_counter() - start)
            return result

        campaign.advance_dynamics = measured
        try:
            for i in range(-1, args.intervals):
                records = {}
                for mode in modes[i % 3 :] + modes[: i % 3]:
                    torch.set_num_threads(
                        cfg.threads // 2 if mode == "half" else cfg.threads
                    )
                    adapter.resident_atmosphere = pool if mode == "resident" else None
                    x, y = states[mode]
                    atmosphere_times = []
                    start = perf_counter()
                    x, y, _ = campaign.advance(
                        adapter, x, receiver, y, cfg.physics_dt, cfg
                    )
                    elapsed = perf_counter() - start
                    if i >= 0:
                        states[mode] = x, y
                        print(
                            f"interval {i + 1} {mode} coupled {elapsed:.4f} "
                            f"atmosphere {sum(atmosphere_times):.4f}",
                            flush=True,
                        )
                    records[mode] = (
                        campaign.pack(adapter, x, receiver, y, "replay", {}),
                        campaign.inventories(adapter, x, receiver, y),
                    )
                for mode in ("half", "resident"):
                    n = compare(records["full"][0], records[mode][0], "checkpoint")
                    deltas = {
                        k: v - records["full"][1][k]
                        for k, v in records[mode][1].items()
                    }
                    print(
                        f"matched {n} {mode} checkpoint tensors, inventory differences {deltas}",
                        flush=True,
                    )
                    if mode == "resident":
                        compare(records["full"][1], records[mode][1], "inventories")
        finally:
            campaign.advance_dynamics = native
    finally:
        pool.close()


if __name__ == "__main__":
    main()
