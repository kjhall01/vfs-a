"""Replay a radiation-off native coastal checkpoint on two persistent CPU ranks."""
import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch
import yaml

from workflows.coupled import campaign as c
from workflows.coupled.resident_run import resident_workers


def differences(ref, sample, path=""):
    if isinstance(ref, dict):
        if ref.keys() != sample.keys():
            raise ValueError(f"checkpoint keys differ at {path}")
        for k, v in ref.items():
            yield from differences(v, sample[k], f"{path}/{k}")
    elif torch.is_tensor(ref):
        if ref.shape != sample.shape or ref.dtype != sample.dtype:
            raise ValueError(f"{path} shape or dtype differs")
        a, b = ref.reshape(-1).contiguous(), sample.reshape(-1).contiguous()
        mismatch = (a.view(torch.uint8) != b.view(torch.uint8)).reshape(len(a), a.element_size()).any(-1)
        if mismatch.any():
            delta = (a.double() - b.double()).abs()
            yield path, float(delta.max()), int(mismatch.sum())
    elif ref != sample:
        raise ValueError(f"{path} differs")


@torch.no_grad()
def replay(args):
    cfg = c.CampaignConfig(**yaml.safe_load(args.config.read_text()))
    cfg = replace(cfg, device="cpu", threads=args.threads, overlap_dynamics=False,
                  resident_coupled=False, resident_atmosphere=False, continuity_halo=False)
    if args.atmosphere_vertical_momentum is not None:
        cfg = replace(cfg, atmosphere_vertical_momentum=args.atmosphere_vertical_momentum)
    cfg, xyz, mesh_info = c.load_mesh(cfg, args.mesh)
    geography = c.load_geography(args.restart, mesh_sha256=mesh_info["sha256"], xyz=xyz)
    adapter, initial, receiver, template = c.build(cfg, args.source, None, generator_xyz=xyz,
                                                   geography=geography, smoke_no_radiation=True)
    c.check_grid(args.restart, c.grid_coordinates(adapter, initial, receiver, template), c.clock_attrs(adapter))
    payload = c.read_checkpoint(args.restart)
    payload["air"]["radiation"] = None
    c.check_state_layout(payload, c.pack(adapter, initial, receiver, template, None, {}))
    payload["ledger"] = {}
    payload.pop("surface_output", None)
    controls = () if args.worker_only else (args.threads, 2 * args.threads)
    states = {n: c.unpack(payload, adapter, receiver, template, None, verified_grid=True)[:2] for n in controls}
    with resident_workers(adapter, receiver, cfg, args.source, geography, payload,
                          exchange_fields=bool(controls)) as workers:
        if controls:
            workers.warmup()
            for n, (air, sea) in states.items():
                torch.set_num_threads(n)
                c.advance(adapter, air, receiver, sea, cfg.physics_dt, cfg)
        for i in range(args.intervals):
            start = perf_counter()
            stop, distributed_report, _ = workers.campaign_step(cfg.physics_dt)
            print(f"interval {i+1} 2x{args.threads} {perf_counter()-start:.3f}s "
                  f"end {stop} ALE {distributed_report['ale_steps']}", flush=True)
            if args.worker_only and not args.snapshots:
                continue
            candidate = workers.gather()
            distributed_air, distributed_sea, _ = c.unpack(candidate, adapter, receiver, template,
                                                            None, verified_grid=True)
            if args.snapshots:
                flux = dict(dt=cfg.physics_dt, **{k: candidate["flux"][k] for k in ("precipitation", "evaporation")})
                c.snapshot(args.snapshots / f"state_{distributed_air.time_seconds:08d}.nc",
                           adapter, distributed_air, receiver, distributed_sea, last_flux=flux)
            for threads, (air, sea) in states.items():
                torch.set_num_threads(threads)
                flux = {}
                start = perf_counter()
                air, sea, report = c.advance(adapter, air, receiver, sea, cfg.physics_dt, cfg, surface_amounts=flux, exchange_fields=flux)
                if cfg.average_hours:
                    c.sea_surface_temperature(sea)
                    c.surface_currents(sea, receiver.H.model.ocean.domain)
                print(f"interval {i+1} 1x{threads} {perf_counter()-start:.3f}s", flush=True)
                states[threads] = air, sea
                state = c.pack(adapter, air, receiver, sea, "replay", {})
                state["air"]["fingerprint"] = "replay"
                state["flux"] = flux
                diff = list(differences(state, candidate))
                expected = c.inventories(adapter, air, receiver, sea)
                actual = c.inventories(adapter, distributed_air, receiver, distributed_sea)
                delta = {k: actual[k]-v for k,v in expected.items()}
                print(f"field differences (path, max absolute, count) {diff}; inventory deltas {delta}", flush=True)
                report_delta = {k: distributed_report[k] - v for k, v in report.items() if distributed_report[k] != v}
                print(f"interval report deltas {report_delta}", flush=True)
                if args.exact and (diff or any(delta.values())):
                    raise AssertionError("partitioned replay differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "mesh", "restart", "source"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--atmosphere-vertical-momentum", choices=("centered", "upwind"),
                        help="override the campaign configuration for all three controls")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads per rank")
    parser.add_argument("--intervals", type=int, default=4)
    parser.add_argument("--exact", action="store_true", help="stop at the first differing checkpoint")
    parser.add_argument("--worker-only", action="store_true", help="run the two workers without serial controls")
    parser.add_argument("--snapshots", type=Path, help="write a global campaign NetCDF snapshot after each interval")
    args = parser.parse_args()
    if args.worker_only and args.exact:
        parser.error("--exact requires serial comparisons")
    if min(args.threads, args.intervals) <= 0:
        parser.error("threads and intervals must be positive")
    if args.snapshots:
        args.snapshots.mkdir(parents=True, exist_ok=False)
    replay(args)


if __name__ == "__main__":
    main()
