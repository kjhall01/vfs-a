"""Replay a native coastal checkpoint on 2, 4, or 8 persistent CPU ranks."""
import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from statistics import mean

import torch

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
    cfg = c.CampaignConfig(**c.read_config(args.config))
    ranks = cfg.coupled_workers if args.coupled_workers is None else args.coupled_workers
    if type(ranks) is not int or ranks not in (2, 4, 8):
        raise ValueError("coupled_workers must be 2, 4, or 8")
    if args.total_threads is not None:
        if args.total_threads <= 0 or args.total_threads % ranks:
            raise ValueError("--total-threads must be positive and divisible by --coupled-workers")
        args.threads = args.total_threads // ranks
    cfg = replace(cfg, coupled_workers=ranks, device="cpu", threads=args.threads, overlap_dynamics=False,
                  resident_coupled=False, resident_atmosphere=False, continuity_halo=False)
    if args.halo is not None:
        cfg = replace(cfg, halo=args.halo)
    if args.compile is not None:
        cfg = replace(cfg, compile=args.compile)
    if args.atmosphere_vertical_momentum is not None:
        cfg = replace(cfg, atmosphere_vertical_momentum=args.atmosphere_vertical_momentum)
    cfg, xyz, mesh_info = c.load_mesh(cfg, args.mesh)
    geography = c.load_geography(args.restart, mesh_sha256=mesh_info["sha256"], xyz=xyz)
    adapter, initial, receiver, template = c.build(cfg, args.source, args.radiation_data, generator_xyz=xyz,
                                                   geography=geography, smoke_no_radiation=args.radiation_data is None)
    # As in a campaign fork, the checkpoint's generators can reproduce the
    # same grid with a few ulps of roundoff in the reconstructed metrics.
    c.check_grid(args.restart, c.grid_coordinates(adapter, initial, receiver, template),
                 c.clock_attrs(adapter), regenerated_metrics=args.mesh == args.restart)
    payload = c.read_checkpoint(args.restart)
    if args.radiation_data is None:
        payload["air"]["radiation"] = None
    elif payload["air"]["radiation"] is None:
        raise ValueError("supply a radiation-enabled checkpoint for a radiation-on replay")
    if initial.tke_energy is not None and "tke_energy" not in payload["air"]:
        payload["air"]["tke_energy"] = torch.zeros_like(initial.tke_energy)
    c.check_state_layout(payload, c.pack(adapter, initial, receiver, template, None, {}))
    payload["ledger"] = {}
    payload.pop("surface_output", None)
    controls = () if args.worker_only else (
        (args.total_threads,) if args.total_threads is not None else (args.threads, ranks * args.threads)
    )
    parallel_times = []
    control_times = {n: [] for n in controls}
    states = {n: c.unpack(payload, adapter, receiver, template, None, verified_grid=True)[:2] for n in controls}
    with resident_workers(adapter, receiver, cfg, args.source, geography, payload,
                          radiation_data=args.radiation_data, exchange_fields=bool(controls)) as workers:
        print(f"halo {cfg.halo} rings, cells including halos {[patch.nCells for patch, _ in workers.parts]}", flush=True)
        workers.warmup()
        if controls:
            for n, (air, sea) in states.items():
                torch.set_num_threads(n)
                c.advance(adapter, air, receiver, sea, cfg.physics_dt, cfg)
        for i in range(args.intervals):
            start = perf_counter()
            stop, distributed_report, _ = workers.campaign_step(cfg.physics_dt)
            parallel_times.append(perf_counter() - start)
            print(f"interval {i+1} {ranks}x{args.threads} {parallel_times[-1]:.3f}s "
                  f"end {stop} ALE {distributed_report['ale_steps']}", flush=True)
            if args.worker_only and not args.snapshots:
                continue
            candidate = workers.gather()
            distributed_air, distributed_sea, _ = c.unpack(candidate, adapter, receiver, template,
                                                            None, verified_grid=True)
            if args.snapshots:
                flux = dict(dt=cfg.physics_dt, **{k: candidate["flux"][k] for k in ("precipitation", "evaporation")})
                c.snapshot(args.snapshots,
                           adapter, distributed_air, receiver, distributed_sea, last_flux=flux)
            for threads, (air, sea) in states.items():
                torch.set_num_threads(threads)
                flux = {}
                start = perf_counter()
                air, sea, report = c.advance(adapter, air, receiver, sea, cfg.physics_dt, cfg, surface_amounts=flux, exchange_fields=flux)
                if cfg.average_hours:
                    c.sea_surface_temperature(sea)
                    c.surface_currents(sea, receiver.H.model.ocean.domain)
                control_times[threads].append(perf_counter() - start)
                print(f"interval {i+1} 1x{threads} {control_times[threads][-1]:.3f}s", flush=True)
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


    seconds = mean(parallel_times)
    print(f"mean {ranks}x{args.threads}: {seconds:.3f} s/interval, {cfg.physics_dt/(365*seconds):.3f} SYPD")
    for n, times in control_times.items():
        print(f"mean 1x{n}: {mean(times):.3f} s/interval, distributed speedup {mean(times)/seconds:.3f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "mesh", "restart", "source"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--radiation-data", type=Path,
                        help="enable seasonal radiation with the extracted sea_esf directory (default: radiation off)")
    parser.add_argument("--atmosphere-vertical-momentum", choices=("centered", "upwind"),
                        help="override vertical momentum for every layout")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None, help="override compilation in the config")
    parser.add_argument("--halo", type=int, metavar="RINGS", help="cell rings around each worker patch (overrides config)")
    parser.add_argument("--coupled-workers", type=int, choices=(2, 4, 8), help="geographic workers (overrides config)")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--threads", type=int, default=4, help="CPU threads per worker")
    budget.add_argument("--total-threads", type=int, help="fixed total threads for the serial and distributed comparison")
    parser.add_argument("--intervals", type=int, default=4)
    parser.add_argument("--exact", action="store_true", help="stop at the first differing checkpoint")
    parser.add_argument("--worker-only", action="store_true", help="time the workers without serial controls")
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
