"""Coupled atmosphere and ocean/ice/land experiment with independent native meshes."""
import argparse
from contextlib import ExitStack
import csv
from dataclasses import asdict, replace
from pathlib import Path
import time

import torch
from vfs import VoronoiMesh
from workflows.coupled import campaign as c
from workflows.coupled import two_grid_restart as restart
from workflows.coupled.snapshots import snapshot


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, help="Campaign settings, required on a fresh start")
    p.add_argument("--source", type=Path, required=True, help="PyAM21 checkout")
    p.add_argument("--output", type=Path, required=True, help="Experiment directory")
    p.add_argument("--steps", type=int, required=True, help="Additional whole physics intervals")
    p.add_argument("--threads", type=int, help="Total CPU thread budget")
    p.add_argument("--resident-coupled", action=argparse.BooleanOptionalAction, default=None,
                   help="Run fine-grid ocean and ice dynamics on persistent CPU patches")
    p.add_argument("--coupled-workers", type=int, choices=(2, 4, 8))
    p.add_argument("--halo", type=int, help="Surface halo width in cells (minimum 2)")
    p.add_argument("--mesh", type=Path, help="Atmospheric generators only")
    fine = p.add_mutually_exclusive_group()
    fine.add_argument("--ocean-mesh", type=Path, help="Surface generators only")
    fine.add_argument("--ocean-cells", type=int, help="Generate a new Voronoi surface")
    coast = p.add_mutually_exclusive_group()
    coast.add_argument("--island", action="store_true", help="Idealized island on the surface mesh")
    coast.add_argument("--geography", type=Path, help="Surface-mesh geography (.nc or .npz)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path, help="Start a new directory from a two-grid checkpoint")
    mode.add_argument("--restart", action="store_true", help="Continue latest checkpoint in --output")
    p.add_argument("--restart-every", type=int, help="Checkpoint interval in physics steps")
    rad = p.add_mutually_exclusive_group()
    rad.add_argument("--smoke-no-radiation", action="store_true")
    rad.add_argument("--radiation-data", type=Path)
    args = p.parse_args(argv)
    if args.steps < 1 or (args.ocean_cells is not None and args.ocean_cells < 16):
        p.error("use positive --steps and at least 16 ocean cells")
    if args.restart_every is not None and args.restart_every < 1:
        p.error("--restart-every must be positive")
    if args.restart and not args.output.is_dir():
        p.error("--restart requires an existing run directory")
    if not args.restart and args.output.exists():
        p.error("--output must be a fresh directory unless using --restart")
    with ExitStack() as stack:
        if args.restart:
            c.lock_run(args.output, stack)
            args.resume = c.latest_checkpoint(args.output, expected_format=restart.FORMAT)
        return run(args, p, stack)


@torch.no_grad()
def run(args, p, stack):
    saved = restart.read_setup(args.resume) if args.resume else {}
    settings = saved.get("config")
    if args.config:
        settings, fork = c._load_config(args.config)
        if fork is not None:
            p.error("use --resume for two-grid checkpoints and remove the shared-grid fork block")
    if settings is None:
        p.error("--config is required for a fresh experiment")
    if not args.radiation_data and not args.smoke_no_radiation:
        if saved.get("radiation", True):
            p.error("supply --radiation-data or select --smoke-no-radiation for a fresh smoke test")
        args.smoke_no_radiation = True
    if saved and saved["radiation"] == args.smoke_no_radiation:
        p.error("restart radiation mode must match the checkpoint")

    cfg = c.CampaignConfig(**settings)
    overrides = ("threads", "resident_coupled", "coupled_workers", "halo")
    cfg = replace(cfg, **{k: getattr(args, k) for k in overrides if getattr(args, k) is not None})
    if not cfg.resident_coupled and (args.halo is not None or args.coupled_workers is not None):
        p.error("--halo and --coupled-workers require resident_coupled")
    if cfg.resident_coupled and not cfg.shelf_redi:
        p.error("two-grid workers require shelf_redi")
    cfg.validate()
    torch.set_num_threads(cfg.threads)
    iterations = saved.get("iterations", cfg.lloyd_iterations)
    if args.mesh:
        cfg, xyz, info = c.load_mesh(cfg, args.mesh)
        air_hash = info["sha256"]
    else:
        xyz, air_hash = saved.get("air"), saved.get("air_hash")
        if xyz is not None:
            cfg = replace(cfg, cells=len(xyz), lloyd_iterations=0).validate()
    if args.ocean_mesh:
        points, digest = c.read_mesh(args.ocean_mesh)
    elif args.ocean_cells:
        points, digest = None, None
    else:
        points, digest = saved.get("surface"), saved.get("ocean_hash")
    count = len(points) if points is not None else args.ocean_cells or saved.get("ocean_cells")
    if count is None:
        p.error("a fresh experiment requires --ocean-mesh or --ocean-cells")
    if saved and (count != saved["ocean_cells"] or cfg.cells != saved["config"]["cells"]):
        raise ValueError("two-grid restart requires the original atmosphere and surface cell counts")
    iterations = 0 if points is not None else iterations
    ocean = VoronoiMesh(count, generator_xyz=points, lloyd_iters=iterations,
                        rotation_scheme="compatible", verbose=False)
    geography = None if args.island else saved.get("geography")
    if args.geography:
        geography = c.load_geography(args.geography, mesh_sha256=digest,
                                     xyz=points if points is not None else ocean.cell_xyz.numpy())
    adapter, air, receiver, sea = c.build(
        cfg, args.source, args.radiation_data, smoke_no_radiation=args.smoke_no_radiation,
        generator_xyz=xyz, ocean_mesh=ocean, geography=geography, island=args.island)
    adapter.campaign_mesh_sha256 = air_hash
    adapter.ocean_mesh_sha256 = digest
    grid = receiver.exchange_grid
    # Only a new output directory can change the execution layout. First
    # authenticate the checkpoint using its original layout and every current
    # physical setting. The new run then records its own complete fingerprint.
    original = cfg
    if args.resume and not args.restart:
        original = replace(cfg, **{key: saved["config"][key] for key in overrides})
    identity = c.fingerprint(original, adapter, args.smoke_no_radiation, air_hash)
    coords = restart.restart_grid(adapter, air, receiver, sea, original, xyz, points, iterations)
    if args.resume:
        air, sea, ledger, last = restart.restore(
            args.resume, coords, identity, adapter, air, receiver, sea, original)
        if original != cfg:
            identity = c.fingerprint(cfg, adapter, args.smoke_no_radiation, air_hash)
            coords = restart.restart_grid(adapter, air, receiver, sea, cfg, xyz, points, iterations)
    else:
        ledger, last = c.initial_ledger(adapter, air, receiver, sea), None
    if args.smoke_no_radiation and air.time_seconds + args.steps * cfg.physics_dt > c.DAY:
        p.error("radiation-off smoke is limited to one simulated day including prior steps")

    workers = None
    if cfg.resident_coupled:
        from .ocean_workers import ocean_workers
        workers = stack.enter_context(ocean_workers(receiver, sea, cfg))
        print(f"{cfg.coupled_workers} ocean workers, {cfg.threads} total threads, "
              f"{workers.air_threads} concurrent atmosphere threads, halo {cfg.halo}", flush=True)

    root = args.output
    row = c.diagnostics(adapter, air, receiver, sea, ledger, cfg)
    fields, last_sample = list(row), None
    if args.restart:
        fields, last_sample, _ = c.archive_previous_output(root, air.time_seconds, fields, two_grid=True)
    else:
        root.mkdir(parents=True)
        c.lock_run(root, stack)
    layout = dict(air_cells=grid.air.nCells, ocean_cells=ocean.nCells, intersections=len(grid.area),
                  air_mesh_sha256=air_hash, ocean_mesh_sha256=digest, ocean_lloyd_iterations=iterations,
                  land_cells=0 if sea.land is None else len(sea.land.skin),
                  geography_sha256=getattr(adapter, "geography_hash", None), fingerprint=identity,
                  start_seconds=air.time_seconds, steps=args.steps, radiation=not args.smoke_no_radiation)
    c.atomic_json(root / "configuration.json", dict(model=asdict(cfg), experiment=layout))
    print(f"{cfg.cells} atmosphere, {ocean.nCells} surface, {layout['land_cells']} land, "
          f"{len(grid.area)} intersections", flush=True)

    folder = root / "restarts"
    folder.mkdir(exist_ok=True)
    cadence = args.restart_every or cfg.restart_days * c.DAY // cfg.physics_dt

    def save():
        payload = c.pack(adapter, air, receiver, sea, identity, ledger)
        payload["surface_output"] = dict(last=last)
        c.checkpoint(folder / f"restart_{air.time_seconds:08d}.nc", payload,
                     grid=coords, time_attrs=c.clock_attrs(adapter))

    if not args.restart:
        save()
    snapshot(root, adapter, air, receiver, sea, last_flux=last)
    c.atomic_json(root / "status.json", dict(status="running", latest=row))
    with ((root / "diagnostics.csv").open("a", newline="") as stream,
          (root / "exchange.csv").open("a", newline="") as transfers,
          (root / "timing.csv").open("a", newline="") as timings):
        timing = csv.writer(timings)
        if not timings.tell():
            timing.writerow(["seconds", "advance_wall_s", "threads", "ocean_workers", "halo"])
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not stream.tell():
            writer.writeheader()
        if last_sample != air.time_seconds:
            writer.writerow(row)
        stream.flush()
        for step in range(1, args.steps + 1):
            start = time.monotonic()
            amounts, exchange = {}, {}
            air, sea, report = c.advance(adapter, air, receiver, sea, cfg.physics_dt, cfg,
                                          surface_amounts=amounts, exchange_fields=exchange,
                                          ocean_workers=workers)
            elapsed = time.monotonic() - start
            timing.writerow([air.time_seconds, elapsed, cfg.threads,
                             cfg.coupled_workers if workers else 0, cfg.halo if workers else 0])
            timings.flush()
            last = dict(amounts, dt=cfg.physics_dt)
            budget = {k: float(v) for k, v in exchange["exchange_budget"].items()}
            if step == 1:
                audit = csv.DictWriter(transfers, fieldnames=["seconds", *budget])
                if not transfers.tell():
                    audit.writeheader()
            audit.writerow(dict(seconds=air.time_seconds, **budget))
            transfers.flush()
            c.record_interval(ledger, report)
            row = c.diagnostics(adapter, air, receiver, sea, ledger, cfg)
            writer.writerow(row)
            stream.flush()
            if ledger["steps"] % cadence == 0 or step == args.steps:
                save()
            print(f"Step {step}/{args.steps}, day {row['day']:.6f}, {elapsed:.3f} wall s, "
                  f"numerical residual {row['numerical_energy_residual_J_m2']:.7g} J/m²", flush=True)
    snapshot(root, adapter, air, receiver, sea, last_flux=last)
    c.atomic_json(root / "status.json", dict(status="completed", latest=row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
