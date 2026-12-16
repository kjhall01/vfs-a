"""Fresh, serial aquaplanet experiment with independent native meshes."""
import argparse
import csv
from dataclasses import asdict, replace
from pathlib import Path
import time

import torch
from vfs import VoronoiMesh
from workflows.coupled import campaign as c
from workflows.coupled.snapshots import snapshot


@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True, help="Aquaplanet physics and atmosphere settings")
    p.add_argument("--source", type=Path, required=True, help="PyAM21 checkout")
    p.add_argument("--output", type=Path, required=True, help="New experiment directory")
    p.add_argument("--steps", type=int, required=True, help="Number of whole physics intervals")
    p.add_argument("--threads", type=int)
    p.add_argument("--mesh", type=Path, help="Atmospheric generators only, no state or geography")
    fine = p.add_mutually_exclusive_group(required=True)
    fine.add_argument("--ocean-mesh", type=Path, help="Surface generators only")
    fine.add_argument("--ocean-cells", type=int, help="Generate a new Voronoi surface")
    rad = p.add_mutually_exclusive_group(required=True)
    rad.add_argument("--smoke-no-radiation", action="store_true")
    rad.add_argument("--radiation-data", type=Path)
    args = p.parse_args(argv)
    settings, fork = c._load_config(args.config)
    if fork is not None:
        p.error("a two-grid experiment starts from analytic initial conditions, remove the fork block")
    cfg = c.CampaignConfig(**settings)
    if args.threads is not None:
        cfg = replace(cfg, threads=args.threads)
    cfg.validate()
    if args.steps < 1 or (args.ocean_cells is not None and args.ocean_cells < 16):
        p.error("use positive --steps and at least 16 ocean cells")
    if args.smoke_no_radiation and args.steps * cfg.physics_dt > c.DAY:
        p.error("radiation-off smoke is limited to one simulated day")
    if args.output.exists():
        p.error("--output must be a fresh directory")
    torch.set_num_threads(cfg.threads)
    iterations = cfg.lloyd_iterations
    cfg, xyz, info = c.load_mesh(cfg, args.mesh)
    points, digest = c.read_mesh(args.ocean_mesh) if args.ocean_mesh else (None, None)
    ocean = VoronoiMesh(
        args.ocean_cells if points is None else len(points), generator_xyz=points,
        lloyd_iters=iterations if points is None else 0, rotation_scheme="compatible", verbose=False,
    )
    adapter, air, receiver, sea = c.build(
        cfg, args.source, args.radiation_data, smoke_no_radiation=args.smoke_no_radiation,
        generator_xyz=xyz, ocean_mesh=ocean)
    adapter.campaign_mesh_sha256 = info.get("sha256")
    adapter.ocean_mesh_sha256 = digest
    grid = receiver.exchange_grid
    ledger = c.initial_ledger(adapter, air, receiver, sea)
    root = args.output
    root.mkdir(parents=True)
    layout = dict(air_cells=grid.air.nCells, ocean_cells=ocean.nCells, intersections=len(grid.area),
                  air_mesh_sha256=adapter.campaign_mesh_sha256, ocean_mesh_sha256=digest,
                  ocean_lloyd_iterations=iterations if points is None else 0,
                  steps=args.steps, radiation=not args.smoke_no_radiation)
    c.atomic_json(root / "configuration.json", dict(model=asdict(cfg), experiment=layout))
    print(f"{cfg.cells} atmosphere, {ocean.nCells} ocean, {len(grid.area)} intersections", flush=True)
    snapshot(root, adapter, air, receiver, sea)
    row = c.diagnostics(adapter, air, receiver, sea, ledger, cfg)
    with ((root / "diagnostics.csv").open("w", newline="") as stream,
          (root / "exchange.csv").open("w", newline="") as transfers):
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
        stream.flush()
        for step in range(1, args.steps + 1):
            start = time.monotonic()
            amounts, fields = {}, {}
            air, sea, report = c.advance(adapter, air, receiver, sea, cfg.physics_dt, cfg,
                                          surface_amounts=amounts, exchange_fields=fields)
            elapsed = time.monotonic() - start
            budget = {k: float(v) for k, v in fields["exchange_budget"].items()}
            if step == 1:
                audit = csv.DictWriter(transfers, fieldnames=["seconds", *budget])
                audit.writeheader()
            audit.writerow(dict(seconds=air.time_seconds, **budget))
            transfers.flush()
            c.record_interval(ledger, report)
            row = c.diagnostics(adapter, air, receiver, sea, ledger, cfg)
            writer.writerow(row)
            stream.flush()
            print(f"Step {step}/{args.steps}, day {row['day']:.6f}, {elapsed:.3f} wall s, "
                  f"numerical residual {row['numerical_energy_residual_J_m2']:.7g} J/m²", flush=True)
    snapshot(root, adapter, air, receiver, sea, last_flux=dict(amounts, dt=cfg.physics_dt))
    c.atomic_json(root / "status.json", dict(status="completed", latest=row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
