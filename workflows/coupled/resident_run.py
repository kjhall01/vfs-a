"""Lifetime and output boundary for the two-process radiation-off coastal experiment."""
from contextlib import contextmanager
from dataclasses import replace
from io import BytesIO
import multiprocessing as mp
from multiprocessing.connection import wait
import traceback

import torch

from workflows.coupled import campaign as c
from workflows.coupled.surface_output import sea_surface_temperature, surface_currents
from workflows.coupled.partition_routes import RunoffRoute, ShelfNeighbors
from workflows.coupled.resident import CoupledPartition, coupled_patches, map_state


@torch.no_grad()
def worker(rank, control, peer, cfg, source, patch, rows, geography, payload, runoff, shelf, drop, exchange_fields):
    try:
        torch.set_num_interop_threads(1)
        adapter, _, receiver, template = c.build(cfg, source, None, mesh=patch, geography=geography,
                                                 smoke_no_radiation=True)
        air, sea, _ = c.unpack(payload, adapter, receiver, template, None, verified_grid=True)
        del payload, template
        flux = {}
        receiver.land_surface.runoff_drop = drop
        part = CoupledPartition(rank, peer, rows, adapter, receiver, runoff, shelf)
        control.send(None)
        while (message := control.recv()) != "close":
            op, dt = message if isinstance(message, tuple) else (message, cfg.physics_dt)
            if op == "warmup":
                c.advance(adapter, air, receiver, sea, cfg.physics_dt, cfg)
                control.send(None)
            elif op == "campaign":
                flux = {}
                air, sea, report = c.advance(adapter, air, receiver, sea, dt, cfg, surface_amounts=flux,
                                             exchange_fields=flux if exchange_fields else None)
                part.sync_interval(air, sea)
                surface = {k: flux[k] for k in ("precipitation", "evaporation")}
                if cfg.average_hours:
                    surface.update(sst=sea_surface_temperature(sea),
                                   **surface_currents(sea, receiver.H.model.ocean.domain))
                owned = {k: v[rows["cell"].owned].numpy() for k, v in surface.items()}
                control.send((air.time_seconds, report, owned))
            elif op == "save":
                state = c.pack(adapter, air, receiver, sea, "replay", {})
                state["air"]["fingerprint"] = "replay"
                state["flux"] = flux
                owned = map_state(state, lambda kind, value: value[rows[kind].owned])
                packet = BytesIO()
                torch.save(owned, packet)
                control.send(packet.getvalue())
            else:
                raise ValueError(op)
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        control.send(f"worker {rank} failed\n{traceback.format_exc()}")
    finally:
        control.close()
        peer.close()


def receive(pipes):
    pending = list(pipes)
    values = {}
    while pending:
        for conn in wait(pending):
            try:
                msg = conn.recv()
            except EOFError as exc:
                raise RuntimeError(f"worker {pipes.index(conn)} exited before completing the operation") from exc
            if isinstance(msg, str):
                raise RuntimeError(msg)
            pending.remove(conn)
            values[conn] = msg
    return [values[conn] for conn in pipes]


def assembled(parts, shards):
    """Rebuild fields for explicit output and verification, outside the step timer."""
    def visit(path, values):
        sample = values[0]
        if isinstance(sample, dict):
            if sample.keys() != values[1].keys():
                raise ValueError(f"rank field keys differ at {path}")
            return {k: visit((*path, k), [v[k] for v in values]) for k in sample}
        def gather(kind, value):
            selections = [rows[kind].ids[rows[kind].owned] for _, rows in parts]
            out = value.new_empty((sum(len(ids) for ids in selections), *value.shape[1:]))
            for ids, data in zip(selections, values):
                out.index_copy_(0, ids, data)
            return out
        if isinstance(sample, torch.Tensor):
            return map_state(sample, gather, path)
        if values[0] != values[1]:
            raise ValueError(f"ranks disagree on {path}")
        return sample
    return visit((), shards)


@contextmanager
def resident_workers(adapter, receiver, cfg, source, geography, payload, *, exchange_fields=False):
    """Start from a global checkpoint once. Steps are rank-to-rank until gather is requested."""
    if adapter.radiation is not None or payload["air"]["radiation"]:
        raise ValueError("resident coupled replay currently supports radiation-off columns")
    if cfg.ice_ocean_drag != "native_edge":
        raise ValueError("resident coupled replay requires native_edge drag; midpoint uses a global CG solve")
    if cfg.overlap_dynamics or cfg.resident_atmosphere or cfg.continuity_halo:
        raise ValueError("resident coupled workers own both dynamics and use one ordered halo channel")
    area = adapter.model.mesh.cell_area
    if area.device.type != "cpu" or area.dtype != torch.float64:
        raise ValueError("resident coupled replay requires a float64 CPU mesh")
    if geography is None or not hasattr(receiver, "land_surface"):
        raise ValueError("supply a coastal checkpoint with native land and water columns")
    if cfg.ale_remap and not cfg.partial_cell_layers:
        raise ValueError("resident ALE requires the coordinated partial-cell projection")
    if cfg.gm_redi and not cfg.shelf_redi:
        raise ValueError("resident GM/Redi currently requires the shelf operator")
    parts, owners = coupled_patches(adapter, receiver.land_surface)
    ctx = mp.get_context("spawn")
    peers = ctx.Pipe()
    workers, pipes = [], []
    try:
        for rank, (patch, rows) in enumerate(parts):
            cfg_local = replace(cfg, cells=patch.nCells)
            pipe, child = ctx.Pipe()
            cells = rows["cell"].ids
            geo = {k: v[cells.numpy()] for k, v in geography.items()}
            local = map_state(payload, lambda kind, v: v[rows[kind].ids])
            catchment = receiver.land_surface
            runoff = RunoffRoute(catchment, owners, rank, peers[rank])
            mesh = adapter.model.mesh
            shelf = ShelfNeighbors(mesh.cellsOnEdge[receiver.H.model.ocean.domain.active_edge], owners, rank, peers[rank])
            process = ctx.Process(target=worker, args=(rank, child, peers[rank], cfg_local, source, patch,
                                 rows, geo, local, runoff, shelf, catchment.runoff_drop[rows["land"].ids], exchange_fields))
            process.start()
            child.close()
            pipes.append(pipe)
            workers.append(process)
        for peer in peers:
            peer.close()
        receive(pipes)
        yield WorkerGroup(parts, pipes, area)
        for p in pipes:
            p.send("close")
    finally:
        for w in workers:
            w.join(timeout=1)
            if w.is_alive():
                w.terminate()
                w.join()
        for p in (*pipes, *peers):
            p.close()


class WorkerGroup:
    def __init__(self, parts, pipes, area):
        self.parts, self.pipes = parts, pipes
        self.cell_ids = [rows["cell"].ids[rows["cell"].owned] for _, rows in parts]
        self.area_fraction = [float(area[ids].sum() / area.sum()) for ids in self.cell_ids]

    def warmup(self):
        self._request("warmup")

    def _request(self, operation):
        for pipe in self.pipes:
            pipe.send(operation)
        return receive(self.pipes)

    def campaign_step(self, dt):
        first, second = self._request(("campaign", dt))
        if first[0] != second[0]:
            raise ValueError("partition clocks diverged")
        report = combine_reports(first[1], second[1], self.area_fraction)
        surface = {}
        for name in first[2]:
            chunks = [torch.from_numpy(rank[2][name]) for rank in (first, second)]
            field = chunks[0].new_empty(sum(len(ids) for ids in self.cell_ids))
            for ids, chunk in zip(self.cell_ids, chunks):
                field[ids] = chunk
            surface[name] = field
        return first[0], report, surface

    def gather(self):
        shards = [torch.load(BytesIO(packet), weights_only=True) for packet in self._request("save")]
        return assembled(self.parts, shards)


def combine_reports(left, right, weights):
    """Combine owned local means, event counts and peaks for one campaign ledger."""
    if left.keys() != right.keys():
        raise ValueError("partition report keys differ")
    cadence = {"ocean_carrier_subdivisions", "gmredi_steps", "gm_limiting_passes",
               "redi_energy_limiting_passes", "eddy_decay_steps", "ale_steps"}
    peaks = {*c.OCEAN_PEAKS, *c.VAPOR_PEAKS, "surface_residual", "air_residual", "radiation_residual"}
    means = {"external", "upstream", "radiation_energy_residual", "gm_exchange_J_m2",
             "redi_exchange_J_m2", "eddy_dissipation_J_m2", "ale_energy_change_J_m2",
             "ice_sublimation_withheld_kg_m2", "runoff_kg_m2", "runoff_gravity_heat_J_m2",
             "interface_vapor_correction_kg_m2", "vapor_correction_kg_m2"}
    counts = {"gm_blocked_interfaces", "tke_limited_interfaces", "tke_deferred_columns",
              "ice_sublimation_limited_tiles", "gm_limited_interfaces", "redi_limited_fluxes",
              "redi_energy_limited_rows", "redi_energy_blocked_rows", "ale_changed_columns",
              "ale_deferred_columns", "vapor_correction_events", "interface_vapor_correction_events"}
    report = {}
    for key, a in left.items():
        b = right[key]
        if key in means:
            report[key] = weights[0] * a + weights[1] * b
        elif key in peaks:
            report[key] = max(a, b)
        elif key in counts:
            report[key] = a + b
        elif key in cadence and a == b:
            report[key] = a
        else:
            raise ValueError(f"unrecognized or inconsistent partition report: {key}")
    return report
