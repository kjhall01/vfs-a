"""Lifetime and output boundary for the multiprocess coastal campaign."""
from contextlib import contextmanager
from dataclasses import replace
from io import BytesIO
import multiprocessing as mp
from multiprocessing.connection import wait
import traceback
import pickle

import torch

from workflows.coupled import campaign as c
from workflows.coupled.surface_output import sea_surface_temperature, surface_currents
from workflows.coupled.partition_routes import RunoffRoute, ShelfNeighbors, SharedRows
from workflows.coupled.resident import CoupledPartition, coupled_patches, map_state


@torch.no_grad()
def worker(rank, control, exchange, cfg, source, radiation_data, startup, counts, exchange_fields):
    try:
        torch.set_num_interop_threads(1)
        patch, rows, geography, payload, runoff, shelf, drop = pickle.loads(startup)
        del startup
        adapter, _, receiver, template = c.build(cfg, source, radiation_data, mesh=patch, geography=geography,
                                                 smoke_no_radiation=radiation_data is None)
        air, sea, _ = c.unpack(payload, adapter, receiver, template, None, verified_grid=True)
        del payload, template
        flux = {}
        receiver.land_surface.runoff_drop = drop
        part = CoupledPartition(rank, exchange, rows, counts, adapter, receiver, runoff, shelf)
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
            if any(sample.keys() != other.keys() for other in values[1:]):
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
        if any(sample != other for other in values[1:]):
            raise ValueError(f"ranks disagree on {path}")
        return sample
    return visit((), shards)


@contextmanager
def resident_workers(adapter, receiver, cfg, source, geography, payload, *, radiation_data=None, exchange_fields=False):
    """Start from a global checkpoint once. Steps are rank-to-rank until gather is requested."""
    radiating = radiation_data is not None
    if (adapter.radiation is not None) != radiating or bool(payload["air"]["radiation"]) != radiating:
        raise ValueError("worker radiation tables, parent driver and checkpoint radiation mode must agree")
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
    mesh = adapter.model.mesh
    catchment = receiver.land_surface
    ranks = cfg.coupled_workers
    parts, owners = coupled_patches(adapter, catchment, ranks, halo=cfg.halo)
    counts = dict(cell=mesh.nCells, edge=mesh.nEdges, land=int(catchment.land.sum()), wet=int(catchment.wet.sum()))
    for rank, (_, rows) in enumerate(parts):
        if not len(rows["land"].ids) or not len(rows["wet"].ids):
            raise ValueError(f"coastal worker {rank} requires land and water in its patch including halos")
    ctx = mp.get_context("spawn")
    capacity = max(mesh.nEdges * max(cfg.ocean_levels, cfg.atmosphere_levels),
                   mesh.nCells * 4 * (cfg.atmosphere_levels + 1))
    exchange = SharedRows(ctx, ranks, capacity)
    workers, pipes = [], []
    try:
        for rank, (patch, rows) in enumerate(parts):
            cfg_local = replace(cfg, cells=patch.nCells)
            pipe, child = ctx.Pipe()
            cells = rows["cell"].ids
            geo = {k: v[cells.numpy()] for k, v in geography.items()}
            local = map_state(payload, lambda kind, v: v[rows[kind].ids])
            runoff = RunoffRoute(catchment, owners, rank)
            shelf = ShelfNeighbors(mesh.cellsOnEdge[receiver.H.model.ocean.domain.active_edge], owners, rank)
            # A single byte packet avoids one OS shared-memory handle per small
            # tensor at spawn. Only the reusable exchange buffer is shared.
            startup = pickle.dumps((patch, rows, geo, local, runoff, shelf,
                                    catchment.runoff_drop[rows["land"].ids]), protocol=pickle.HIGHEST_PROTOCOL)
            process = ctx.Process(target=worker, args=(rank, child, exchange, cfg_local, source, radiation_data,
                                                      startup, counts, exchange_fields))
            process.start()
            child.close()
            pipes.append(pipe)
            workers.append(process)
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
        for p in pipes:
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
        results = self._request(("campaign", dt))
        first = results[0]
        if any(result[0] != first[0] for result in results[1:]):
            raise ValueError("partition clocks diverged")
        report = combine_reports([result[1] for result in results], self.area_fraction)
        surface = {}
        for name in first[2]:
            chunks = [torch.from_numpy(rank[2][name]) for rank in results]
            field = chunks[0].new_empty(sum(len(ids) for ids in self.cell_ids))
            for ids, chunk in zip(self.cell_ids, chunks):
                field[ids] = chunk
            surface[name] = field
        return first[0], report, surface

    def gather(self):
        shards = [torch.load(BytesIO(packet), weights_only=True) for packet in self._request("save")]
        return assembled(self.parts, shards)


def combine_reports(reports, weights):
    """Combine owned local means, event counts and peaks for one campaign ledger."""
    if any(reports[0].keys() != other.keys() for other in reports[1:]):
        raise ValueError("partition report keys differ")
    cadence = {"ocean_carrier_subdivisions", "gmredi_steps", "gm_limiting_passes",
               "redi_energy_limiting_passes", "eddy_decay_steps", "ale_steps"}
    peaks = {*c.OCEAN_PEAKS, *c.VAPOR_PEAKS, "surface_residual", "air_residual", "radiation_residual"}
    means = {*c.OCEAN_BOUNDARY_SUMS, "external", "upstream", "radiation_energy_residual", "gm_exchange_J_m2",
             "redi_exchange_J_m2", "eddy_dissipation_J_m2", "ale_energy_change_J_m2",
             "ice_sublimation_withheld_kg_m2", "runoff_kg_m2", "runoff_gravity_heat_J_m2",
             "interface_vapor_correction_kg_m2", "vapor_correction_kg_m2"}
    counts = {"gm_blocked_interfaces", "tke_limited_interfaces", "tke_deferred_columns",
              "ice_sublimation_limited_tiles", "gm_limited_interfaces", "redi_limited_fluxes",
              "redi_energy_limited_rows", "redi_energy_blocked_rows", "ale_changed_columns",
              "ale_deferred_columns", "vapor_correction_events", "interface_vapor_correction_events"}
    report = {}
    for key in reports[0]:
        values = [report[key] for report in reports]
        if key in means:
            report[key] = sum(w * v for w, v in zip(weights, values))
        elif key in peaks:
            report[key] = max(values)
        elif key in counts:
            report[key] = sum(values)
        elif key in cadence and all(v == values[0] for v in values):
            report[key] = values[0]
        else:
            raise ValueError(f"unrecognized or inconsistent partition report: {key}")
    return report
