"""Resident ocean patches for independent atmosphere and surface meshes."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
import multiprocessing as mp
import pickle
import traceback

import torch

from . import campaign as c
from .partition_routes import SharedRows
from .resident import CoupledPartition, map_state, surface_patches
from .resident_run import combine_reports, receive


def _transfer(source, target, rows=None):
    """Copy the state into shared storage, or write just this patch's owned rows."""
    def write(kind, value, dst):
        if rows is None:
            dst.copy_(value)
        else:
            r = rows[kind]
            dst.index_copy_(0, r.ids[r.owned], value[r.owned])

    map_state(source, write, target=target)


@torch.no_grad()
def _worker(rank, pipe, startup, counts, cfg, exchange, shared):
    try:
        torch.set_num_interop_threads(1)
        torch.set_num_threads(cfg.threads)
        mesh, rows, wet, depth = pickle.loads(startup)
        del startup
        domain = c.OceanDomain(mesh, wet, depth=depth)
        owner, template = c.build_water(cfg, mesh, domain)
        receiver = c.ThermalIceReceiver(owner)
        CoupledPartition(rank, exchange, rows, counts, None, receiver, None, None)
        pipe.send(None)
        while (dt := pipe.recv()) is not None:
            # Every patch reads the same snapshot including its halo. Once all
            # ranks hold private tensors the input buffer can double as output.
            local = map_state(shared, lambda kind, v: v.index_select(0, rows[kind].ids))
            exchange.barrier.wait()
            sea = c.with_water_fields(template, local)
            water, external, report = c._advance_water(None, None, receiver, sea, dt, cfg, None)
            if external != 0:
                raise ValueError("ocean workers require unforced dynamics")
            _transfer(c.water_fields(water), shared, rows)
            pipe.send(report)
            del sea, local, water
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        pipe.send(f"ocean worker {rank} failed\n{traceback.format_exc()}")
    finally:
        pipe.close()


@dataclass
class OceanWorkers:
    pipes: list
    shared: dict
    weights: list
    air_threads: int

    def advance(self, sea, dt, advance_air):
        _transfer(c.water_fields(sea), self.shared)
        for pipe in self.pipes:
            pipe.send(dt)
        if self.air_threads:
            previous = torch.get_num_threads()
            try:
                torch.set_num_threads(self.air_threads)
                air = advance_air()
            finally:
                torch.set_num_threads(previous)
        reports = receive(self.pipes)
        if not self.air_threads:
            air = advance_air()
        # The next interval reuses shared storage. A returned state must
        # remain valid across further steps and after shutdown.
        water = c.with_water_fields(sea, c.copy_tree(self.shared))
        return air, (water, 0., combine_reports(reports, self.weights))


@contextmanager
def ocean_workers(receiver, sea, cfg):
    """Partition only native dynamics. Exchange, land and ALE stay on the parent."""
    cfg.validate()
    domain = receiver.H.model.ocean.domain
    if not (cfg.resident_coupled and cfg.shelf_redi and hasattr(receiver, "exchange_grid")):
        raise ValueError("two-grid ocean workers require resident_coupled and shelf_redi")
    ranks = cfg.coupled_workers
    mesh = receiver.wind.mesh
    parts, _ = surface_patches(receiver.wind, ~domain.wet_cell, ranks, halo=cfg.halo)
    if any(not len(rows["wet"].ids) for _, rows in parts):
        raise ValueError("each ocean patch including its halo must contain water")
    # Reserve one thread from each team for the concurrent atmosphere.
    # At one thread per rank run the two components consecutively.
    per_rank = max(1, cfg.threads // ranks - 1)
    air_threads = cfg.threads - ranks * per_rank
    local = replace(cfg, resident_coupled=False, threads=per_rank)
    ctx = mp.get_context("spawn")
    exchange = SharedRows(ctx, ranks, mesh.nEdges * cfg.ocean_levels)
    shared = map_state(c.water_fields(sea), lambda kind, v: torch.empty_like(v).share_memory_())
    counts = dict(cell=mesh.nCells, edge=mesh.nEdges)
    weights, processes, pipes = [], [], []
    try:
        for rank, (patch, rows) in enumerate(parts):
            cells = rows["cell"]
            weights.append(float(mesh.cell_area[cells.ids[cells.owned]].sum() / mesh.cell_area.sum()))
            startup = pickle.dumps((patch, rows, domain.wet_cell[cells.ids], domain.depth[cells.ids]),
                                   protocol=pickle.HIGHEST_PROTOCOL)
            parent, child = ctx.Pipe()
            process = ctx.Process(target=_worker, args=(rank, child, startup, counts, local, exchange, shared))
            process.start()
            child.close()
            processes.append(process)
            pipes.append(parent)
        receive(pipes)
        yield OceanWorkers(pipes, shared, weights, air_threads)
        for pipe in pipes:
            pipe.send(None)
    finally:
        for process in processes:
            process.join(timeout=1)
            if process.is_alive():
                process.terminate()
                process.join()
        for pipe in pipes:
            pipe.close()
