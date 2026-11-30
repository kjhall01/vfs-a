"""Two CPU ranks for the horizontal layer-mass flux and its divergence."""
from dataclasses import dataclass
from functools import partial
import multiprocessing as mp
from threading import RLock
import traceback
from types import SimpleNamespace

import torch

from vfs.geometry.mesh.grid import VoronoiMesh


@dataclass
class Partition:
    cells: torch.Tensor
    edges: torch.Tensor
    peer_cells: torch.Tensor
    peer_edges: torch.Tensor
    geometry: SimpleNamespace


def _local_indices(owned, needed, peer):
    """Number owned rows first, then unique ghost rows in global ID order."""
    ghosts = torch.unique(needed[~torch.isin(needed, owned)])
    ids = torch.cat((owned, ghosts))
    ordered, permutation = ids.sort()
    return permutation[torch.searchsorted(ordered, needed)], torch.searchsorted(peer, ghosts)


def partitions(mesh):
    # Split on latitude for small, connected boundaries. Retain native row
    # order within each rank. The first endpoint owns each oriented edge.
    south, north = mesh.cell_xyz[:, 2].argsort().tensor_split(2)
    cells = [south.sort().values, north.sort().values]
    left = torch.isin(mesh.cellsOnEdge[:, 0], cells[0])
    edges = [left.nonzero().flatten(), (~left).nonzero().flatten()]
    result = []
    for rank in range(2):
        c, e = cells[rank], edges[rank]
        endpoints, pc = _local_indices(c, mesh.cellsOnEdge[e], cells[1 - rank])
        valid = mesh.valid_edges_on_cell[c]
        incident = mesh.safe_edges_on_cell[c]
        # Padding is masked by the native divergence. Keep it local.
        incident = torch.where(valid, incident, incident[:, :1])
        local, pe = _local_indices(e, incident, edges[1 - rank])
        all_edges = torch.cat((e, edges[1 - rank][pe]))
        geometry = SimpleNamespace(
            cellsOnEdge=endpoints, edge_side_area=mesh.edge_side_area[e],
            safe_edges_on_cell=local, valid_edges_on_cell=valid,
            edgeSignOnCell=mesh.edgeSignOnCell[c], dv_edge=mesh.dv_edge[all_edges],
            cell_area=mesh.cell_area[c],
        )
        result.append(Partition(c, e, pc, pe, geometry))
    return result


def _worker(pipe, part, own, peer, threads, compiled):
    try:
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        interpolate = partial(VoronoiMesh._cell_to_edge_values, part.geometry)
        divergence = partial(VoronoiMesh._div_values, part.geometry)
        if compiled:
            interpolate = torch.compile(interpolate, fullgraph=True, dynamic=True)
            divergence = torch.compile(divergence, fullgraph=True, dynamic=True)
        pipe.send(None)
        with torch.no_grad():
            while pipe.recv():
                dp = torch.cat((own.dp, peer.dp.index_select(0, part.peer_cells)))
                own.edge_dp.copy_(interpolate(dp))
                torch.mul(own.velocity, own.edge_dp, out=own.flux)
                pipe.send(None)
                pipe.recv()  # Both owners have published this stage's fluxes.
                flux = torch.cat((own.flux, peer.flux.index_select(0, part.peer_edges)))
                own.div.copy_(divergence(flux))
                pipe.send(None)
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()


class ContinuityHalo:
    """Persistent single-host workers. Inputs and returned fields are global."""
    def __init__(self, mesh, levels, threads, *, compiled=False):
        if mesh.cell_area.device.type != 'cpu' or threads < 2:
            raise ValueError("continuity halo requires a CPU mesh and at least two threads")
        self.parts = partitions(mesh)
        self.lock = RLock()
        self.workers = []
        self.pipes = []
        self.buffers = []
        self.levels = levels
        self.dtype = mesh.cell_area.dtype

        def shared(rows):
            return torch.empty((rows, levels), dtype=self.dtype).share_memory_()

        for p in self.parts:
            self.buffers.append(SimpleNamespace(
                dp=shared(len(p.cells)), velocity=shared(len(p.edges)),
                edge_dp=shared(len(p.edges)), flux=shared(len(p.edges)), div=shared(len(p.cells)),
            ))
        ctx = mp.get_context('spawn')
        try:
            for i in range(2):
                pipe, child = ctx.Pipe()
                process = ctx.Process(target=_worker, args=(
                    child, self.parts[i], self.buffers[i], self.buffers[1 - i],
                    (threads + i) // 2, compiled), daemon=True)
                process.start()
                child.close()
                self.workers.append(process)
                self.pipes.append(pipe)
            self._receive()
        except BaseException:
            self.close()
            raise

    def _receive(self):
        for p in self.pipes:
            error = p.recv()
            if error is not None:
                raise RuntimeError(f"continuity halo worker failed:\n{error}")

    def close(self):
        # Shutdown also handles partial startup and workers blocked mid-stage.
        with self.lock:
            for p in self.pipes:
                p.close()
            for w in self.workers:
                w.join(timeout=1)
                if w.is_alive():
                    w.terminate()
                    w.join()
            self.pipes.clear()
            self.workers.clear()

    def __call__(self, dp, velocity):
        if torch.is_grad_enabled() and (dp.requires_grad or velocity.requires_grad):
            raise ValueError("continuity halo supports forward simulation only")
        with self.lock, torch.no_grad():
            if not self.pipes:
                raise RuntimeError("continuity halo is closed")
            for x, field in ((dp, 'cells'), (velocity, 'edges')):
                rows = sum(len(getattr(p, field)) for p in self.parts)
                if x.shape != (rows, self.levels) or x.dtype != self.dtype or x.device.type != 'cpu':
                    raise ValueError("continuity halo input differs from its mesh layout")
            try:
                for p, b in zip(self.parts, self.buffers):
                    torch.index_select(dp, 0, p.cells, out=b.dp)
                    torch.index_select(velocity, 0, p.edges, out=b.velocity)
                for _ in range(2):
                    for pipe in self.pipes:
                        pipe.send(True)
                    self._receive()
                edge_dp, flux = torch.empty_like(velocity), torch.empty_like(velocity)
                div = torch.empty_like(dp)
                for p, b in zip(self.parts, self.buffers):
                    edge_dp.index_copy_(0, p.edges, b.edge_dp)
                    flux.index_copy_(0, p.edges, b.flux)
                    div.index_copy_(0, p.cells, b.div)
                return edge_dp, flux, div
            except BaseException:
                self.close()
                raise
