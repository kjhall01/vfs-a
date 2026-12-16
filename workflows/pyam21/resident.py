"""Two overlapping atmospheric subdomains, synchronized once per bounded Euler stage."""

from copy import deepcopy
from dataclasses import dataclass, replace
import multiprocessing as mp
from multiprocessing.connection import wait
import traceback
from threading import RLock

import torch

from vfs.atmosphere.model import MoistAtmosphere
from vfs.atmosphere.moist_conservative import MoistState
from vfs.atmosphere.steppers import BoundedSSPRK3
from vfs.geometry.mesh import VoronoiMesh
from workflows.pyam21.dynamics import dynamics_fields


# Distances are between adjacent cells. Start at either endpoint of an
# owned edge (one ring). Its force uses endpoint covectors and work on
# incident faces; the face limiter uses the neighboring node's demand,
# and computing that demand needs the incident donors and their continuity
# fields. Five rings is the conservative default for this composition,
# including compatible rotation. Coupled workers can select a narrower halo.
# Extra donor substeps exchange their ledger before using it again.
DEFAULT_HALO_RINGS = 5
FIELDS = ("u_e", "ps", "entropy_content", "water_content")


def _ids(mask):
    return mask.nonzero().flatten()


def _patch(global_mesh, cells_owned, edge_owned, *, halo=DEFAULT_HALO_RINGS, alignment=1):
    m = global_mesh
    ends = m.cellsOnEdge
    inside = cells_owned.clone()
    for _ in range(halo):
        if inside.all():
            break
        inside[ends[inside[ends].any(1)].flatten()] = True
    # An aligned horizontal extent keeps the CPU column kernels on their
    # vectorized path at the end of a worker batch. Add actual adjacent cells.
    extra = (-int(inside.sum())) % alignment
    if extra:
        left, right = ends.T
        neighbors = torch.zeros_like(inside, dtype=torch.long)
        neighbors.index_add_(0, left, inside[right].long())
        neighbors.index_add_(0, right, inside[left].long())
        candidates = _ids((neighbors > 0) & ~inside)
        order = neighbors[candidates].argsort(descending=True, stable=True)
        inside[candidates[order[:extra]]] = True
    cells = _ids(inside)
    edges = _ids(inside[ends].all(1))
    vertices = torch.unique(m.verticesOnEdge[edges])
    patch = VoronoiMesh.__new__(VoronoiMesh)
    torch.nn.Module.__init__(patch)
    patch.nCells, patch.nEdges, patch.nVertices = len(cells), len(edges), len(vertices)
    patch.rotation_scheme = m.rotation_scheme

    def mapping(count, ids):
        indices = torch.full((count,), -1, dtype=torch.long)
        indices[ids] = torch.arange(len(ids))
        return indices

    ci, ei, vi = (
        mapping(m.nCells, cells),
        mapping(m.nEdges, edges),
        mapping(m.nVertices, vertices),
    )
    patch.cellsOnEdge = ci[ends[edges]]
    patch.verticesOnEdge = vi[m.verticesOnEdge[edges]]
    incident = ei[m.safe_edges_on_cell[cells]]
    patch.valid_edges_on_cell = m.valid_edges_on_cell[cells] & (incident >= 0)
    patch.safe_edges_on_cell = incident.clamp_min(0)
    patch.edgeSignOnCell = m.edgeSignOnCell[cells]
    curl = ei[m.edgesOnVertex[vertices]]
    patch.edgesOnVertex = curl.clamp_min(0)
    patch.edgeSignOnVertex = m.edgeSignOnVertex[vertices] * (curl >= 0)
    stencil = ei[m.safe_rotation_stencil[edges]]
    patch.safe_rotation_stencil = stencil.clamp_min(0)
    patch.rotation_weights_masked = m.rotation_weights_masked[edges] * (stencil >= 0)
    take = inside[m.dual_transfer_cells] & (vi[m.dual_transfer_vertices] >= 0)
    patch.dual_transfer_cells = ci[m.dual_transfer_cells[take]]
    patch.dual_transfer_vertices = vi[m.dual_transfer_vertices[take]]
    patch.dual_transfer_weights = m.dual_transfer_weights[take]
    for k, ids in (
        ("cell_area", cells),
        ("edge_side_area", edges),
        ("dc_edge", edges),
        ("dv_edge", edges),
        ("coriolis_unit_vertex", vertices),
        ("dual_area", vertices),
    ):
        setattr(patch, k, getattr(m, k)[ids])
    return patch, cells, edges, cells_owned[cells], edge_owned[edges]


class _Collective:
    def __init__(self, peer, indices, boundary, buffers):
        self.peer = peer
        self.cells, self.edges, self.owned, self.edge_owned = indices
        self.boundary = boundary
        self.ghosts = _ids(~self.owned)
        self.buffers = buffers
        self.levels = buffers[-1].shape[1]

    def all_owned(self, values):
        local = bool(values.reshape(len(self.owned), -1)[self.owned].all())
        self.peer.send(local)
        other = self.peer.recv()
        return local and other

    def max_owned(self, values):
        local = float(values.reshape(len(self.owned), -1)[self.owned].max())
        self.peer.send(local)
        return max(local, self.peer.recv())

    def any_limited(self, beta):
        levels = self.levels
        horizontal, vertical = beta.split(
            (len(self.edges) * levels, len(self.cells) * (levels - 1))
        )
        local = bool(
            (horizontal.reshape(-1, levels)[self.edge_owned] < 1).any()
            or (vertical.reshape(-1, levels - 1)[self.owned] < 1).any()
        )
        self.peer.send(local)
        other = self.peer.recv()
        return local or other

    def refresh_donor(self, amounts):
        # Subcycling may carry information arbitrarily far. Refresh the
        # authoritative ledger before the next donor step in that case.
        ledger = amounts.reshape(len(self.cells), -1, amounts.shape[-1])
        width = amounts.shape[-1]
        shared = self.buffers[-1][:, :, :width]
        shared.index_copy_(0, self.cells[self.boundary], ledger[self.boundary])
        self.peer.send(True)
        self.peer.recv()
        ledger.index_copy_(0, self.ghosts, shared[self.cells[self.ghosts]])
        self.peer.send(True)
        self.peer.recv()


@dataclass(frozen=True)
class _TransportSettings:
    vertical_momentum: str
    vertical_entropy: str
    vapor_floor: float
    dry_floor: float
    gravity: float
    rotation_rate: float
    thermodynamics: object
    allow_condensate_roundoff: bool


def _worker(
    control,
    peer,
    patch,
    column,
    settings,
    indices,
    boundary,
    buffers,
    threads,
    compiled,
    fixed,
):
    try:
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        torch.set_grad_enabled(False)
        c, e, co, eo = indices
        model = MoistAtmosphere(
            patch,
            column,
            stepper=BoundedSSPRK3(vertical_momentum=settings.vertical_momentum,
                                  vertical_entropy=settings.vertical_entropy),
        )
        model.transport.vapor_floor = settings.vapor_floor
        model.transport.dry_floor = settings.dry_floor
        model.dynamics.kernel.gravity = settings.gravity
        model.dynamics.kernel.rotation_rate = settings.rotation_rate
        model.dynamics.thermodynamics = model.dynamics.kernel.mixture = (
            settings.thermodynamics
        )
        model.dynamics.allow_condensate_roundoff = settings.allow_condensate_roundoff
        model.transport.partition = _Collective(peer, indices, boundary[0], buffers)
        if compiled:
            from workflows.coupled.compilation import MESH_KERNELS

            for name in MESH_KERNELS:
                setattr(
                    patch,
                    name,
                    torch.compile(getattr(patch, name), dynamic=True, fullgraph=True),
                )
            kernel = model.dynamics.kernel
            kernel.mixture_gradients = torch.compile(
                kernel.mixture_gradients, dynamic=True, fullgraph=True
            )
        if fixed:
            from vfs.atmosphere.fixed_mesh_transport import FixedMeshTransport

            model.transport.fixed_mesh_transport = FixedMeshTransport(patch)
        field_ids = (e, c, c, c, c)
        owners = tuple(_ids(mask) for mask in (eo, co, co, co, co))
        ghosts = tuple(_ids(~mask) for mask in (eo, co, co, co, co))
        send = (boundary[1], boundary[0], boundary[0], boundary[0], boundary[0])
        control.send(None)
        while (request := control.recv()) is not None:
            dt, integrator, verify, use_tke = request
            state = MoistState(
                *(v[ids] for v, ids in zip(buffers[:4], field_ids)), patch, column
            )
            cloud = buffers[4][c]

            def publish(s, q, whole):
                for i, v in enumerate((*[getattr(s, k) for k in FIELDS], q)):
                    ids = owners[i] if whole else send[i]
                    buffers[i].index_copy_(0, field_ids[i][ids], v[ids])

            def exchange(s, q):
                publish(s, q, verify)
                peer.send(True)
                peer.recv()
                for i, v in enumerate((*[getattr(s, k) for k in FIELDS], q)):
                    ids = ghosts[i]
                    v.index_copy_(0, ids, buffers[i][field_ids[i][ids]])
                if verify:
                    control.send("stage")
                    control.recv()
                # Reader completion before either peer can publish the next stage.
                peer.send(True)
                peer.recv()

            fields = dynamics_fields(
                model, state, cloud, dt, integrator, exchange=exchange,
                tke=buffers[5][c] if use_tke else None,
            )
            publish(fields[0], fields[1], True)
            if use_tke:
                buffers[5].index_copy_(0, c[co], fields[2][co])
            control.send(None)
    except (BrokenPipeError, EOFError):
        pass
    except Exception:
        control.send(traceback.format_exc())
    finally:
        control.close()
        peer.close()


class ResidentAtmosphere:
    def __init__(self, model, threads, compiled=False):
        self.mesh, self.column = model.mesh, model.column
        mesh = model.mesh
        if (
            threads < 2
            or mesh.cell_area.device.type != "cpu"
            or mesh.rotation_scheme != "compatible"
        ):
            raise ValueError(
                "resident atmosphere requires a compatible CPU mesh and >=2 threads"
            )
        south = torch.zeros(mesh.nCells, dtype=torch.bool)
        south[mesh.cell_xyz[:, 2].argsort()[: mesh.nCells // 2]] = True
        edge = south[mesh.cellsOnEdge[:, 0]]
        parts = [_patch(mesh, south, edge), _patch(mesh, ~south, ~edge)]
        levels = len(model.column.B_interface) - 1
        shapes = [
            (mesh.nEdges, levels),
            (mesh.nCells, 1),
            (mesh.nCells, levels + 1),
            (mesh.nCells, levels + 1, 3),
            (mesh.nCells, levels + 1),
            (mesh.nCells, levels + 1),  # optional TKE, distinct from donor scratch
            (mesh.nCells, levels + 1, 4),
        ]
        self.buffers = [
            torch.empty(s, dtype=mesh.cell_area.dtype).share_memory_() for s in shapes
        ]
        self.partition_sizes = [(len(c), len(e)) for _, c, e, _, _ in parts]
        ctx = mp.get_context("spawn")
        peers = ctx.Pipe()
        self.pipes, self.workers = [], []
        self.lock = RLock()
        try:
            for i, (patch, c, e, co, eo) in enumerate(parts):
                col = deepcopy(model.column)
                if col.phi_s.ndim:
                    col.phi_s = col.phi_s[c]
                _, pc, pe, pco, peo = parts[1 - i]
                boundary = (
                    _ids(torch.isin(c, pc[~pco])),
                    _ids(torch.isin(e, pe[~peo])),
                )
                pipe, child = ctx.Pipe()
                t = model.transport
                worker = ctx.Process(
                    target=_worker,
                    args=(
                        child,
                        peers[i],
                        patch,
                        col,
                        _TransportSettings(
                            t.vertical_momentum,
                            t.vertical_entropy,
                            t.vapor_floor,
                            t.dry_floor,
                            model.dynamics.kernel.gravity,
                            model.dynamics.kernel.rotation_rate,
                            model.dynamics.thermodynamics,
                            model.dynamics.allow_condensate_roundoff,
                        ),
                        (c, e, co, eo),
                        boundary,
                        self.buffers,
                        (threads + i) // 2,
                        compiled,
                        t.fixed_mesh_transport is not None,
                    ),
                    daemon=True,
                )
                worker.start()
                child.close()
                self.pipes.append(pipe)
                self.workers.append(worker)
            for p in peers:
                p.close()
            self._receive()
        except BaseException:
            self.close()
            raise

    def _receive(self):
        # Read whichever rank finishes first so a failed peer cannot deadlock a collective.
        pending = self.pipes.copy()
        messages = []
        while pending:
            for p in wait(pending):
                msg = p.recv()
                if msg not in (None, "stage"):
                    raise RuntimeError(msg)
                messages.append(msg)
                pending.remove(p)
        if messages[0] != messages[1]:
            raise RuntimeError("resident workers disagree on stage")
        return messages[0]

    def close(self):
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

    def advance(self, state, cloud, dt, integrator, *, observe=None, tke=None):
        if state.mesh is not self.mesh or state.column is not self.column:
            raise ValueError("resident step needs its original mesh and column")
        if integrator not in ("ssprk3", "ssprk43"):
            raise ValueError("unknown resident atmosphere integrator")
        fields = (*[getattr(state, k) for k in FIELDS], cloud)
        if tke is not None:
            fields += (tke,)
        for value, target in zip(fields, self.buffers):
            if (
                value.shape != target.shape
                or value.dtype != target.dtype
                or value.device != target.device
            ):
                raise ValueError("resident state differs from the configured layout")
        if torch.is_grad_enabled() and any(v.requires_grad for v in fields):
            raise ValueError("resident atmosphere supports forward simulation only")
        with self.lock, torch.no_grad():
            if not self.pipes:
                raise RuntimeError("resident atmosphere is closed")
            try:
                for target, v in zip(self.buffers, fields):
                    target.copy_(v)
                for p in self.pipes:
                    p.send((dt, integrator, observe is not None, tke is not None))

                def collect():
                    out = [v.clone() for v in self.buffers[:5]]
                    return replace(state, **dict(zip(FIELDS, out[:4]))), out[4]

                while self._receive() == "stage":
                    observe(*collect())
                    for p in self.pipes:
                        p.send(True)
                output = collect()
                return output if tke is None else (*output, self.buffers[5].clone())
            except BaseException:
                self.close()
                raise
