"""Experimental CPU replay of a coupled coastal restart on two resident subdomains."""
from dataclasses import dataclass
from functools import cached_property
from math import prod

import torch

from vfs.ocean.transport import CarrierOutflowError
from vfs.ocean.stratified.remap import ThermalProjectionInfeasible
from workflows.coupled.partition_routes import _exchange
from workflows.pyam21.dynamics import dynamics_fields
from workflows.pyam21.resident import _Collective, _ids, _patch, FIELDS


@dataclass
class Rows:
    """Global IDs in local order, with send and receive rows in wire order."""
    ids: torch.Tensor
    owned: torch.Tensor
    send: torch.Tensor

    @cached_property
    def ghosts(self):
        return _ids(~self.owned)


def coupled_patches(adapter, catchment):
    mesh = adapter.model.mesh
    owners = torch.ones(mesh.nCells, dtype=torch.long)
    owners[mesh.cell_xyz[:, 2].argsort()[: mesh.nCells // 2]] = 0
    patches = []
    layouts = []
    for rank in range(2):
        patch, cells, edges, co, eo = _patch(mesh, owners == rank, owners[mesh.cellsOnEdge[:, 0]] == rank, alignment=32)
        # Preserve the full-grid reconstructions, even at the artificial outer rim.
        # Missing contributors have zero weights, never a spurious edge-zero impulse.
        for key in ("cell_xyz", "cell_rec_basis1", "cell_rec_basis2", "cell_rec_w1",
                    "cell_rec_w2", "cell_edge_area", "nEdgesOnCell"):
            setattr(patch, key, getattr(mesh, key)[cells])
        patch.cell_edge_area_masked = patch.cell_edge_area * patch.valid_edges_on_cell
        patch.patch_wind_coefficients = adapter.mapping.coefficients[cells] * patch.valid_edges_on_cell[..., None]
        for key in ("edge_normal", "edge_xyz", "edge_tangent"):
            setattr(patch, key, getattr(mesh, key)[edges])
        patch.radius, patch.maxEdges = mesh.radius, mesh.maxEdges
        patch.vertex_xyz = mesh.vertex_xyz[torch.unique(mesh.verticesOnEdge[edges])]
        ei = torch.full((mesh.nEdges,), -1, dtype=torch.long)
        ei[edges] = torch.arange(len(edges))
        st = ei[mesh.safe_tan_stencil[edges]]
        patch.safe_tan_stencil = st.clamp_min(0)
        patch.tan_weights_masked = mesh.tan_weights_masked[edges] * (st >= 0)
        land = catchment.land
        land_rows = (land.long().cumsum(0) - 1)[cells[land[cells]]]
        wet_rows = ((~land).long().cumsum(0) - 1)[cells[~land[cells]]]
        layouts.append(dict(cell=(cells, co), edge=(edges, eo),
                            land=(land_rows, co[land[cells]]), wet=(wet_rows, co[~land[cells]])))
        patches.append(patch)
    parts = []
    for rank in range(2):
        rows = {}
        for key, (ids, owned) in layouts[rank].items():
            others, owner = layouts[1-rank][key]
            rows[key] = Rows(ids, owned, _ids(torch.isin(ids, others[~owner])))
        parts.append((patches[rank], rows))
    return parts, owners


def map_state(tree, function, path=()):
    if isinstance(tree, dict):
        return {k: map_state(v, function, path + (k,)) for k, v in tree.items()}
    if isinstance(tree, torch.Tensor):
        kind = ("land" if path[0] == "land" else
                "edge" if path[-1] in ("velocity", "u_e") else "cell")
        return function(kind, tree)
    return tree


class CoupledPartition(_Collective):
    """One worker owns its native atmosphere, ocean, ice, land and column memory."""
    def __init__(self, rank, peer, rows, adapter, receiver, runoff, shelf):
        self.rank, self.peer, self.rows = rank, peer, rows
        self.model = adapter.model
        self.cells, self.owned = rows["cell"].ids, rows["cell"].owned
        self.edges, self.edge_owned = rows["edge"].ids, rows["edge"].owned
        self.levels = len(self.model.column.B_interface)
        self.shelf = shelf
        self.model.transport.partition = self
        adapter.resident_atmosphere = self
        adapter.partition = self
        receiver.partition = self
        receiver.H.model.ocean.partition = self
        self.runoff_route = runoff
        receiver.land_surface.partition = self
        receiver.snow.partition = self
        receiver.snow.coupled.partition = self

    def runoff(self, amount):
        wet = self.rows["wet"]
        out = amount.new_empty(len(wet.ids))
        out[wet.owned] = self.runoff_route.route(amount[self.rows["land"].owned])
        return self.sync("wet", out)

    def any_rank(self, condition):
        local = bool(condition)
        self.peer.send(local)
        other = self.peer.recv()
        return local or other

    def any_cells(self, mask):
        return self.any_rank(mask[self.owned].any())

    def max_columns(self, values, dimensions):
        local = values[self.owned].amax(dimensions)
        self.peer.send(local.tolist())
        return torch.maximum(local, local.new_tensor(self.peer.recv()))

    def sync(self, kind, v):
        rows = self.rows[kind]
        ghosts = rows.ghosts
        shape = (len(ghosts), *v.shape[1:])
        incoming = _exchange(self.rank, self.peer, v[rows.send], prod(shape))
        v.index_copy_(0, ghosts, incoming.reshape(shape))
        return v

    def refresh_donor(self, amounts):
        self.sync("cell", amounts.reshape(len(self.cells), -1, amounts.shape[-1]))

    def advance(self, state, cloud, dt, integrator):
        def stage(s, q):
            for name in FIELDS:
                self.sync("edge" if name == "u_e" else "cell", getattr(s, name))
            self.sync("cell", q)
        return dynamics_fields(self.model, state, cloud, dt, integrator, exchange=stage)

    def sync_mixing(self, state, tke_h):
        self.sync("edge", state.u_e)
        for value in (state.temp_h, state.salt_h, state.tracer_h, tke_h):
            self.sync("cell", value)

    def sync_ocean(self, ocean):
        for k in ("u_e", "h", "temp_h", "salt_h", "tracer_h"):
            self.sync("edge" if k == "u_e" else "cell", getattr(ocean.ocean, k))
        self.sync("cell", ocean.tke_h)
        self.sync("cell", ocean.eddy_h)

    def sync_sea(self, state):
        self.sync_ocean(state.coupled.ocean)
        ice = state.coupled.ice
        for v in (ice.area, ice.volume, state.snow_mass, state.cold_content):
            self.sync("cell", v)
        self.sync("edge", ice.velocity)

    def ocean_tendency(self, native_tendency, state, dt, options):
        self.sync_sea(state)
        try:
            result = native_tendency(state, dt, **options)
            error = None
        except CarrierOutflowError as exc:
            error = str(exc)
        self.peer.send(error)
        remote = self.peer.recv()
        if error or remote:
            raise CarrierOutflowError(error or remote)
        return result

    def sync_drag(self, state):
        self.sync_ocean(state.ocean)
        self.sync("cell", state.ice.area)
        self.sync("cell", state.ice.volume)
        self.sync("edge", state.ice.velocity)

    def sync_interval(self, air, sea):
        self.sync_sea(sea)
        for k in FIELDS:
            self.sync("edge" if k == "u_e" else "cell", getattr(air.atmosphere, k))
        self.sync("cell", air.cloud_fraction)
        for name, group in (("memory", air.memory), ("surface", air.surface)):
            map_state(group, self.sync, ("air", name))
        for value in vars(sea.land).values():
            self.sync("land", value)

    def remap(self, model, initial, target):
        """Propagate owned failures across real faces and handle artificial rim failures locally."""
        s = initial.ocean
        domain = model.ocean.domain
        requested = domain.wet_cell & (target != s.h).any(-1)
        deferred = torch.zeros_like(requested)
        left, right = s.mesh.cellsOnEdge[domain.active_edge].T
        while True:
            try:
                result = model.remap_with_report(initial, torch.where(deferred[:, None], s.h, target))
                failed = torch.zeros_like(requested)
            except ThermalProjectionInfeasible as exc:
                failed = exc.columns
            if not self.any_rank(failed.any()):
                return result, deferred[self.owned]
            hold = torch.zeros_like(requested)
            hold[self.owned] = self.shelf.hold(failed[self.owned])
            self.sync("cell", hold)
            # Ghost-only failures on a truncated stencil must never defer an owner.
            rim = failed & ~self.owned
            touching = rim[left] | rim[right]
            rim[left[touching]] = True
            rim[right[touching]] = True
            additional = (hold | (rim & ~self.owned)) & requested & ~deferred
            if not self.any_rank(additional.any()):
                raise ThermalProjectionInfeasible("partitioned ALE made no progress", failed)
            deferred |= additional
