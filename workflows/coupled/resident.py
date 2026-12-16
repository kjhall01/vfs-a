"""Experimental CPU replay of a coupled coastal restart on resident CPU subdomains."""
from dataclasses import dataclass
from functools import cached_property

import torch

from vfs.ocean.transport import CarrierOutflowError
from vfs.ocean.stratified.remap import ThermalProjectionInfeasible
from workflows.pyam21.dynamics import dynamics_fields
from workflows.pyam21.resident import _ids, _patch, DEFAULT_HALO_RINGS, FIELDS


@dataclass
class Rows:
    """Global IDs in local order, with send and receive rows in wire order."""
    ids: torch.Tensor
    owned: torch.Tensor
    send: torch.Tensor

    @cached_property
    def ghosts(self):
        return _ids(~self.owned)

    @cached_property
    def send_ids(self):
        return self.ids[self.send]

    @cached_property
    def ghost_ids(self):
        return self.ids[self.ghosts]


def coupled_patches(adapter, catchment, workers, *, halo=DEFAULT_HALO_RINGS):
    return surface_patches(adapter.mapping.wind, catchment.land, workers, halo=halo)


def surface_patches(wind, land, workers, *, halo):
    """Cut a native mesh, preserving the full-grid edge and wind reconstructions."""
    mesh = wind.mesh
    if workers not in (2, 4, 8) or workers > mesh.nCells:
        raise ValueError("choose 2, 4, or 8 workers, with at least one cell per worker")
    # Bisect by latitude, then along perpendicular equatorial axes.
    groups = [torch.arange(mesh.nCells)]
    for axis in (2, 0, 1)[:workers.bit_length() - 1]:
        halves = []
        for group in groups:
            ordered = group[mesh.cell_xyz[group, axis].argsort(stable=True)]
            midpoint = len(ordered) // 2
            halves.extend((ordered[:midpoint], ordered[midpoint:]))
        groups = halves
    owners = torch.empty(mesh.nCells, dtype=torch.long)
    for rank, group in enumerate(groups):
        owners[group] = rank
    patches = []
    layouts = []
    for rank in range(workers):
        patch, cells, edges, co, eo = _patch(mesh, owners == rank, owners[mesh.cellsOnEdge[:, 0]] == rank, halo=halo, alignment=32)
        # Preserve the full-grid reconstructions, even at the artificial outer rim.
        # Missing contributors have zero weights, never a spurious edge-zero impulse.
        for key in ("cell_xyz", "cell_rec_basis1", "cell_rec_basis2", "cell_rec_w1",
                    "cell_rec_w2", "cell_edge_area", "nEdgesOnCell"):
            setattr(patch, key, getattr(mesh, key)[cells])
        patch.cell_edge_area_masked = patch.cell_edge_area * patch.valid_edges_on_cell
        patch.patch_wind_coefficients = wind.coefficients[cells] * patch.valid_edges_on_cell[..., None]
        for key in ("edge_normal", "edge_xyz", "edge_tangent"):
            setattr(patch, key, getattr(mesh, key)[edges])
        patch.radius, patch.maxEdges = mesh.radius, mesh.maxEdges
        patch.vertex_xyz = mesh.vertex_xyz[torch.unique(mesh.verticesOnEdge[edges])]
        ei = torch.full((mesh.nEdges,), -1, dtype=torch.long)
        ei[edges] = torch.arange(len(edges))
        st = ei[mesh.safe_tan_stencil[edges]]
        patch.safe_tan_stencil = st.clamp_min(0)
        patch.tan_weights_masked = mesh.tan_weights_masked[edges] * (st >= 0)
        land_rows = (land.long().cumsum(0) - 1)[cells[land[cells]]]
        wet_rows = ((~land).long().cumsum(0) - 1)[cells[~land[cells]]]
        layouts.append(dict(cell=(cells, co), edge=(edges, eo),
                            land=(land_rows, co[land[cells]]), wet=(wet_rows, co[~land[cells]])))
        patches.append(patch)
    needed = {}
    for key in layouts[0]:
        ghosts = []
        for layout in layouts:
            ids, owned = layout[key]
            ghosts.append(ids[~owned])
        needed[key] = torch.cat(ghosts).unique()
    parts = []
    for patch, layout in zip(patches, layouts):
        rows = {key: Rows(ids, owned, _ids(owned & torch.isin(ids, needed[key])))
                for key, (ids, owned) in layout.items()}
        parts.append((patch, rows))
    return parts, owners


def map_state(tree, function, path=(), *, target=None):
    """Map each tensor by native staggering, optionally into a matching tree."""
    if isinstance(tree, dict):
        return {k: map_state(v, function, path + (k,), target=None if target is None else target[k])
                for k, v in tree.items()}
    if isinstance(tree, torch.Tensor):
        kind = ("land" if path[0] == "land" else
                "edge" if path[-1] in ("velocity", "u_e") else "cell")
        return function(kind, tree) if target is None else function(kind, tree, target)
    return tree


class CoupledPartition:
    """One worker owns its native atmosphere, ocean, ice, land and column memory."""
    def __init__(self, rank, exchange, rows, counts, adapter, receiver, runoff, shelf):
        self.rank, self.exchange, self.rows, self.counts = rank, exchange, rows, counts
        self.cells, self.owned = rows["cell"].ids, rows["cell"].owned
        self.edges, self.edge_owned = rows["edge"].ids, rows["edge"].owned
        self.shelf = shelf
        if adapter is not None:
            self.model = adapter.model
            self.levels = len(self.model.column.B_interface)
            self.model.transport.partition = self
            adapter.resident_atmosphere = self
            adapter.partition = self
            receiver.land_surface.partition = self
        receiver.partition = self
        receiver.H.model.ocean.partition = self
        self.runoff_route = runoff
        receiver.snow.partition = self
        receiver.snow.coupled.partition = self

    def runoff(self, amount):
        wet = self.rows["wet"]
        out = amount.new_empty(len(wet.ids))
        out[wet.owned] = self.runoff_route.route(amount[self.rows["land"].owned], self.exchange)
        return self.sync("wet", out)

    def any_rank(self, condition):
        return bool(self.exchange.maximum(self.rank, torch.as_tensor(condition, dtype=torch.bool)))

    def any_cells(self, mask):
        return self.any_rank(mask[self.owned].any())

    def all_owned(self, values):
        local = values.reshape(len(self.owned), -1)[self.owned].all()
        return not self.any_rank(not bool(local))

    def max_owned(self, values):
        local = values.reshape(len(self.owned), -1)[self.owned].max()
        return float(self.exchange.maximum(self.rank, local))

    def any_limited(self, beta):
        levels = self.levels
        horizontal, vertical = beta.split((len(self.edges) * levels, len(self.cells) * (levels - 1)))
        return self.any_rank((horizontal.reshape(-1, levels)[self.edge_owned] < 1).any()
                             | (vertical.reshape(-1, levels - 1)[self.owned] < 1).any())

    def max_columns(self, values, dimensions):
        return self.exchange.maximum(self.rank, values[self.owned].amax(dimensions))

    def sync(self, kind, v):
        rows = self.rows[kind]
        incoming = self.exchange.select(v[rows.send], rows.send_ids, rows.ghost_ids, self.counts[kind])
        v.index_copy_(0, rows.ghosts, incoming)
        return v

    def refresh_donor(self, amounts):
        self.sync("cell", amounts.reshape(len(self.cells), -1, amounts.shape[-1]))

    def advance(self, state, cloud, dt, integrator, *, tke=None):
        def stage(s, q):
            for name in FIELDS:
                self.sync("edge" if name == "u_e" else "cell", getattr(s, name))
            self.sync("cell", q)
        return dynamics_fields(self.model, state, cloud, dt, integrator, exchange=stage, tke=tke)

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
        if self.any_rank(error is not None):
            raise CarrierOutflowError(error or "carrier outflow on another partition")
        return result

    def sync_drag_velocities(self, state):
        # The tangent reconstruction reads neighboring edge slips. Exchange both
        # surface velocities together, leaving all interior ocean levels local.
        rows = self.rows["edge"]
        water = state.ocean.ocean.u_e[:, :1]
        ice = state.ice.velocity
        outgoing = torch.cat((water[rows.send], ice[rows.send]), dim=1)
        incoming = self.exchange.select(outgoing, rows.send_ids, rows.ghost_ids, self.counts["edge"])
        water.index_copy_(0, rows.ghosts, incoming[:, :1])
        ice.index_copy_(0, rows.ghosts, incoming[:, 1:])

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
        if air.tke_energy is not None:
            self.sync("cell", air.tke_energy)
        for name, group in (("memory", air.memory), ("surface", air.surface), ("radiation", air.radiation)):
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
            hold[self.owned] = self.shelf.hold(failed[self.owned], self.exchange)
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
