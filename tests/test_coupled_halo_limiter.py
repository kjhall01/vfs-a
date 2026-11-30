"""Exercise the atmospheric Euler stencil at a geographic worker boundary."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import multiprocessing as mp

import pytest
import torch

pytest.importorskip("pyam21")
from test_coupled_campaign import config, source
from workflows.coupled import campaign as c
from workflows.coupled.partition_routes import SharedRows
from workflows.coupled.resident import CoupledPartition, coupled_patches
from workflows.pyam21.resident import FIELDS


@torch.no_grad()
def test_two_ring_moisture_front_with_donor_substeps(config, source):
    cfg = replace(config, cells=384, halo=2, atmosphere_vertical_momentum="upwind")
    adapter, _, receiver, _ = c.build(cfg, source, None, island=True, smoke_no_radiation=True)
    mesh = adapter.model.mesh
    parts, owner = coupled_patches(adapter, receiver.land_surface, 2, halo=cfg.halo)
    # Place a closed three-edge mass circulation across the ownership seam.
    # A divergent high-Courant wind would test an invalid endpoint carrier.
    triangles = mesh.cellsOnVertex
    cross = owner[triangles].amin(1) != owner[triangles].amax(1)
    triangle = triangles[cross][0]
    face = mesh.cellsOnEdge
    dt = 86400
    transport = 2 * mesh.cell_area[triangle].max() / dt
    wind = mesh.dv_edge.new_zeros(mesh.nEdges)
    for left, right in zip(triangle, triangle.roll(-1)):
        forward = (face[:, 0] == left) & (face[:, 1] == right)
        reverse = (face[:, 1] == left) & (face[:, 0] == right)
        wind[forward] = transport / mesh.dv_edge[forward]
        wind[reverse] = -transport / mesh.dv_edge[reverse]
    vapor = mesh.cell_area.new_full((mesh.nCells, 1), 1e-6)
    vapor[owner == 1] = 0.018
    initial = adapter.model.state_from_fields(temperature=280., surface_pressure=1e5,
                                               normal_wind=wind[:, None], vapor=vapor)
    expected, ref = adapter.model.transport.euler_with_info(initial, dt)
    levels = cfg.atmosphere_levels + 1

    def horizontal_beta(info, edges):
        return info["beta"][:edges * levels].reshape(edges, levels)

    seam = owner[face[:, 0]] != owner[face[:, 1]]
    assert ref["substeps"] >= 2
    assert (horizontal_beta(ref, mesh.nEdges)[seam] < 1).any()

    exchange = SharedRows(mp.get_context("spawn"), len(parts), mesh.nCells * levels * 4)
    counts = dict(cell=mesh.nCells, edge=mesh.nEdges)
    local = []
    for rank, (patch, rows) in enumerate(parts):
        # Build the production patch model with the same topography as the serial model.
        cells, edges = rows["cell"].ids, rows["edge"].ids
        geo = dict(land=receiver.land_surface.land[cells].numpy(), height_m=c.island_height(mesh)[cells].numpy(),
                   depth_m=receiver.H.model.ocean.domain.depth[cells, 0].numpy())
        a, _, r, _ = c.build(replace(cfg, cells=patch.nCells), source, None, mesh=patch, geography=geo, smoke_no_radiation=True)
        CoupledPartition(rank, exchange, rows, counts, a, r, None, None)
        state = replace(initial, mesh=patch, column=a.model.column, u_e=initial.u_e[edges],
                        ps=initial.ps[cells], entropy_content=initial.entropy_content[cells],
                        water_content=initial.water_content[cells])
        local.append((a, state, rows))

    @torch.no_grad()
    def step(item):
        a, state, rows = item
        try:
            end, info = a.model.transport.euler_with_info(state, dt)
        except Exception:
            exchange.barrier.abort()
            raise
        assert info["substeps"] == ref["substeps"]
        edge = rows["edge"]
        torch.testing.assert_close(horizontal_beta(info, len(edge.ids))[edge.owned],
                                   horizontal_beta(ref, mesh.nEdges)[edge.ids[edge.owned]], rtol=0, atol=0)
        for key in FIELDS:
            row = rows["edge" if key == "u_e" else "cell"]
            torch.testing.assert_close(getattr(end, key)[row.owned], getattr(expected, key)[row.ids[row.owned]],
                                       rtol=2e-12, atol=1e-12)

    with ThreadPoolExecutor(max_workers=len(parts)) as pool:
        list(pool.map(step, local))
