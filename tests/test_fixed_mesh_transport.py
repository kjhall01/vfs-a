from types import SimpleNamespace

import pytest
import torch

from vfs.atmosphere.bounded_transport import divergence
from vfs.atmosphere.fixed_mesh_transport import FixedMeshTransport


@pytest.mark.parametrize("levels, channels", [(2, 2), (5, 4)])
def test_ordered_gather_matches_both_scatter_passes(levels, channels):
    # Asymmetric endpoint counts exercise padded slots and both vertical boundaries.
    cells = torch.tensor([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3]])
    mesh = SimpleNamespace(cellsOnEdge=cells, nEdges=len(cells), nCells=4)
    reducer = FixedMeshTransport(mesh, backend="eager")
    node = torch.arange(4 * levels).reshape(4, levels)
    left = torch.cat((node[cells[:, 0]].flatten(), node[:, :-1].flatten()))
    right = torch.cat((node[cells[:, 1]].flatten(), node[:, 1:].flatten()))
    gen = torch.Generator().manual_seed(91)
    flux = torch.randn(len(left), channels, dtype=torch.float64, generator=gen)
    incoming = divergence(left, right, flux, node.numel())
    demand = torch.zeros_like(incoming).index_add(0, left, flux.clamp_min(0))
    demand = demand.index_add(0, right, (-flux).clamp_min(0))
    assert torch.equal(reducer.reduce(flux, outgoing=False), incoming)
    assert torch.equal(reducer.reduce(flux, outgoing=True), demand)
