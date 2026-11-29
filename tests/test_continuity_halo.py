import pytest
import torch

from vfs.atmosphere.continuity_halo import ContinuityHalo
from vfs.geometry.mesh import VoronoiMesh


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_two_rank_mass_continuity(dtype):
    mesh = VoronoiMesh(n_cells=65, lloyd_iters=0).to(dtype=dtype)
    levels = 5
    gen = torch.Generator().manual_seed(16)
    # An odd cell count and odd thread count exercise both uneven splits.
    pool = ContinuityHalo(mesh, levels, threads=3)
    try:
        south = torch.isin(mesh.cellsOnEdge, pool.parts[0].cells)
        crossing = south[:, 0] != south[:, 1]
        assert crossing.any()
        assert sum(p.peer_edges.numel() for p in pool.parts) == int(crossing.sum())
        outputs = []
        for _ in range(2):
            dp = torch.rand((mesh.nCells, levels), generator=gen, dtype=dtype)
            u = torch.randn((mesh.nEdges, levels), generator=gen, dtype=dtype)
            de = mesh.cell_to_edge(dp)
            flux = u * de
            outputs.append((pool(dp, u), (de, flux, mesh.div(flux))))
        # Delayed comparison also checks that later stages cannot overwrite returned fields.
        for actual, expected in outputs:
            for x, y in zip(actual, expected):
                assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))
        with pytest.raises(ValueError, match="forward"):
            pool(dp.requires_grad_(), u)
    finally:
        pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        pool(dp.detach(), u)
