"""Independent geometry, quadrature, and discrete virtual work checks."""
import pytest
import torch

from vfs import VoronoiMesh
from vfs.geometry.exchange_grid import ExchangeGrid
from workflows.momentum import KineticWindMap


def mesh(n):
    return VoronoiMesh(n, lloyd_iters=0, verbose=False, rotation_scheme="compatible")


@pytest.mark.parametrize("sizes", [(17, 71), (71, 17), (32, 128)])
def test_intersection_area_and_adjoint(sizes):
    a, b = map(mesh, sizes)
    g = ExchangeGrid(a, b)
    assert (g.area > 0).all()
    assert len(set(zip(g.i.tolist(), g.j.tolist()))) == len(g.i)
    for weight, index, n in ((g.air_weight, g.i, a.nCells), (g.surface_weight, g.j, b.nCells)):
        ones = weight.new_ones(n)
        torch.testing.assert_close(torch.zeros_like(ones).index_add(0, index, weight),
                                   ones, rtol=3.e-13, atol=0.)
    # On the whole sphere, both coarsening and refinement integrate any
    # spatially varying scalar, and they form a weighted adjoint pair.
    x, y = a.cell_xyz[:, 0].square(), b.cell_xyz[:, 1].square()
    left = (a.cell_area * x * g.air_mean(y[g.j])).sum()
    right = (b.cell_area * y * g.surface_mean(x[g.i])).sum()
    torch.testing.assert_close(left, right, rtol=3.e-15, atol=0.)
    with pytest.raises(ValueError, match="intersection"):
        g.air_mean(x)


def test_rotated_equal_size_mesh_and_identity():
    a = mesh(64)
    xyz = a.cell_xyz.roll(1, -1).numpy()
    b = VoronoiMesh(64, generator_xyz=xyz, lloyd_iters=0, verbose=False)
    g = ExchangeGrid(a, b)
    assert not g.identity and len(g.area) > 64
    for surface in (a, mesh(64)):
        same = ExchangeGrid(a, surface)
        assert same.identity
        assert torch.equal(same.area, a.cell_area)
        assert torch.equal(same.surface_mean(a.cell_xyz), a.cell_xyz)
        assert torch.equal(same.to_air(a.cell_xyz), a.cell_xyz)
    with pytest.raises(ValueError, match="float64"):
        ExchangeGrid(a, b.float())


def test_native_edge_work_and_backward():
    g = ExchangeGrid(mesh(39), mesh(147))
    a, b = g.air, g.surface
    wa, wb = KineticWindMap(a), KineticWindMap(b)
    generator = torch.Generator().manual_seed(64)
    def draw(n):
        return torch.randn(n, 1, generator=generator, dtype=torch.float64, requires_grad=True)
    u, v = draw(a.nEdges), draw(b.nEdges)
    tangent = torch.linalg.cross(a.cell_xyz[g.i], b.cell_xyz[g.j])
    stress = tangent * draw(len(g.area))
    returned = g.to_air(g.to_surface(stress))
    torch.testing.assert_close(returned, stress, rtol=0., atol=5.e-16)
    relative = wa.vector(u)[g.i, 0] - g.to_air(wb.vector(v)[g.j, 0])
    work = (g.area[:, None] * stress * relative).sum()
    # Differentiate independently of the explicit forward impulse code.
    du, dv = torch.autograd.grad(work, (u, v))
    ja = wa.transpose((a.cell_area[:, None] * g.air_mean(stress))[:, None])
    jb = wb.transpose((-b.cell_area[:, None] * g.surface_mean(g.to_surface(stress)))[:, None])
    torch.testing.assert_close(ja, du, rtol=1.e-12, atol=1.e-15 * ja.abs().max().item())
    torch.testing.assert_close(jb, dv, rtol=1.e-12, atol=1.e-15 * jb.abs().max().item())
    torch.testing.assert_close((u * ja).sum() + (v * jb).sum(), work, rtol=1.e-13, atol=0.)
