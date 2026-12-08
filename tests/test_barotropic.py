"""External pressure work, stability and time centering on the native C-grid."""
import torch

from vfs.geometry.mesh import VoronoiMesh
from vfs.ocean.barotropic import subcycle


def test_closed_basin_wave_and_discrete_work():
    m = VoronoiMesh(48, lloyd_iters=0, verbose=False)
    gravity = 9.81
    left, right = m.cellsOnEdge.T
    # Vary depth and isolate one land cell, including every incident face.
    bed = 3200. + 1000. * m.cell_xyz[:, 0]
    bed[0] = 0.
    depth = torch.minimum(bed[left], bed[right])[:, None]
    eta = m.cell_xyz[:, 1:2] ** 3
    q = 0.04 * depth * m.edge_xyz[:, 2:3]
    forcing = torch.zeros_like(q)
    area = m.cell_area[:, None]
    edge_area = (m.dc_edge * m.dv_edge)[:, None]
    inv_depth = torch.where(depth > 0, 1. / depth, 0.)
    step = 1800.

    def shadow_energy(z, v):
        potential = (area * gravity * z.square()).sum()
        kinetic = (edge_area * inv_depth * v.square()).sum()
        correction = (edge_area * depth * (gravity * m.grad(z)).square()).sum()
        return 0.5 * (potential + kinetic - step ** 2 * correction / 4.)

    def rms(x):
        return x.square().mean().sqrt()

    initial = shadow_energy(eta, q)
    out = subcycle(m, eta, q, depth, forcing, gravity, step * 48, step)
    torch.testing.assert_close(shadow_energy(out.eta, out.transport), initial, atol=0., rtol=2e-13)
    assert ((area * (out.eta - eta)).sum().abs() < 2e-14 * (area * eta.abs()).sum())
    assert out.transport[depth == 0].count_nonzero() == 0
    assert out.eta[0] == eta[0]

    # Independently refine the substep while holding the elapsed time fixed.
    sol = [subcycle(m, eta, q, depth, forcing, gravity, step * 8, step / k) for k in (1, 2, 32)]
    assert rms(sol[0].eta - sol[2].eta) > 3.8 * rms(sol[1].eta - sol[2].eta)

    # Oversized requested substeps still resolve the fast mode. Time-mean
    # pressure and transport recover both endpoints including imposed forcing.
    forcing = 1e-6 * q
    dt = 86400.
    auto = subcycle(m, eta, q, depth, forcing, gravity, dt, dt)
    torch.testing.assert_close(auto.eta, eta - dt * m.div(auto.mean_transport))
    torch.testing.assert_close(auto.transport, q + dt * (forcing - gravity * depth * m.grad(auto.mean_eta)))
    assert auto.eta.abs().max() < 4 * eta.abs().max()
