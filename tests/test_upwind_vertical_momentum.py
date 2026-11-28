"""First-order vertical momentum transport and its Hamiltonian work budget."""

from dataclasses import replace

import pytest
import torch

from test_model_api import init, model
from vfs import BoundedSSPRK3, MoistAtmosphere


def test_donor_flux_at_every_interface_and_local_heat(model):
    s = init(model, normal_wind=model.mesh.cell_area.new_tensor([20., -5., 8., 10.]))
    dyn, mesh = model.dynamics, model.mesh
    metric = dyn.kernel.metric_action(s, torch.ones_like(s.u_e), s.column.interface_pressure(s.ps).diff())
    gradient = dyn.energy_gradients(s).entropy_content
    # Independent signed donor flux, with simultaneous upward, zero and downward flow.
    for direction in (1, -1):
        mu = s.ps * 0 + s.ps.new_tensor([0., 0.2, 0., -0.3, 0.]) * direction
        F = (mesh.dc_edge * mesh.dv_edge)[:, None] * mesh.cell_to_edge(mu[:, 1:-1]) / dyn.kernel.gravity
        above, below = s.u_e[:, :-1], s.u_e[:, 1:]
        donor = torch.where(F >= 0, above, below)
        extra = F * (donor - 0.5 * (above + below))
        du, ds, heat = model.transport._upwind_momentum(s, mu, metric, gradient)
        impulse = du * metric
        # The zero-flux interface is a cancellation of large opposing impulses.
        roundoff = 8 * torch.finfo(impulse.dtype).eps * extra.abs().max().item()
        torch.testing.assert_close(impulse.cumsum(1)[:, :-1], -extra, atol=roundoff, rtol=0)
        torch.testing.assert_close(impulse.sum(1), torch.zeros_like(impulse[:, 0]),
                                   atol=roundoff, rtol=0)
        torch.testing.assert_close(heat, 0.5 * F.abs() * (above - below).square())
        assert (ds >= 0).all() and torch.count_nonzero(ds[:, [0, -1]]) == 0
        expected = torch.zeros_like(ds[:, 1:-1])
        for side in mesh.cellsOnEdge.T:
            expected.index_add_(0, side, 0.5 * heat)
        torch.testing.assert_close((gradient * ds)[:, 1:-1], expected)


@pytest.mark.parametrize("sheared", [False, True])
def test_upwind_stage_closes_against_hamiltonian_gradient(model, sheared):
    profile = [24., -6., 1., 12.] if sheared else [8.] * 4
    u = model.mesh.edge_xyz[:, :1] * model.mesh.cell_area.new_tensor(profile)
    s = init(model, normal_wind=u)
    s = replace(s, u_e=s.u_e.detach().requires_grad_(),
                entropy_content=s.entropy_content.detach().requires_grad_())
    upwind = MoistAtmosphere(model.mesh, model.column, stepper=BoundedSSPRK3(vertical_momentum="upwind"))
    old, old_info = model.transport.evaluate(s, 10.)
    new, new_info = upwind.transport.evaluate(s, 10.)
    assert torch.equal(old.ps, new.ps) and torch.equal(old.water_content, new.water_content)
    assert torch.equal(old_info["amounts"], new_info["amounts"])
    heat = new_info["vertical_momentum_heat_W"].sum()
    if not sheared:
        assert heat == 0
        assert torch.equal(old.u_e, new.u_e) and torch.equal(old.entropy_content, new.entropy_content)
        return
    assert heat > 0
    H = model.dynamics.boundary_total_energy(s)
    Hu, Hs = torch.autograd.grad(H, (s.u_e, s.entropy_content))
    torch.testing.assert_close((Hu * (new.u_e - old.u_e)).sum(), -heat, atol=0, rtol=2e-10)
    torch.testing.assert_close((Hs * (new.entropy_content - old.entropy_content)).sum(), heat, atol=0, rtol=2e-10)


def test_invalid_vertical_momentum_rejected(model):
    with pytest.raises(ValueError, match="vertical_momentum"):
        MoistAtmosphere(model.mesh, model.column, stepper=BoundedSSPRK3(vertical_momentum="invalid"))
