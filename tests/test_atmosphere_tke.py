"""Finite-work and independent state checks for the experimental CP closure."""
# ruff: noqa: F401, F811 -- fixtures imported from adjacent workflow tests

from dataclasses import replace

import pytest
import torch
from test_model_api import init, model

from vfs.atmosphere.moist_cp import interface_pressure_mass
from vfs.atmosphere.tke import AtmosphericTKE


def energy(model, s, k):
    area = model.mesh.cell_area
    return (model.dynamics.boundary_total_energy(s) + (area[:, None] * k).sum()) / area.sum()


def test_shear_returns_tke_and_heat_with_no_water_exchange(model):
    wind = model.mesh.edge_xyz[:, :1] * torch.tensor([0.0, 45.0, -30.0, 30.0])
    # Constant entropy and composition isolate shear in a neutral column.
    s = init(model, normal_wind=wind)
    dm = interface_pressure_mass(s.column.interface_pressure(s.ps).diff())
    s = replace(s, entropy_content=dm * 200.0)
    k = torch.zeros_like(s.entropy_content)
    cloud = torch.ones_like(k)
    blocked = torch.ones_like(k[:, :-1])
    y, e, cover, r = AtmosphericTKE().apply(model, s, k, cloud, 2400, diff_t=blocked)
    assert torch.equal(cover, cloud) and torch.equal(y.water_content, s.water_content)
    assert (e >= 0).all() and e.max() > 0 and r["heat"].sum() > 0
    assert torch.count_nonzero(r["buoyancy_work"]) == 0
    torch.testing.assert_close(e + r["heat"], r["shear"], rtol=1e-11, atol=1e-11)
    m = model.dynamics.kernel.metric_action(
        s, torch.ones_like(s.u_e), s.column.interface_pressure(s.ps).diff()
    )
    torch.testing.assert_close(
        (m * (s.u_e - y.u_e)).sum(-1) / m.sum(-1), s.ps.new_zeros(s.u_e.size(0)), rtol=0, atol=2e-14
    )
    torch.testing.assert_close(energy(model, y, e), energy(model, s, k), atol=2e-6, rtol=0)


def test_pair_mixing_and_finite_moist_energy(model):
    ref = model.mesh.cell_area
    s = init(
        model,
        temperature=ref.new_tensor([170.0, 320.0, 160.0, 350.0, 280.0]),
        vapor=ref.new_tensor([1e-5, 2.0e-5, 0.002, 0.003, 0.015]),
        liquid=ref.new_tensor([0.0, 0.0, 0.002, 0.003, 0.0]),
    )
    k = torch.zeros_like(s.entropy_content)
    cloud = torch.arange(5, device=k.device).to(k)[None].expand_as(k) / 4
    y, e, cover, r = AtmosphericTKE().apply(model, s, k, cloud, 2400)
    assert (e >= 0).all() and e.max() > 0 and r["buoyancy_work"].min() < 0
    assert (cover >= 0).all() and (cover <= 1).all() and not torch.equal(cover, cloud)
    assert torch.equal(y.ps, s.ps) and torch.equal(y.u_e, s.u_e)
    assert (y.water_content[..., 0] > 0).all() and (y.water_content >= 0).all()
    assert (y.entropy_content.sum(-1) >= s.entropy_content.sum(-1)).all()
    mass = interface_pressure_mass(s.column.interface_pressure(s.ps).diff())
    torch.testing.assert_close((mass * cover).sum(1), (mass * cloud).sum(1))
    torch.testing.assert_close(y.water_content.sum(1), s.water_content.sum(1))
    torch.testing.assert_close(energy(model, y, e), energy(model, s, k), atol=2e-6, rtol=0)
    assert r["tke_residual"].abs().max() < 1.0e-7


def test_stable_rest_does_not_create_energy_or_floor(model):
    s = init(model)
    k = torch.zeros_like(s.entropy_content)
    closure = AtmosphericTKE()
    y, e, _, r = closure.apply(model, s, k, k, 600)
    assert torch.equal(y.entropy_content, s.entropy_content)
    assert torch.count_nonzero(e) == 0
    assert r["shear"].count_nonzero() == 0
    with pytest.raises(ValueError, match="nonnegative"):
        closure.apply(model, s, k - 1, k, 60)


def test_limited_upwind_only_returns_local_heat(model):
    from vfs import BoundedSSPRK3, MoistAtmosphere

    ref = model.mesh.cell_area
    s = init(
        model,
        temperature=ref.new_tensor([200.0, 271.0, 235.0, 296.0, 282.0]),
        normal_wind=model.mesh.edge_xyz[:, :1] * ref.new_tensor([24.0, -6.0, 1.0, 12.0]),
    )
    before, ledger = model.transport.evaluate(s, 10.0)
    new = MoistAtmosphere(
        model.mesh, model.column, stepper=BoundedSSPRK3(vertical_entropy="local_upwind")
    )
    rhs, info = new.transport.evaluate(s, 10.0)
    assert torch.equal(rhs.u_e, before.u_e)
    assert torch.equal(info["amounts"], ledger["amounts"])
    heat = info["vertical_entropy_heat_W"]
    assert (heat >= 0).all() and (heat > 0).any()
    assert torch.equal(info["vertical_entropy_work_W"], -heat)
    assert (model.dynamics.boundary_energy_rate(s, rhs) / ref.sum()).abs() < 1.0e-10


def test_tke_positive_work_is_locally_limited(model):
    ref = model.mesh.cell_area
    s = init(model, temperature=ref.new_tensor([210.0, 220.0, 235.0, 255.0, 280.0]))
    k = torch.full_like(s.entropy_content, 0.01)
    # Permit only the lowest scalar pair. The other levels cannot pay for it.
    mask = torch.ones_like(s.u_e[: k.shape[0]])
    mask[:, -1] = 0.0
    y, e, _, r = AtmosphericTKE(substeps=1).apply(
        model, s, k, torch.zeros_like(k), 2400.0, diff_t=mask
    )
    assert (r["limited"][:, -1] > 0).any()
    assert torch.count_nonzero(r["buoyancy_work"][:, :-2]) == 0
    assert (r["buoyancy_work"].sum(-1) <= k[:, -2:].sum(-1)).all()
    assert (e >= 0).all()
    torch.testing.assert_close(energy(model, y, e), energy(model, s, k), rtol=0, atol=2e-6)
