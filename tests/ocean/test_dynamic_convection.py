"""Scalar convection in the Roquet TKE closure."""
from dataclasses import replace

import pytest
import torch

from vfs import VoronoiMesh
from vfs.ocean import OceanColumn, OceanDomain
from vfs.ocean.stratified import TKEState
from vfs.ocean.temperature.roquet import RoquetMixing, RoquetOcean, _convective_length


@pytest.fixture
def model():
    torch.set_default_dtype(torch.float64)
    mesh = VoronoiMesh(n_cells=16, lloyd_iters=0, verbose=False)
    column = OceanColumn(4, total_depth=100.)
    return RoquetOcean(mesh, column, closure=RoquetMixing(2., dynamic_convection=True, substeps=2))


def column_state(m, profile, *, seed=0., h=None):
    if h is None:
        h = m.ocean.mesh.cell_area.new_full((m.ocean.mesh.nCells, 4), 25.)
    tracer = h.new_tensor([1., 2., 3., 4.]).expand_as(h)
    return m.state(
        h=h, u_e=h.new_zeros(m.ocean.mesh.nEdges, 4),
        conservative_temperature=h.new_tensor(profile).expand_as(h),
        absolute_salinity=(35. - .01 * tracer), tracer=tracer[..., None], tke=seed,
    )


def test_bounding_faces_and_partial_bottom():
    # Two unstable runs separated at 40 m, then a dry padded slot.
    depth = torch.tensor([[10., 40., 70., 90., 90.]], dtype=torch.float64)
    unstable = torch.tensor([[True, False, True, False]])
    torch.testing.assert_close(_convective_length(depth, unstable, 20.), depth.new_tensor([[3., 0., 4.8, 0.]]))
    # An uninterrupted run reaches the surface and bottom. The cap applies
    # only to the interior where the available geometric length exceeds it.
    unstable[:, 1] = True
    expected = depth.new_tensor([[.4 * 10 * 80 / 90, 7., .4 * 70 * 20 / 90, 0.]])
    torch.testing.assert_close(_convective_length(depth, unstable, 7.), expected)


def test_common_pressure_and_salinity_drive(model):
    # A 1 m sea-level displacement puts the first face at -25 m.
    h = model.ocean.mesh.cell_area.new_tensor([26., 25., 25., 25.]).expand(model.ocean.mesh.nCells, -1)
    s = column_state(model, [1., 2., 2., 2.], h=h).ocean
    t = s.temperature()
    salt = h.new_tensor([35., 35., 34.9, 34.9]).expand_as(h)
    spacing = .5 * (h[:, :-1] + h[:, 1:])
    k = model.closure._convective_diffusivity(model.ocean, s, t, salt, spacing)
    eos = model.config
    drho = h.new_tensor([eos.t + 3 * eos.tt + 25 * eos.tz, -.1 * eos.s, 0.])
    length = h.new_tensor([.4 * 26 * 50 / 76, .4 * 51 * 25 / 76, 0.])
    expected = .1 * length.square() * (-s.column.gravity * drho / (s.column.rho0 * spacing)).sqrt()
    torch.testing.assert_close(k, expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("funding", ["split", "column", "local"])
def test_convection_starts_from_rest_and_accounts_for_work(model, funding):
    closure = replace(model.closure, funding=funding)
    start = column_state(model, [1., 2., 3., 4.])
    s = start.ocean
    end, k, report = closure.apply(model.ocean, s, start.tke_h, 1200.)
    assert (end.temperature()[:, 0] > s.temperature()[:, 0]).all()
    assert (end.salinity()[:, 0] < s.salinity()[:, 0]).all()
    assert (end.tracer_h[:, 0] > s.tracer_h[:, 0]).all()
    assert torch.equal(end.u_e, s.u_e) and torch.equal(end.h, s.h)
    assert (k >= 0).all() and (k.sum(1) > 0).all()
    assert (report.buoyancy_layer_work.sum(1) < 0).all()
    assert report.budget_error <= 1 and (report.entropy_change >= 0).all()
    for name in ("salt_h", "tracer_h"):
        torch.testing.assert_close(getattr(end, name).sum(1), getattr(s, name).sum(1),
                                   rtol=2e-15, atol=0.)
    mass = (model.energy.mass_area(s) * s.h).sum()
    change = model.total_energy(TKEState(end, k)) - model.total_energy(start)
    assert abs(change / mass) < 1e-8


@pytest.mark.parametrize("profile,scalars", [([12., 9., 6., 3.], True), ([1., 2., 3., 4.], False)])
def test_stable_or_scalars_disabled_is_unchanged(model, profile, scalars):
    state = column_state(model, profile, seed=1.e-4)
    control = RoquetMixing(2., mix_scalars=scalars)
    assert not control.dynamic_convection
    args = model.ocean, state.ocean, state.tke_h, 1200.
    a, ka, _ = control.apply(*args)
    b, kb, _ = replace(control, dynamic_convection=True).apply(*args)
    for name in ("temp_h", "salt_h", "tracer_h", "h", "u_e"):
        assert torch.equal(getattr(a, name), getattr(b, name))
    assert torch.equal(ka, kb)


def test_land_and_inactive_layers(model):
    mesh = model.ocean.mesh
    wet = torch.arange(mesh.nCells) != 0
    depths = mesh.cell_area.new_full((mesh.nCells,), 100.)
    depths[1] = 45.
    column = OceanColumn(4, total_depth=depths, rest_thickness=depths.new_full((4,), 25.),
                         partial_cells=True)
    m = RoquetOcean(mesh, column, domain=OceanDomain(mesh, wet, depth=depths), closure=model.closure)
    s = column_state(m, [1., 2., 3., 4.], h=column.layer_reference).ocean
    spacing = .5 * (s.h[:, :-1] + s.h[:, 1:])
    k = m.closure._convective_diffusivity(m.ocean, s, s.temperature(), s.salinity(), spacing)
    assert torch.isfinite(k).all() and k[0].count_nonzero() == 0
    assert k[1, 0] > 0 and k[1, 1:].count_nonzero() == 0
    assert (k[2:] > 0).all()


def test_gradient_in_mixed_stability_column(model):
    state = column_state(model, [2., 3., 1., 2.])
    s = state.ocean
    temp = s.temp_h.clone().requires_grad_()
    s = s.with_tensors(s.u_e, s.h, temp, s.salt_h, s.tracer_h)
    out, k, _ = model.closure.apply(model.ocean, s, state.tke_h, 60.)
    grad, = torch.autograd.grad(out.temp_h[:, 0].sum() + k.sum(), temp)
    assert torch.isfinite(grad).all() and grad[:, 1].abs().max() > 0


@pytest.mark.parametrize("cap", [0., -1., float("nan"), float("inf"), True, "20"])
def test_invalid_cap(cap):
    with pytest.raises(ValueError, match="convective_length_cap_m"):
        RoquetMixing(2., convective_length_cap_m=cap)
