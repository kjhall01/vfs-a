"""Independent donor, composition and Hamiltonian checks on CP links."""
from dataclasses import replace

import pytest
import torch

from test_model_api import init, model
from vfs import BoundedSSPRK3, MoistAtmosphere
from vfs.atmosphere.moist_cp import interface_pressure_mass
from vfs.atmosphere.gibbs_means import composition_entropy_derivatives


def test_vertical_trace_has_no_species_reference_dependence(model):
    ref = model.mesh.cell_area
    s = ref.new_tensor([[7., 6., 4., 2.]])
    q = ref.new_tensor([[[.02, 0., 0.], [.01, 0., .001], [.02, .003, 0.], [.01, .002, 0.]]])
    eta = ref.new_tensor([1000., 500., -500.]).expand(1, 3, 3)
    flux = ref.new_tensor([[1., -2., 0.]])
    change = model.transport._upwind_entropy(s, q, eta, flux)
    offsets = ref.new_tensor([100., 200., 300.])
    shifted = model.transport._upwind_entropy(s + q @ offsets, q, eta + offsets, flux)
    torch.testing.assert_close(shifted, change)
    assert change[0, 2] == 0
    flat = s * 0 + 1.
    assert torch.count_nonzero(model.transport._upwind_entropy(flat, q * 0, eta, flux)) == 0


@pytest.mark.parametrize("momentum", ["centered", "upwind"])
def test_vertical_entropy_donor_and_work(model, momentum):
    ref = model.mesh.cell_area
    velocity = model.mesh.edge_xyz[:, :1] * ref.new_tensor([24., -6., 1., 12.])
    s = init(model, temperature=ref.new_tensor([200., 271., 235., 296., 282.]),
             vapor=ref.new_tensor([1.e-5, .0001, .001, .002, .01]),
             liquid=ref.new_tensor([0., .001, 0., .001, 0.]), normal_wind=velocity)
    s = replace(s, u_e=s.u_e.requires_grad_(), entropy_content=s.entropy_content.requires_grad_())

    def transport(mode):
        return MoistAtmosphere(model.mesh, model.column, stepper=BoundedSSPRK3(
            vertical_momentum=momentum, vertical_entropy=mode)).transport

    centered, upwind = transport("centered"), transport("upwind")
    old, control = centered.evaluate(s, 10.)
    new, report = upwind.evaluate(s, 10.)
    assert torch.equal(old.ps, new.ps) and torch.equal(old.water_content, new.water_content)
    for key in ("amounts", "integrated_flux", "face_fractions", "beta", "limiter_work"):
        assert torch.equal(report[key], control[key])
    assert report["limited_faces"] > 0
    p = s.column.interface_pressure(s.ps)
    mass = interface_pressure_mass(p.diff())
    q = s.water_content / mass[..., None]
    therm = model.dynamics.thermodynamics
    specific = s.entropy_content / mass
    mixture = torch.cat((1 - q.sum(-1, keepdim=True), q), -1)
    T = therm.temperature_from_entropy(specific, p, mixture)
    coeff = composition_entropy_derivatives(therm, T, p, mixture)
    eta = 0.5 * (coeff[:, 1:] + coeff[:, :-1])
    nh = model.mesh.nEdges * mass.shape[1]
    assert torch.equal(report["face_entropy"][:nh], control["face_entropy"][:nh])
    flow = report["carrier"][nh:].reshape_as(p.diff())
    assert (flow < 0).any() and (flow > 0).any()
    qface = report["face_fractions"][nh:, 1:].reshape_as(eta)
    donor_s = torch.where(flow > 0, specific[:, :-1], specific[:, 1:])
    donor_q = torch.where(flow[..., None] > 0, q[:, :-1], q[:, 1:])
    expected = donor_s + (eta * (qface - donor_q)).sum(-1)
    actual = report["face_entropy"][nh:].reshape_as(flow)
    torch.testing.assert_close(actual * flow, expected * flow, rtol=1e-12, atol=0)
    work = report["vertical_entropy_work_W"]
    heat = report["vertical_entropy_heat_W"]
    assert (work > 0).any() and (work < 0).any()
    torch.testing.assert_close(heat, (-work).clamp_min(0))
    # Differentiate the full Hamiltonian independently of the analytic pullback.
    H = model.dynamics.boundary_total_energy(s)
    Hu, Hs = torch.autograd.grad(H, (s.u_e, s.entropy_content))
    expected_work = flow * (actual - control["face_entropy"][nh:].reshape_as(flow)) * (Hs / ref[:, None]).diff()
    torch.testing.assert_close(work, expected_work, rtol=1e-10, atol=1e-4)
    positive = work.clamp_min(0).sum()
    torch.testing.assert_close((Hu * (new.u_e - old.u_e)).sum(), -positive, rtol=2e-10, atol=0)
    torch.testing.assert_close((Hs * (new.entropy_content - old.entropy_content)).sum(),
                               positive, rtol=2e-10, atol=0)
    stage, info = upwind.euler_with_info(s, 10.)
    assert torch.equal(stage.water_content, info["amounts"][:, 1:].reshape_as(q) / ref[:, None, None])
    torch.testing.assert_close(stage.entropy_content, s.entropy_content + 10. * new.entropy_content)


def test_invalid_vertical_entropy_rejected(model):
    with pytest.raises(ValueError, match="vertical_entropy"):
        MoistAtmosphere(model.mesh, model.column, stepper=BoundedSSPRK3(vertical_entropy="invalid"))
