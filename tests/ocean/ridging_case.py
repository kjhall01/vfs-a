import torch
from vfs.ice.ridging import CategoryIce, RidgingState, CompressionRidging
from vfs.ocean.temperature.roquet import RoquetOcean, RoquetWorkspace
from vfs.geometry.mesh import VoronoiMesh
from vfs.ocean import OceanColumn, OceanDomain


def initial_case(cells, coast):
    mesh = VoronoiMesh(n_cells=cells, radius=1e5, lloyd_iters=2, verbose=False)
    domain = OceanDomain(mesh, mesh.cell_xyz[:, 2] > -0.4) if coast else None
    model = RoquetOcean(mesh, OceanColumn(3, total_depth=200.0), domain=domain)
    wet = (
        torch.ones(cells, 1)
        if domain is None
        else domain.wet_cell[:, None].to(torch.float64)
    )
    h = torch.tensor([20.0, 60.0, 120.0]).expand(cells, -1).clone()
    # Zero CT datum improves sensitivity of tiny mechanical-work measurements.
    # Phase equilibrium is NOT being advanced in this isolated experiment.
    ocean = model.state(
        u_e=torch.zeros(mesh.nEdges, 3),
        h=h,
        conservative_temperature=torch.zeros_like(h),
        absolute_salinity=torch.full_like(h, 34.0),
        tracer=torch.ones_like(h)[..., None],
        tke=1e-4 * wet,
        eddy_energy=0.01 * wet,
    )
    area = torch.tensor([0.7, 0.15]).expand(cells, -1).clone() * wet
    volume = area * torch.tensor([0.8, 4.0])
    velocity = mesh.grad(mesh.cell_xyz[:, :1]) * 1e4
    if domain:
        velocity = domain.apply_edge(velocity)
    return CompressionRidging(model), RidgingState(
        ocean, CategoryIce(area, volume, velocity)
    )


def stable_change(H, initial, end):
    """Independent algebraic full-H difference at fixed ocean h, salt and velocity.

    Retain actual ice mass roundoff changes. Only diagnostic subtraction is
    factored; this is not fed back to any prognostic variable.
    """
    s, t = initial.ocean.ocean, end.ocean.ocean
    for name in ("h", "salt_h", "u_e"):
        if not torch.equal(getattr(s, name), getattr(t, name)):
            raise ValueError("diagnostic requires fixed ocean geometry/salt/velocity")
    workspace = RoquetWorkspace(H.model.ocean, s)
    dcontent = t.temp_h - s.temp_h
    capacity = (
        workspace.reference.cp_theta + 2 * workspace.a * s.temperature() + workspace.b
    )
    heat = (
        H.model.energy.mass_area(s)
        * (capacity + workspace.a * dcontent / s.h)
        * dcontent
    ).sum()
    m0, m1 = H.mass(initial), H.mass(end)
    dm = m1 - m0
    ice = (
        s.mesh.cell_area[:, None]
        * dm
        * (
            -H.slab.parameters.latent_heat
            + s.column.gravity
            * (s.column.eta(s.h) + (m0 + m1) / (2 * H.slab.parameters.density))
        )
    ).sum()
    k0, k1 = H.metric(initial), H.metric(end)
    u0, u1 = initial.ice.velocity, end.ice.velocity
    kinetic = (
        0.25 * (k0 + k1) * (u0 + u1) * (u1 - u0)
        + 0.25 * (k1 - k0) * (u1.square() + u0.square())
    ).sum()
    ridge = (
        H.terms(end)["ridge_potential"] - H.terms(initial)["ridge_potential"]
    ).sum()
    return heat, ice, kinetic, ridge
