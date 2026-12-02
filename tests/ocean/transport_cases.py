"""Small transport cases and independent flux-work comparisons."""
import math
import torch
from vfs.geometry.mesh import VoronoiMesh
from vfs.ocean import Ocean, OceanColumn, OceanDomain, OceanState
from vfs.ocean.jmd95 import JMD95Dynamics
from vfs.ocean.transport import HorizontalTransport, divergence


def transport_for(model, scheme='fct'):
    if not isinstance(model.dynamics, JMD95Dynamics) or model.sources:
        raise ValueError('research composition requires unforced JMD95 dynamics')
    return HorizontalTransport(model.mesh, domain=model.domain, scheme=scheme,
                               min_thickness=model.dynamics.min_thickness)


def ledger_rhs(state, ledger, dt, velocity_rhs):
    area = state.mesh.cell_area[:, None]
    fields = divergence(ledger.i, ledger.j, ledger.integrated_flux/dt,
                        state.h.numel()).reshape(*state.h.shape, -1)/area[..., None]
    hdot = divergence(ledger.i, ledger.j, ledger.carrier, state.h.numel()).reshape_as(state.h)/area
    return state.with_tensors(velocity_rhs, hdot, fields[..., 0], fields[..., 1],
                             None if state.tracer_h is None else fields[..., 2:])


def work_diagnostics(model, state, ledger, dt, rhs):
    """Independent contraction of analytic H derivatives and flux work."""
    gradients = model.dynamics.energy.gradients(state)
    local = [gradients[k]*getattr(rhs, k) for k in ('u_e', 'h', 'temp_h', 'salt_h')]
    area = state.mesh.cell_area[:, None]
    covectors = torch.stack([gradients[k]/area for k in ('temp_h', 'salt_h')], -1).reshape(-1, 2)
    difference = (ledger.integrated_flux-ledger.high_integrated_flux)[:, :2]/dt
    face_work = ((covectors[ledger.j]-covectors[ledger.i])*difference).sum()
    return dict(energy_rate_W=float(sum(x.sum() for x in local).detach()),
                absolute_local_work_W=float(sum(x.abs().sum() for x in local).detach()),
                limiter_work_W=float(face_work.detach()))


def paired_force(model, state, ledger):
    """Counterfactual all-mechanical force: closes work but can jump at u=0.

    Diagnostic only. No division by velocity and no force installed in a step.
    """
    gradients = model.dynamics.energy.gradients(state)
    norm = model.dynamics.rho0*state.mesh.cell_area[:, None]
    cov_grad = torch.stack([state.mesh.grad(gradients[k]/norm)
                           for k in ('temp_h', 'salt_h')], -1)
    if model.domain is None:
        return -(ledger.trace_change[:, :2].reshape(*state.u_e.shape, 2)*cov_grad).sum(-1)
    correction = torch.zeros_like(state.u_e)
    active = model.domain.active_edge
    correction[active] = -(ledger.trace_change[:, :2].reshape(-1, state.h.shape[-1], 2)*cov_grad[active]).sum(-1)
    return correction


def euler(model, state, dt, scheme='fct'):
    model.check_state(state)
    centered = model.tendency(state)
    ledger = transport_for(model, scheme).advance(state, dt)
    result = ledger.install(state, velocity=state.u_e+dt*centered.u_e)
    model.check_state(result)
    model.dynamics.check_state(result)
    return result, ledger, ledger_rhs(state, ledger, dt, centered.u_e)


def step(model, state, dt, scheme='fct'):
    """Three FULL-dt Euler budgets; convex combinations of stored contents."""
    first, l1, _ = euler(model, state, dt, scheme)
    second, l2, _ = euler(model, first, dt, scheme)
    middle = .75*state+.25*second
    third, l3, _ = euler(model, middle, dt, scheme)
    result = (1/3)*state+(2/3)*third
    model.check_state(result)
    model.dynamics.check_state(result)
    return result, (l1, l2, l3)


def active_case(coast=False, zero_salt=False):
    mesh = VoronoiMesh(n_cells=32, lloyd_iters=2, verbose=False)
    domain = OceanDomain(mesh, mesh.cell_xyz[:, 2] > -.4) if coast else None
    column = OceanColumn(3, total_depth=3000.)
    model = Ocean(mesh, column, domain=domain, dynamics=JMD95Dynamics(domain=domain))
    x, y = mesh.cell_xyz[:, :1], mesh.cell_xyz[:, 1:2]
    h = torch.tensor([500., 1000., 1500.])[None, :]*(1+.001*x)
    t = torch.tensor([17., 10., 4.])[None, :]+torch.where(y > 0, 2., -2.)
    s = torch.full_like(h, 35.)+torch.where(x > 0, 1., -1.)
    if zero_salt:
        s = torch.where(x > 0, s, torch.zeros_like(s))
    u = .03*torch.sin(torch.arange(mesh.nEdges)[:, None]*.3+torch.arange(3)[None, :])
    state = model.state(u_e=u, h=h, temperature=t, salinity=s,
                        tracer=(x > 0).to(h.dtype).expand_as(h)[..., None])
    if domain is not None:
        state = domain.project_state(state)
    return model, state


class RingMesh:
    """Unit periodic finite-volume ring; transport-only analytic reference."""
    def __init__(self, n):
        self.nCells = self.nEdges = n
        self.cell_area = torch.full((n,), 1/n)
        self.dv_edge = torch.ones(n)
        k = torch.arange(n)
        self.cellsOnEdge = torch.stack((k, (k+1) % n), -1)

    def cell_to_edge(self, q):
        i, j = self.cellsOnEdge.unbind(-1)
        return .5*(q[i]+q[j])


def ring_state(n=32, sharp=False):
    mesh, column = RingMesh(n), OceanColumn(1, total_depth=1.)
    x = (torch.arange(n)+.5)/n
    # Exact cell averages, not point samples, of the smooth reference.
    q = (x < .5).to(x.dtype) if sharp else .5+.4*torch.sinc(torch.tensor(1/n))*torch.sin(2*math.pi*x)
    h = torch.ones(n, 1)
    return OceanState.from_temperature(torch.ones(n, 1), h, (q-1)[:, None],
                                      q[:, None], q[:, None, None], mesh=mesh, column=column)


def zero_velocity_probe():
    model, initial = active_case(zero_salt=True)
    rows = []
    for scheme in ('donor', 'fct'):
        for eps in (1e-3, 1e-6, 1e-9, 1e-12):
            forces, paired, scalar_rates = [], [], []
            for sign in (-1, 1):
                state = initial.with_tensors(torch.full_like(initial.u_e, sign*eps), initial.h,
                                            initial.temp_h, initial.salt_h, initial.tracer_h)
                _, ledger, rhs = euler(model, state, 10., scheme)
                forces.append(rhs.u_e)
                paired.append(rhs.u_e+paired_force(model, state, ledger))
                scalar_rates.append(rhs.salt_h)
            rows.append(dict(scheme=scheme, epsilon_m_s=eps,
                centered_force_jump_max_m_s2=float((forces[1]-forces[0]).abs().max()),
                counterfactual_paired_jump_max_m_s2=float((paired[1]-paired[0]).abs().max()),
                salt_rate_jump_max=float((scalar_rates[1]-scalar_rates[0]).abs().max())))
    return rows
