"""Native entropy states with finite-amplitude temperature and salinity fronts."""
from dataclasses import replace
import torch
from vfs.ocean.stratified import StratifiedOcean
from vfs.ocean.stratified import transport
from transport_cases import active_case


def make_case(kind='front', coast=False):
    model, state = active_case(coast, zero_salt=kind == 'zero_salt')
    x = model.mesh.cell_xyz[:, :1]
    if kind == 'salt_only':
        h = torch.tensor([500., 1000., 1500.])[None, :].expand_as(state.h).clone()
        state = model.state(u_e=state.u_e, h=h, temperature=torch.full_like(h, 10.),
                            salinity=35.+torch.where(x > 0, 1., -1.).expand_as(h), tracer=state.tracers())
    elif kind == 'tilted':
        h = torch.tensor([500., 1000., 1500.])[None, :]*(1+.01*x)
        state = model.state(u_e=state.u_e, h=h, temperature=(10.+1e-3*x).expand_as(h),
                            salinity=torch.full_like(h, 35.), tracer=state.tracers())
    if model.domain is not None:
        state = model.domain.project_state(state)
    return model, state


def case(kind='front', coast=False):
    model, physical = make_case('front' if kind == 'near_fresh' else 'tilted' if kind == 'upper_salt' else kind, coast)
    x = model.mesh.cell_xyz[:, :1]
    if kind in ('near_fresh', 'upper_salt'):
        salt = torch.where(x > 0, 35., 1e-10) if kind == 'near_fresh' else torch.where(x < 0, 42.-1e-10, 41.99)
        physical = physical.with_tensors(physical.u_e, physical.h, physical.temp_h, salt*physical.h, physical.tracer_h)
        if model.domain is not None:
            physical = model.domain.project_state(physical)
    ocean = StratifiedOcean(model.mesh, model.column, domain=model.domain)
    return ocean.base, ocean.from_temperature(physical), ocean.energy
