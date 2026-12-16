"""Time-average the external mode and advance the existing ocean–ice equations."""
from dataclasses import replace

import torch

from vfs.ocean.barotropic import subcycle
from vfs.ocean.transport import CarrierOutflowError
from .explicit_rk import ssprk43_dynamics


def _velocity(state, velocity):
    """Replace just the native ocean edge velocity in a snow/ocean/ice state."""
    coupled = state.coupled
    s = coupled.ocean.ocean
    physical = s.with_tensors(velocity, s.h, s.temp_h, s.salt_h, s.tracer_h)
    return replace(state, coupled=replace(coupled, ocean=replace(coupled.ocean, ocean=physical)))


def split_explicit_dynamics(model, state, dt, max_dt, **options):
    """One predictor for the 2-D wave and one flux-matched SSPRK(4,3) update."""
    ocean = model.coupled.ocean
    if not getattr(ocean.dynamics, "matched_openings", False):
        raise ValueError("split_explicit requires matched shelf momentum")
    partition = getattr(model, "partition", None)
    if not options.get("ocean_dynamics", True):
        raise ValueError("split_explicit requires active ocean dynamics")
    s = state.coupled.ocean.ocean
    mesh, gravity = s.mesh, s.column.gravity
    mechanical = ocean.energy.base.mechanical
    # Predict the depth-integrated slow forcing from the complete native RHS.
    # Subtract only the external pressure. The derivative of Q=sum(o*u)
    # also includes the changing wet openings of the velocity slots.
    predictor, _ = model.tendency(state, 0.5 * dt, **options)
    rhs = predictor.coupled.ocean.ocean
    # The native tendency synchronizes its input, including the drag half-step.
    # The predicted opening on a shared edge needs both owners' thickness rates.
    if partition is not None:
        partition.sync("cell", rhs.h)
    opening = mechanical.edge_thickness(s, s.h)
    depth = opening.sum(1, keepdim=True)
    q = (opening * s.u_e).sum(1, keepdim=True)
    eta = s.column.eta(s.h)
    trial = mechanical.edge_thickness(s, s.h + (0.5 * dt) * rhs.h)
    forcing = (opening * (rhs.u_e + gravity * mesh.grad(eta))
               + (trial - opening) * s.u_e / (0.5 * dt)).sum(1, keepdim=True)
    del predictor, rhs, trial
    wave = subcycle(mesh, eta, q, depth, forcing, gravity, dt, max_dt, partition=partition)

    # Center the rotational forcing on the predicted transport. Holding its
    # initial value over a long gravity-wave step can excite inertial motion.
    rotation = ocean.ocean.base.dynamics.mechanical.rotation_acceleration
    initial_rotation = rotation(s)
    safe_depth = torch.where(depth > 0, depth, 1.)
    for _ in range(2):
        midpoint_offset = (wave.mean_transport - q) / safe_depth
        rotating = s.with_tensors(torch.where(opening > 0, s.u_e + midpoint_offset, 0.),
                                  s.h, s.temp_h, s.salt_h, s.tracer_h)
        correction = (opening * (rotation(rotating) - initial_rotation)).sum(1, keepdim=True)
        wave = subcycle(mesh, eta, q, depth, forcing + correction, gravity, dt, max_dt,
                        partition=partition)

    def stage(current, stage_dt, **stage_options):
        layer = current.coupled.ocean.ocean
        widths = mechanical.edge_thickness(layer, layer.h)
        total = widths.sum(1, keepdim=True)
        closed = (total == 0) & (wave.mean_transport != 0)
        # Every rank must enter the same carrier retry before the next tendency.
        failed = closed.any() if partition is None else partition.any_rank(closed[partition.edge_owned].any())
        if failed:
            raise CarrierOutflowError("barotropic transport crosses a newly closed face")
        # This common offset retains shear and has minimum KE norm for
        # the required transport. Use it only for evaluating the RHS.
        offset = (wave.mean_transport - (widths * layer.u_e).sum(1, keepdim=True)) / torch.where(total > 0, total, 1.)
        wet = widths > 0
        transport_state = _velocity(current, torch.where(wet, layer.u_e + offset, 0.))
        tendency, work = model.tendency(transport_state, stage_dt, **stage_options)
        # Replace -g grad(eta_stage) already in the Hamiltonian gradient.
        # The other Roquet, ice-load and momentum terms stay in the native RHS.
        pressure = gravity * mesh.grad(layer.column.eta(layer.h) - wave.mean_eta)
        du = tendency.coupled.ocean.ocean.u_e + torch.where(wet, pressure, 0.)
        return _velocity(tendency, du), work

    return ssprk43_dynamics(model, state, dt, stage_tendency=stage, **options)
