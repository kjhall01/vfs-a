"""Explicit external gravity waves on the native wet C-grid."""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class ExternalWave:
    eta: torch.Tensor
    transport: torch.Tensor
    mean_eta: torch.Tensor
    mean_transport: torch.Tensor


def subcycle(mesh, eta, transport, depth, forcing, gravity, dt, max_dt, *, partition=None):
    """Kick–drift–kick with frozen shared face depth, Q in m²/s and F in m²/s².

    H_fast/rho = (sum A*g*eta² + sum dc*dv*Q²/D)/2 on open edges.
    The native grad and div pair exchanges the two energies by pressure work.
    Time means use exactly the kicks and drifts actually applied.
    """
    if not (math.isfinite(dt) and dt > 0 and max_dt is not None and math.isfinite(max_dt) and max_dt > 0):
        raise ValueError("external wave timesteps must be finite and positive")
    if (eta.shape != (mesh.nCells, 1) or transport.shape != (mesh.nEdges, 1)
            or depth.shape != transport.shape or forcing.shape != transport.shape):
        raise ValueError("expected one sea level per cell and one transport, depth and force per edge")
    # Shoreline faces carry no volume or impulse across the frozen opening.
    wet = depth > 0
    transport = torch.where(wet, transport, 0.)
    forcing = torch.where(wet, forcing, 0.)
    # Gershgorin bound for -g div(D grad): omega² <= 2 max(row sum).
    conductance = (mesh.dv_edge / mesh.dc_edge)[:, None] * depth
    incident = conductance[mesh.safe_edges_on_cell, 0]
    rates = torch.where(mesh.valid_edges_on_cell, incident, 0.).sum(1) / mesh.cell_area
    rate = rates.max() if partition is None else partition.max_owned(rates)
    if partition is not None:
        # Initial Q and D come from the synchronized native layer state.
        # With identical forcing and endpoint heights, both copies of each
        # edge perform identical kicks. Only the drift needs a halo per step.
        partition.sync("edge", forcing)
    count = max(1, math.ceil(dt / max_dt), math.ceil(dt * math.sqrt(0.5 * gravity * float(rate)) / 0.95))
    step = dt / count
    eta_sum = 0.5 * eta
    transport_sum = torch.zeros_like(transport)
    acceleration = forcing - gravity * depth * mesh.grad(eta)
    for i in range(count):
        half = transport + (0.5 * step) * acceleration
        transport_sum = transport_sum + half
        eta = eta - step * mesh.div(half)
        if partition is not None:
            partition.sync("cell", eta)
        eta_sum = eta_sum + (0.5 if i == count - 1 else 1.) * eta
        acceleration = forcing - gravity * depth * mesh.grad(eta)
        transport = half + (0.5 * step) * acceleration
    return ExternalWave(eta, transport, eta_sum / count, transport_sum / count)
