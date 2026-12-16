"""Experimental native Charney–Phillips turbulence, at fixed surface pressure.

The additional prognostic is turbulent energy per CP control area (J/m²).
All returned work and heat are integrated amounts per area. Positive buoyancy
work costs TKE. The atmosphere includes the fixed-pressure lid, so at fixed
mass the thermal change is exactly the change of the GL2 enthalpy integral.
"""

import math
from dataclasses import dataclass, replace

import torch
from torch.nn.functional import pad

from .moist_cp import interface_pressure_mass, reconstruct_moist_cp


def _sqrt(x):
    """Select the finite zero subgradient at a quiescent interface."""
    return torch.where(x == 0, 0.0, torch.sqrt(torch.where(x == 0, 1.0, x)))


def _mean(x):
    return 0.5 * (x[:, :-1] + x[:, 1:])


def _inflow(f):
    """Downward transfer over consecutive pairs, zero top and bottom flux."""
    return pad(f, (1, 0)) - pad(f, (0, 1))


def _exchange(m, rate):
    """Exact two-box diffusion, rate in kg/m² (or kg on edges) per step."""
    reduced = m[:, :-1] * m[:, 1:] / (m[:, :-1] + m[:, 1:])
    return -reduced * torch.expm1(-rate / reduced)


def _deposit(gradient, dp):
    """GL2 transpose of linear interpolation, divided by CP pressure mass."""
    x = 0.5 - 0.5 / math.sqrt(3)
    a, b = gradient.unbind(-1)
    return (pad(dp * ((1 - x) * a + x * b), (0, 1)) + pad(dp * (x * a + (1 - x) * b), (1, 0))) / (
        2 * interface_pressure_mass(dp)
    )


def _heat(state, p, th, gravity, heat, partition=None):
    """Local positive entropy sources for specified CP heating (J/m²).

    At each Gauss point, dH = T_log_mean dS for finite fixed-composition
    heating. Iterate the secant temperature, resolving the shared stencil
    without correcting a column total or changing a remote entropy value.
    """
    dp = p.diff()
    old = reconstruct_moist_cp(p, state.entropy_content, state.water_content, th)
    t0 = old["temperature"]
    cp = th.heat_capacity_p(old["fractions"])
    tbar = t0
    for _ in range(12):
        dS = gravity * heat / _deposit(tbar, dp)
        s = state.entropy_content + dS
        # Evaluate the accepted increment, including storage roundoff.
        ds = (s - state.entropy_content) / interface_pressure_mass(dp)
        x = ds.new_tensor([0.5 - 0.5 / math.sqrt(3), 0.5 + 0.5 / math.sqrt(3)])
        y = (ds[:, :-1, None] * (1 - x) + ds[:, 1:, None] * x) / cp
        tbar = t0 * torch.where(y == 0, 1.0, torch.expm1(y) / torch.where(y == 0, 1.0, y))
        residual = (s - state.entropy_content) / gravity * _deposit(tbar, dp) - heat
        tol = 3 * torch.finfo(s.dtype).eps * (s.abs() / gravity * _deposit(tbar, dp) + heat + 1.0)
        ok = residual.abs() <= tol
        if (bool(ok.all()) if partition is None else partition.all_owned(ok)):
            return replace(state, entropy_content=s), residual
    raise FloatingPointError("atmospheric TKE heat solve failed")


def _shear(state, dp, gravity, rate):
    """Two sweeps of disjoint velocity pairs with exact finite shear loss."""
    mesh, u = state.mesh, state.u_e
    area = (mesh.dc_edge * mesh.dv_edge)[:, None]
    mass = area * mesh.cell_to_edge(dp) / gravity
    exchange = _exchange(mass, area * mesh.cell_to_edge(rate))
    production = torch.zeros_like(exchange)
    for parity in (0, 1):
        amount = torch.where(
            torch.arange(exchange.shape[1], device=u.device) % 2 == parity, exchange, 0.0
        )
        impulse = -amount * u.diff()
        new = u + _inflow(impulse) / mass
        production = production - impulse * (u.diff() + new.diff()) * 0.5
        u = new
    i, j = mesh.cellsOnEdge.T
    half = 0.5 * production
    cell = dp.new_zeros(dp.shape[0], dp.shape[1] - 1)
    cell = cell.index_add(0, i, half).index_add(0, j, half)
    return replace(state, u_e=u), pad(cell / mesh.cell_area[:, None], (1, 1))


def _swap(state, dm, cloud, amount):
    """Mix entropy, all water species and cloud fraction with one mass flux."""

    def update(x):
        return x + _inflow(-amount * (x / dm).diff())

    water = torch.stack([update(x) for x in state.water_content.unbind(-1)], -1)
    end = replace(state, entropy_content=update(state.entropy_content), water_content=water)
    return end, cloud + _inflow(-amount * cloud.diff()) / dm


def _layer_change(th, before, after, mass):
    t0, t1 = before["temperature"], after["temperature"]
    q0, q1 = before["fractions"], after["fractions"]
    dh = (
        th.heat_capacity_p(q1) * (t1 - t0)
        + th.heat_capacity_p(q1 - q0) * (t0 - th.T_ref)
        + th.enthalpy_reference(q1 - q0)
    )
    return mass * dh.mean(-1)


@dataclass(frozen=True)
class AtmosphericTKE:
    """Uncalibrated one-equation mixing-length closure. SI units."""

    length: float = 150.0
    mixing: float = 0.1
    dissipation: float = 0.7
    substeps: int = 3

    def __post_init__(self):
        if type(self.substeps) is not int or self.substeps < 1:
            raise ValueError("positive integer TKE substeps required")
        if not all(
            math.isfinite(x) and x > 0 for x in (self.length, self.mixing, self.dissipation)
        ):
            raise ValueError("positive finite TKE coefficients required")

    def apply(self, model, state, tke, cloud, dt, *, diff_m=None, diff_t=None, partition=None):
        """One split mixing interval. Optional AM2 diffusivities own active faces."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("positive finite TKE interval required")
        if (
            tke.shape != state.entropy_content.shape
            or tke.dtype != state.ps.dtype
            or tke.device != state.ps.device
            or not torch.isfinite(tke).all()
            or (tke < 0).any()
        ):
            raise ValueError("TKE must be finite and nonnegative on CP interfaces")
        if partition is not None:
            # AM2 just changed the mass and the edge impulses. Start the
            # shear solve with the same velocity and metric on both sides.
            state = replace(state, u_e=partition.sync("edge", state.u_e.clone()),
                            ps=partition.sync("cell", state.ps.clone()))
        p = state.column.interface_pressure(state.ps)
        if p.dtype != torch.float64:
            raise ValueError("experimental atmospheric TKE requires float64")
        if (
            cloud.shape != tke.shape
            or cloud.dtype != tke.dtype
            or cloud.device != tke.device
            or not torch.isfinite(cloud).all()
        ):
            raise ValueError("cloud fraction must match the native TKE grid")
        for field in (diff_m, diff_t):
            if field is not None and (
                field.shape != p[:, 1:].shape
                or not torch.isfinite(field).all()
                or (field < 0).any()
            ):
                raise ValueError("invalid AM2 diffusivity")
        report = {}
        for _ in range(self.substeps):
            state, tke, cloud, part = self._step(
                model, state, tke, cloud, p, dt / self.substeps, diff_m, diff_t, partition
            )
            for name, value in part.items():
                report[name] = report.get(name, 0.0) + value
        return state, tke, cloud, report

    def _step(self, model, state, tke, cloud, p, dt, diff_m, diff_t, partition):
        d = model.dynamics
        th, g = d.thermodynamics, d.kernel.gravity
        dp = p.diff()
        dm = interface_pressure_mass(dp)
        mass = dm / g

        def quad(s):
            return reconstruct_moist_cp(p, s.entropy_content, s.water_content, th)

        old = quad(state)
        dz = dp * old["alpha"].mean(-1) / g
        # Compare parcel specific volumes after isentropic displacement to
        # a common pressure. Condensate loading enters through the gas constant.
        q = state.water_content / dm[..., None]
        q = torch.cat([1 - q.sum(-1, keepdim=True), q], -1)
        s = state.entropy_content / dm
        pm = _mean(p)

        def volume(sl):
            return th.gas_constant(q[:, sl]) * th.temperature_from_entropy(s[:, sl], pm, q[:, sl])

        top, bottom = volume(slice(None, -1)), volume(slice(1, None))
        n2 = 2 * g * (top - bottom) / ((top + bottom) * dz)
        shear2 = state.mesh.edge_to_cell(state.u_e.diff().square()) / _mean(dz).square()
        shear2 = _mean(pad(shear2, (1, 1)))
        z = dz.flip(1).cumsum(1).flip(1) - 0.5 * dz
        ell = 1 / (1 / self.length + 1 / (0.4 * z))
        # A production predictor permits spin-up from exactly zero energy.
        # It sets an exchange rate only, never credits energy to the store.
        speed = _sqrt(_mean(tke / mass) + ell.square() * (0.2 * shear2 - n2).clamp_min(0))
        diffusivity = self.mixing * ell * speed
        km = _mean(diffusivity)
        if diff_m is not None:
            km = torch.where(diff_m[:, 1:] > 0, 0.0, km)
        shear_rate = dt * km * _mean(dp / g) / _mean(dz).square()
        if partition is not None:
            # Scalar mixing is column-local. Share its effect on momentum
            # before interpolating to edges so the finite shear work agrees.
            partition.sync("cell", shear_rate)
        state, production = _shear(state, dp, g, shear_rate)
        available = tke + production
        kh = diffusivity
        if diff_t is not None:
            # A CP pair touches the full-level fluxes on both ends.
            occupied = pad(diff_t[:, 1:] > 0, (1, 1))
            kh = torch.where(occupied[:, :-1] | occupied[:, 1:], 0.0, kh)
        rate = dt * kh * (dp / g) / dz.square()
        exchange = _exchange(mass, rate)
        # Two half-strength exchanges per node at most. This keeps the
        # simultaneous TKE diffusion a convex combination for arbitrary dt.
        tflux = -0.5 * exchange * (available / mass).diff()
        available = available + _inflow(tflux)
        work = torch.zeros_like(tke)
        mixing_heat = torch.zeros_like(tke)
        limited = torch.zeros_like(exchange, dtype=torch.bool)
        # A CP pair changes the GL2 enthalpy of up to THREE layers. Separate
        # into disjoint stencils so the finite cost of each swap is unique.
        for color in range(3):
            active = torch.arange(dp.shape[1], device=p.device) % 3 == color
            amount = torch.where(active, exchange, 0.0)
            funds = available[:, :-1] + available[:, 1:]
            for trial in range(3):
                new, new_cloud = _swap(state, dm, cloud, amount * g)
                after = quad(new)
                delta = _layer_change(th, old, after, dp / g)
                pair = delta + pad(delta[:, :-1], (1, 0)) + pad(delta[:, 1:], (0, 1))
                pair = torch.where(amount > 0, pair, 0.0)
                bad = pair > funds
                if not bad.any():
                    break
                limited |= bad
                # Retry the actual nonlinear endpoint, then defer this pair.
                scale = 0.95 * funds / torch.where(bad, pair, 1.0) if trial == 0 else 0.0
                amount = torch.where(bad, amount * scale, amount)
            else:
                raise FloatingPointError("unfunded atmospheric mixing")
            state, cloud, old = new, new_cloud, after
            # Only buoyant overturn can generate TKE. Any additional energy
            # released by mixing entropy and composition returns as heat.
            release = torch.minimum((-pair).clamp_min(0), amount * (-n2).clamp_min(0) * dz.square())
            excess = (-pair).clamp_min(0) - release
            # Debit identical fractions of the two stores. Forming the
            # small share by subtraction can overdraw a nearly empty node.
            fraction = pair.clamp_min(0) / torch.where(funds > 0, funds, 1.0)
            left = fraction * available[:, :-1] - 0.5 * release
            right = fraction * available[:, 1:] - 0.5 * release
            cost = pad(left, (0, 1)) + pad(right, (1, 0))
            work = work + cost
            available = available - cost
            mixing_heat = mixing_heat + 0.5 * (pad(excess, (0, 1)) + pad(excess, (1, 0)))

        # Exact decay for de/dt = -C_eps e^(3/2) / length, with no seed floor.
        length = _mean(pad(ell, (1, 1), mode="replicate"))
        final = (
            available
            / (1 + 0.5 * dt * self.dissipation * _sqrt(available / mass) / length).square()
        )
        diss = available - final
        state, error = _heat(state, p, th, g, diss + mixing_heat, partition)
        residual = final - tke - production - _inflow(tflux) + work + diss
        if (
            not torch.isfinite(final).all()
            or (final < 0).any()
            or (
                residual.abs()
                > 128
                * torch.finfo(p.dtype).eps
                * (1 + tke + production + work.abs() + diss + _inflow(tflux).abs())
            ).any()
        ):
            raise FloatingPointError("atmospheric TKE local budget failed")
        return (
            state,
            final,
            cloud,
            {
                "shear": production,
                "buoyancy_work": work,
                "heat": diss,
                "mixing_heat": mixing_heat,
                "flux": tflux,
                "limited": limited.to(p.dtype),
                "tke_residual": residual,
                "heat_residual": error,
            },
        )
