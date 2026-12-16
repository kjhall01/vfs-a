"""Reciprocal receiver for the research SnowOceanIce Hamiltonian.

Shared mesh with closed coasts when a domain is supplied. No independent evaporation, wind drag, or radiation law.
Water/momentum are applied first; one local first-law thermal solve realizes
exactly the shared surface energy. Upstream atmospheric imbalance is untouched.
"""

from dataclasses import dataclass, replace
import torch

from vfs.ocean.temperature.roquet import RoquetWorkspace
from vfs.ice.ocean_ice import safe
from vfs.ocean.energy import ConstantDensityEnergy
from workflows.exchange import SurfaceTiles
from workflows.momentum import KineticWindMap


@dataclass(frozen=True)
class SurfaceReport:
    energy_residual: torch.Tensor  # J/m2 by cell
    water_residual: torch.Tensor  # kg/m2 by cell
    momentum_residual: torch.Tensor  # native edge generalized momentum
    thermal_increment: torch.Tensor  # J/m2 first-law thermal solve
    ocean_impulse: torch.Tensor
    ice_impulse: torch.Tensor
    runoff_received: torch.Tensor | None = None
    runoff_gravity_heat: torch.Tensor | None = None
    support_impulse: torch.Tensor | None = None  # generalized edge impulse
    subsurface_shortwave: torch.Tensor | None = None  # [cell] J/m² below top layer
    seabed_shortwave: torch.Tensor | None = None  # [cell] J/m² reaching the bed


class OceanIceReceiver:
    def __init__(self, snow):
        self.ice_stress_substeps = 0
        self.penetrating_shortwave = None
        self.snow = snow
        self.H = snow.hamiltonian
        self.wind = KineticWindMap(self.H.model.ocean.mesh)

    def check_geometry(self, adapter, atmosphere, state):
        domain = self.H.model.ocean.domain
        land = atmosphere.surface["land"]
        ocean = state.coupled.ocean.ocean
        if ocean.column.gravity != adapter.model.dynamics.kernel.gravity:
            raise ValueError("component gravity must match")
        grid = getattr(self, "exchange_grid", None)
        if grid is not None:
            if (getattr(adapter, "partition", None) or grid.air is not adapter.model.mesh
                    or grid.surface is not ocean.mesh or grid.surface is not self.wind.mesh):
                raise ValueError("exchange grid requires matching serial components")
            if hasattr(self, "land_surface"):
                if state.land is None or not torch.equal(land, self.air_land_fraction >= 0.5):
                    raise ValueError("inconsistent two-grid land state or atmospheric mask")
                land = self.land_surface.land
            else:
                if state.land is not None or land.any() or (domain is not None and not domain.wet_cell.all()):
                    raise ValueError("land requires a coastal receiver")
                return
        elif ocean.mesh is not adapter.model.mesh:
            raise ValueError("shared exchange currently requires the identical mesh object")
        if domain is None and land.any():
            raise ValueError("an all-wet ocean cannot receive land surface fluxes")
        if domain is not None and not torch.equal(~land, domain.wet_cell):
            raise ValueError("atmosphere and ocean coastline differ")

    def tiles(self, state, ice_temperature):
        """Explicit CT+273.15 SST approximation; caller supplies ice skin K.

        Porous snow controls albedo. Ice skin temperature/conduction must be
        provided by a surface model; this receiver does not invent one.
        """
        self.snow.check(state)
        s, ice = state.coupled.ocean.ocean, state.coupled.ice
        if ice_temperature.shape != ice.area.shape:
            raise ValueError("ice skin temperature must match categories")
        hi, hs = self.snow.depths(state)
        p = self.snow.parameters
        alpha = p.ice_albedo + (p.albedo - p.ice_albedo) * hs / (hs + p.patch_depth)
        opened = 1 - ice.area.sum(-1, keepdim=True)
        temp = torch.cat((s.temperature()[:, :1] + 273.15, ice_temperature), -1)
        vwater = self.wind.vector(s.u_e)[:, 0]
        vice = self.wind.vector(ice.velocity)[:, 0]
        tiles = SurfaceTiles(
            torch.cat((opened, ice.area), -1),
            temp,
            torch.stack((vwater, vice, vice), 1),
            torch.cat((torch.full_like(opened, p.water_albedo), alpha), -1),
            frozen_mass=self.H.slab.parameters.density * ice.volume,
        )
        tiles.validate(s.mesh)
        return tiles

    def prepare(self, initial, exchange, tiles, *, runoff=None, return_midpoints=False):
        """Mass and reciprocal impulses; finalize common finite stress work.

        No state is mutated. Rain passes through ice; snow is intercepted by
        old cover. Deposition on ice joins snow; sublimation consumes snow first.
        Frozen mass is part of category volume, not an additional mass store.
        """
        self.snow.check(initial)
        H = self.H
        old = initial.coupled
        s, ice = old.ocean.ocean, old.ice
        mesh = s.mesh
        tiles.validate(mesh)
        exchange.validate(mesh)
        if (
            (tiles.fraction == 0)
            & (
                (exchange.vapor != 0)
                | (exchange.sensible != 0)
                | (exchange.stress != 0).any(-1)
            )
        ).any():
            raise ValueError("exchange acts on an absent tile")
        if not torch.equal(tiles.fraction[:, 1:], ice.area):
            raise ValueError("tile fractions must match recipient at interval start")
        A = mesh.cell_area[:, None]
        rho = H.slab.parameters.density
        footprint = tiles.fraction if exchange.snow_fraction is None else exchange.snow_fraction
        snowfall = exchange.snow[:, None] * footprint[:, 1:]
        open_snow = exchange.snow * footprint[:, 0]
        evap = exchange.vapor[:, 1:]
        arriving = snowfall + (-evap).clamp_min(0)
        departing = evap.clamp_min(0)
        store = rho * ice.volume
        remaining = store + arriving - departing
        if (remaining < 0).any():
            raise ValueError("exchange exhausts frozen category; reduce dt")
        snow_available = initial.snow_mass + arriving
        snow1 = snow_available - torch.minimum(departing, snow_available)
        underlying = store - initial.snow_mass
        footprint = torch.where(
            underlying > 0,
            torch.minimum(remaining / safe(underlying), torch.ones_like(store)),
            (remaining > 0).to(store.dtype),
        )
        ice1 = replace(ice, volume=remaining / rho, area=ice.area * footprint)
        dm = (
            exchange.rain + open_snow - exchange.vapor[:, 0]
        )[:, None]
        if runoff is not None:
            dm = dm + runoff[:, None]
        h = torch.cat((s.h[:, :1] + dm / s.column.rho0, s.h[:, 1:]), -1)
        if (h[:, :1] < self.snow.phase.min_liquid).any():
            raise ValueError("exchange exhausts liquid top layer; reduce dt")
        # Freshwater changes only the surface layer, whose thickness was checked above.
        salinity = s.salt_h[:, :1] / h[:, :1]
        if ((salinity <= 0) | (salinity >= 42)).any():
            raise ValueError("exchange leaves ocean salinity domain")
        temp_h = torch.cat((h[:, :1] * s.temperature()[:, :1], s.temp_h[:, 1:]), -1)
        trial = s.with_tensors(s.u_e, h, temp_h, s.salt_h, s.tracer_h)
        candidate = replace(
            initial,
            coupled=replace(old, ice=ice1, ocean=replace(old.ocean, ocean=trial)),
            snow_mass=snow1,
        )
        # Project with the transpose of the reconstruction used for the
        # surface velocity. A multi-grid record already summed donor impulses.
        if exchange.tile_water_impulse is None:
            into_ocean = ((exchange.rain + open_snow)[:, None] * exchange.precipitation_velocity
                          - exchange.vapor[:, 0, None] * exchange.vapor_velocity[:, 0])
            into_ice = snowfall.sum(-1, keepdim=True) * exchange.precipitation_velocity - (
                exchange.vapor[:, 1:, None] * exchange.vapor_velocity[:, 1:]
            ).sum(1)
        else:
            into_ocean = -exchange.tile_water_impulse[:, 0]
            into_ice = -exchange.tile_water_impulse[:, 1:].sum(1)
        Iw, Ii = (self.wind.transpose((A * x)[:, None]) for x in (into_ocean, into_ice))
        Jw, Ji = (
            self.wind.transpose((-A * x)[:, None])
            for x in (exchange.stress[:, 0], exchange.stress[:, 1:].sum(1))
        )
        domain = H.model.ocean.domain
        if domain is not None:
            Iw, Ii, Jw, Ji = (domain.apply_edge(v) for v in (Iw, Ii, Jw, Ji))
        mechanical = H.model.energy.base.mechanical
        M0, M1 = mechanical.metric(s)[:, :1], mechanical.metric(trial)[:, :1]
        N0, N1 = H.metric(old), H.metric(candidate.coupled)
        # Where the last ice disappears, the underlying liquid receives the
        # remaining edge momentum and the tile stress impulse. Include both
        # in the receiver reports and compute stress work on its finite mass.
        vacated = (N0 > 0) & (N1 == 0)
        if vacated.any():
            residual_ice = torch.where(vacated, N0 * ice.velocity + Ii, 0.)
            Iw = Iw + residual_ice
            Ii = torch.where(vacated, -N0 * ice.velocity, Ii)
            Jw = Jw + torch.where(vacated, Ji, 0.)
            Ji = torch.where(vacated, 0., Ji)
        pw, pi = M0 * s.u_e[:, :1] + Iw, N0 * ice.velocity + Ii
        if ((N1 == 0) & ((pi + Ji) != 0)).any():
            raise ValueError("nonzero momentum enters an empty ice edge")
        uw, ui = pw / safe(M1), pi / safe(N1)
        # Integrate the prescribed interval impulse at fixed post-mass-exchange
        # geometry. Each kick pays its finite midpoint work. Reciprocal drag
        # transfers the dissipated kinetic energy to the native ocean TKE.
        steps = self.ice_stress_substeps or 1
        jw, ji = Jw / steps, Ji / steps
        dw, di = jw / safe(M1), ji / safe(N1)
        stress_ke = torch.zeros_like(jw)
        if return_midpoints:
            water_mid = torch.zeros_like(jw)
            ice_mid = torch.zeros_like(ji)
        coupled = candidate.coupled
        for step in range(steps):
            if return_midpoints:
                water_mid = water_mid + (uw + 0.5 * dw) / steps
                ice_mid = ice_mid + (ui + 0.5 * di) / steps
            stress_ke = stress_ke + ((uw + 0.5 * dw) * jw + (ui + 0.5 * di) * ji)
            uw1 = uw + dw
            ui1 = torch.where(N1 > 0, ui + di, 0.0)
            trial = trial.with_tensors(torch.cat((uw1, s.u_e[:, 1:]), -1), h, temp_h, s.salt_h, s.tracer_h)
            coupled = replace(coupled, ice=replace(ice1, velocity=ui1),
                              ocean=replace(coupled.ocean, ocean=trial))
            if self.ice_stress_substeps:
                # The first exchange establishes post-mass geometry. TKE is
                # accumulated locally and does not feed drag. Refresh it and
                # the full state on the last step for the surface energy solve.
                coupled, _ = self.snow.coupled.drag_step(
                    coupled, exchange.dt / steps, velocities_only=0 < step < steps - 1
                )
                uw1, ui1 = coupled.ocean.ocean.u_e[:, :1], coupled.ice.velocity
            uw, ui = uw1, ui1
        candidate = replace(candidate, coupled=coupled)
        work = (
            ConstantDensityEnergy.interpolation_transpose(mesh, stress_ke)[:, 0]
            / A[:, 0]
        )
        exchange = exchange.with_stress_work(-work)
        residual = (
            M1 * uw1
            - M0 * s.u_e[:, :1]
            + N1 * ui1
            - N0 * ice.velocity
            - Iw
            - Ii
            - Jw
            - Ji
        )
        result = candidate, exchange, (Iw + Jw, Ii + Ji, residual)
        if return_midpoints:
            # A vacated ice edge gave its whole impulse to liquid.
            return *result, (water_mid, torch.where(vacated, water_mid, ice_mid))
        return result

    def finish(self, initial, candidate, exchange, impulses, *, storage_change=None, runoff=None, runoff_energy=None):
        H = self.H
        s = candidate.coupled.ocean.ocean
        A = s.mesh.cell_area
        before, provisional = H.terms(initial.coupled), H.terms(candidate.coupled)
        change = sum(provisional[k] - before[k] for k in before) / A
        storage = torch.zeros_like(change) if storage_change is None else storage_change
        target = exchange.surface_energy
        if runoff_energy is not None:
            target = target + runoff_energy
        thermal = target - change - storage
        mass_area = H.model.energy.mass_area(s)
        subsurface = seabed = None
        if self.penetrating_shortwave is None:
            mass = mass_area * s.h[:, :1]
            specific = torch.cat(
                ((A * thermal)[:, None] / safe(mass), torch.zeros_like(s.h[:, 1:])), 1
            )
        else:
            if exchange.tile_shortwave is None:
                raise ValueError("penetrating sunlight requires the shared tile shortwave budget")
            if self.penetrating_shortwave.bottom != "absorb":
                raise ValueError("coupled ocean requires local absorption at the seabed")
            # The cached, post-albedo open-water amount already occurs in
            # thermal. Transfer only the part crossing the first interface.
            # This preserves all ice, land, freshwater and mechanical terms.
            light, seabed = self.penetrating_shortwave.shortwave_profile(s.h, exchange.tile_shortwave[:, 0])
            subsurface = light[:, 1:].sum(-1)
            layers = torch.cat(((thermal - subsurface)[:, None], light[:, 1:]), 1)
            specific = A[:, None] * layers / safe(mass_area * s.h)
        end, _, _ = RoquetWorkspace(H.model.ocean, s).heat(
            s, s, specific, allow_cooling=True
        )
        result = replace(
            candidate,
            coupled=replace(
                candidate.coupled, ocean=replace(candidate.coupled.ocean, ocean=end)
            ),
        )
        self.snow.check(result)
        after = H.terms(result.coupled)
        error = (
            sum(after[k] - before[k] for k in before) / A
            + storage
            - target
        )
        scale = (
            sum(v.abs() for v in before.values()) / A + target.abs()
        )
        if (
            not torch.isfinite(error).all()
            or (
                error.abs() > 2048 * torch.finfo(A.dtype).eps * scale.clamp_min(1)
            ).any()
        ):
            raise FloatingPointError("shared boundary energy solve failed")
        s0 = initial.coupled.ocean.ocean
        water = (
            s.column.rho0 * (end.h - s0.h).sum(-1)
            + (H.mass(result.coupled) - H.mass(initial.coupled))[:, 0]
            + exchange.water
        )
        if runoff is not None:
            water = water - runoff
        Iw, Ii, momentum = impulses
        return result, SurfaceReport(error, water, momentum, thermal, Iw, Ii,
                                     subsurface_shortwave=subsurface, seabed_shortwave=seabed)
