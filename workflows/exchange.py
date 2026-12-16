"""One interval-integrated atmosphere/surface contract, outside all packages.

Cell-area amounts, SI units. Positive turbulent transfers enter the atmosphere;
precipitation and bottom radiation enter the surface. No component recomputes a
flux or chooses its own water enthalpy. The producer owns the interval.
"""

from dataclasses import dataclass, field, replace
import math
import torch
from vfs.geometry.exchange_grid import ExchangeGrid


@dataclass(frozen=True)
class SurfaceTiles:
    """One stationary surface per cell, or open water then two ice categories.

    Fractions [cell,tile]; temperature K; albedo [cell,tile]; Cartesian velocity.
    The caller explicitly supplies ice skin temperatures (no hidden heat model).
    """

    fraction: torch.Tensor
    temperature: torch.Tensor
    velocity: torch.Tensor
    albedo: torch.Tensor

    frozen_mass: torch.Tensor | None = field(default=None, kw_only=True)  # kg/m² of cell, includes snow

    tile_count = 3

    def validate(self, mesh):
        self._validate(mesh.cell_area, mesh.cell_xyz)

    def _validate(self, ref, centers):
        count = self.tile_count
        for name in ("fraction", "temperature", "albedo", "velocity"):
            x = getattr(self, name)
            shape = (len(ref), count, 3) if name == "velocity" else (len(ref), count)
            if (
                x.shape != shape
                or x.dtype != ref.dtype
                or x.device != ref.device
                or not torch.isfinite(x).all()
            ):
                raise ValueError("invalid surface tile " + name)
        if self.frozen_mass is not None:
            m = self.frozen_mass
            if (count != 3 or m.shape != self.fraction[:, 1:].shape or m.dtype != ref.dtype
                    or m.device != ref.device or not torch.isfinite(m).all() or (m < 0).any()
                    or ((self.fraction[:, 1:] == 0) & (m != 0)).any()):
                raise ValueError("invalid frozen tile mass")
        eps = torch.finfo(ref.dtype).eps
        if (self.fraction < 0).any() or (
            (self.fraction.sum(-1) - 1).abs() > 32 * eps
        ).any():
            raise ValueError("surface fractions must be nonnegative and sum to one")
        if (self.temperature <= 0).any() or (
            (self.albedo < 0) | (self.albedo > 1)
        ).any():
            raise ValueError("invalid skin temperature or albedo")
        radial = (self.velocity * centers[:, None]).sum(-1)
        if (radial.abs() > 128 * eps * self.velocity.abs().amax(-1).clamp_min(1)).any():
            raise ValueError("surface velocity must be tangent")


@dataclass(frozen=True)
class OverlapTiles(SurfaceTiles):
    """Per-link water or land and two ice categories, in the local air frame."""
    grid: ExchangeGrid
    land: torch.Tensor | None = None
    roughness: torch.Tensor | None = None
    availability: torch.Tensor | None = None
    supply: torch.Tensor | None = None

    @classmethod
    def gather(cls, grid, tiles):
        tiles.validate(grid.surface)
        j = grid.j
        # Each link can consume its own share of the frozen stock. Account
        # for the last few ulps of geometric quadrature in this hard bound.
        coverage = grid.surface_mean(torch.ones_like(grid.area))
        stock = tiles.frozen_mass / coverage[:, None]
        boundary = {}
        if hasattr(tiles, "land"):
            # A dry cell can meet several atmospheric columns. Each may
            # evaporate only its overlap share of the initial water store.
            boundary = dict(land=tiles.land[j], roughness=tiles.roughness[j],
                            availability=tiles.availability[j], supply=(tiles.supply / coverage)[j])
        return cls(tiles.fraction[j], tiles.temperature[j], grid.to_air(tiles.velocity[j]),
                   tiles.albedo[j], grid, frozen_mass=stock[j], **boundary)

    def validate(self, mesh):
        if mesh is not self.grid.air:
            raise ValueError("overlap tiles belong to a different atmospheric grid")
        self._validate(self.grid.area, mesh.cell_xyz[self.grid.i])


@dataclass(frozen=True)
class Exchange:
    """Immutable record of integrated amounts; tensors must not be mutated.

    vapor/sensible [cell,tile] kg/m2 and J/m2; stress [cell,tile,xyz] N s/m2;
    rain/snow [C] kg/m2. Energy terms [C] J/m2 use the atmospheric mixture
    reference. Water impulse is [C,3] kg m/s/m2. Stress work is positive into
    air and is finalized by the recipient's finite midpoint mechanical work.
    """

    dt: int
    start_seconds: int
    vapor: torch.Tensor
    rain: torch.Tensor
    snow: torch.Tensor
    sensible: torch.Tensor
    stress: torch.Tensor
    vapor_velocity: torch.Tensor | None
    precipitation_velocity: torch.Tensor | None
    terms: dict
    sw_surface: torch.Tensor
    lw_surface: torch.Tensor
    toa: torch.Tensor
    surface_thermal: torch.Tensor | None = None  # [C,3], J/m2; no mechanical work

    snow_fraction: torch.Tensor | None = None  # precipitation footprint after a tile is exhausted
    tile_shortwave: torch.Tensor | None = None  # [C,tile] absorbed sunlight, J/m² of cell
    # Net water mass can vanish even with nonzero impulse. Reduced records
    # retain that impulse by tile in place of any effective donor velocities.
    tile_water_impulse: torch.Tensor | None = None

    def validate(self, mesh):
        ref = mesh.cell_area
        c = len(ref)
        if (
            isinstance(self.dt, bool)
            or not isinstance(self.dt, int)
            or self.dt <= 0
            or not isinstance(self.start_seconds, int)
            or self.start_seconds < 0
        ):
            raise ValueError("invalid exchange interval")
        if self.vapor.ndim != 2 or self.vapor.shape[1] not in (1, 3):
            raise ValueError("invalid exchange tile count")
        count = self.vapor.shape[1]
        if self.tile_water_impulse is None:
            momentum = (("vapor_velocity", (c, count, 3)), ("precipitation_velocity", (c, 3)))
        else:
            if self.vapor_velocity is not None or self.precipitation_velocity is not None:
                raise ValueError("ambiguous water impulse")
            momentum = (("tile_water_impulse", (c, count, 3)),)
        for name, shape in (
            ("vapor", (c, count)),
            ("sensible", (c, count)),
            ("stress", (c, count, 3)),
            *momentum,
            *((k, (c,)) for k in ("rain", "snow", "sw_surface", "lw_surface", "toa")),
        ):
            x = getattr(self, name)
            if (
                not isinstance(x, torch.Tensor)
                or x.shape != shape
                or x.dtype != ref.dtype
                or x.device != ref.device
                or not torch.isfinite(x).all()
            ):
                raise ValueError("invalid exchange field " + name)
        if (self.rain < 0).any() or (self.snow < 0).any():
            raise ValueError("negative precipitation")
        keys = {
            "sensible",
            "vapor_enthalpy",
            "rain_enthalpy",
            "snow_enthalpy",
            "water_potential",
            "water_kinetic",
            "radiation",
            "stress_work",
        }
        if set(self.terms) != keys:
            raise ValueError("incomplete exchange energy ledger")
        for x in self.terms.values():
            if (
                x.shape != ref.shape
                or x.dtype != ref.dtype
                or x.device != ref.device
                or not torch.isfinite(x).all()
            ):
                raise ValueError("invalid exchange energy ledger")
        eps = torch.finfo(ref.dtype).eps
        if self.tile_shortwave is not None:
            x = self.tile_shortwave
            if (x.shape != self.vapor.shape or x.dtype != ref.dtype or x.device != ref.device
                    or not torch.isfinite(x).all()
                    or ((x.sum(1) - self.sw_surface).abs() > 32 * eps * self.sw_surface.abs().clamp_min(1)).any()):
                raise ValueError("invalid shortwave partition over surface tiles")
        if self.snow_fraction is not None:
            f = self.snow_fraction
            if (f.shape != self.vapor.shape or f.device != ref.device or f.dtype != ref.dtype
                    or not torch.isfinite(f).all() or (f < 0).any()
                    or ((f.sum(-1) - 1).abs() > 32 * eps).any()):
                raise ValueError("invalid precipitation tile fractions")
        if self.surface_thermal is not None:
            x = self.surface_thermal
            if (
                x.shape != (c, count)
                or x.dtype != ref.dtype
                or x.device != ref.device
                or not torch.isfinite(x).all()
            ):
                raise ValueError("invalid tiled surface thermal energy")
        for x in (self.stress, *(getattr(self, name) for name, _ in momentum)):
            radial = (x * (mesh.cell_xyz if x.ndim == 2 else mesh.cell_xyz[:, None])).sum(-1)
            if (radial.abs() > 128 * eps * x.abs().amax(-1).clamp_min(1)).any():
                raise ValueError("exchange vectors must be tangent")

    @property
    def water(self):
        return self.vapor.sum(-1) - self.rain - self.snow

    @property
    def water_impulse(self):
        if self.tile_water_impulse is not None:
            return self.tile_water_impulse.sum(1)
        return (self.vapor[..., None] * self.vapor_velocity).sum(1) - (
            self.rain + self.snow
        )[:, None] * self.precipitation_velocity

    @property
    def atmosphere_energy(self):
        return sum(self.terms.values())

    @property
    def surface_energy(self):
        return self.toa - self.atmosphere_energy

    def with_stress_work(self, into_air):
        if into_air.shape != self.toa.shape or not torch.isfinite(into_air).all():
            raise ValueError("finite cell stress work required")
        return replace(self, terms={**self.terms, "stress_work": into_air})

    @classmethod
    def from_am2(cls, adapter, state, dt, column, out, tiles):
        tiles.validate(adapter.model.mesh)
        if not math.isfinite(dt) or dt <= 0 or not float(dt).is_integer():
            raise ValueError("positive integer exchange interval required")
        grid = tiles.grid if isinstance(tiles, OverlapTiles) else None
        def gather(value):
            return value[grid.i] if grid is not None else value

        f = out["link_fluxes"] if grid is not None else out["tile_fluxes"]
        if any(f[key].shape != tiles.fraction.shape for key in ("flux_q", "flux_t", "flux_u", "flux_v")):
            raise ValueError("fluxes and surface tiles must have the same shape")
        vapor, sensible = dt * f["flux_q"], dt * f["flux_t"]
        snow_fraction = None
        if "ice_sublimation_limited" in out:
            # Install the exact integrated stock used in the column solve. A
            # rate round-trip can leave a phantom tile with finite stress.
            vapor = torch.cat((vapor[:, :1], torch.where(
                out["ice_sublimation_limited"], tiles.frozen_mass, vapor[:, 1:])), -1)
            # Moist physics diagnoses snowfall after the surface solve. Send
            # snow on an exhausted category to the newly exposed ocean with
            # its own solid enthalpy and precipitation momentum.
            gone = out["ice_sublimation_limited"]
            ice = tiles.fraction[:, 1:]
            exposed = torch.where(gone, ice, 0.).sum(-1, keepdim=True)
            snow_fraction = torch.cat((tiles.fraction[:, :1] + exposed,
                                       torch.where(gone, 0., ice)), -1)
        rain, snow = dt * gather(out["lprec"]), dt * gather(out["fprec"])
        if (rain < 0).any() or (snow < 0).any():
            raise ValueError("precipitation must be nonnegative")
        m = adapter.mapping
        stress = dt * (
            f["flux_u"][..., None] * gather(m.east)[:, None]
            + f["flux_v"][..., None] * gather(m.north)[:, None]
        )
        va = gather(m.vector(state.atmosphere.u_e)[:, -1])
        vv = torch.where((vapor >= 0)[..., None], tiles.velocity, va[:, None])
        Ta = gather(column["T"][:, -1])
        Tv = torch.where(vapor >= 0, tiles.temperature, Ta[:, None])
        th = adapter.model.dynamics.thermodynamics
        hv = th.L_v_ref + th.cp_v * (Tv - th.T_ref)
        hl = th.cp_l * (Ta - th.T_ref)
        hi = -th.L_f_ref + th.cp_i * (Ta - th.T_ref)
        zero = torch.zeros_like(rain)
        sw, lw, toa = zero, zero, zero
        r = out["radiation"]
        if r is not None:
            # Use the SAME cached interface fluxes used by the air ledger.
            # Re-emitting sigma*T_current**4 between radiation calls breaks it.
            sw = dt * gather(r["dfsw"][:, -1] - r["ufsw"][:, -1])
            lw = -dt * gather(r["flxnet"][:, -1])
            toa = dt * gather(r["dfsw"][:, 0] - r["ufsw"][:, 0] - r["flxnet"][:, 0])
        phi = torch.as_tensor(
            state.atmosphere.column.phi_s, dtype=rain.dtype, device=rain.device
        )
        if grid is not None:
            phi = gather(phi.expand_as(out["lprec"]))
        terms = dict(
            sensible=sensible.sum(-1),
            vapor_enthalpy=(vapor * hv).sum(-1),
            rain_enthalpy=-rain * hl,
            snow_enthalpy=-snow * hi,
            water_potential=(vapor.sum(-1) - rain - snow) * phi,
            water_kinetic=(0.5 * vapor * vv.square().sum(-1)).sum(-1)
            - 0.5 * (rain + snow) * va.square().sum(-1),
            radiation=toa - sw - lw,
            stress_work=(stress * tiles.velocity).sum((1, 2)),
        )
        # Partition the SAME cached net radiation, preserving its cell sum.
        # SW follows tile absorptivity; LW uses unit emissivity and a common
        # downward flux inferred from that cached net. This is a mosaic closure,
        # not three independently calculated atmospheric radiation columns.
        absorption = tiles.fraction * (1 - tiles.albedo)
        denom = absorption.sum(-1, keepdim=True)
        if grid is not None:
            denom = gather(grid.air_mean(denom))
        weights = torch.where(
            denom > 0, absorption / denom.clamp_min(1e-300), tiles.fraction
        )
        tile_shortwave = sw[:, None] * weights
        if grid is not None and r is not None:
            # Repartition one cached column net. Infer a common downward
            # longwave flux, then subtract each link's local emission.
            sw = tile_shortwave.sum(-1)
            local = (tiles.fraction * (5.670374419e-8 * tiles.temperature**4)).sum(-1)
            lw = lw + dt * (gather(grid.air_mean(local)) - local)
            terms["radiation"] = toa - sw - lw
        thermal = tile_shortwave + lw[:, None] * tiles.fraction
        if r is not None:
            emission = 5.670374419e-8 * tiles.temperature**4
            thermal = thermal + dt * tiles.fraction * (
                (tiles.fraction * emission).sum(-1, keepdim=True) - emission
            )
        thermal = thermal - sensible - vapor * hv
        # Rain drains through ice. Snow is intercepted by each tile.
        footprint = tiles.fraction if snow_fraction is None else snow_fraction
        thermal = thermal + snow[:, None] * footprint * hi[:, None]
        rain_heat = torch.cat(((rain * hl)[:, None], torch.zeros_like(thermal[:, 1:])), -1)
        thermal = thermal + rain_heat
        return cls(
            int(dt),
            state.time_seconds,
            vapor,
            rain,
            snow,
            sensible,
            stress,
            vv,
            va,
            terms,
            sw,
            lw,
            toa,
            thermal,
            snow_fraction,
            tile_shortwave,
        )
