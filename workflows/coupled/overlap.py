"""Collapse one interval of surface transfers onto two different native grids."""
from dataclasses import replace

import torch


def reduce_exchange(links, tiles, *, surface):
    """Sum the integrated products, including donor enthalpies and impulses.

    Precipitation inherits the parent air velocity. Rain always enters water.
    Snow follows the surviving tile footprint on each intersection.
    """
    grid = tiles.grid
    mean = grid.surface_mean if surface else grid.air_mean

    def vector_mean(x):
        return mean(grid.to_surface(x) if surface else x)

    footprint = tiles.fraction if links.snow_fraction is None else links.snow_fraction
    snowfall = links.snow[:, None] * footprint
    precip = torch.cat((links.rain[:, None] + snowfall[:, :1], snowfall[:, 1:]), 1)
    impulse = (links.vapor[..., None] * links.vapor_velocity
               - precip[..., None] * links.precipitation_velocity[:, None])
    # Snowfall need not be uniform over a fine cell. Store its actual shares
    # for the existing ice heat and mass solvers, including exposed water.
    captured = mean(snowfall)
    total = captured.sum(-1, keepdim=True)
    dry = mean(footprint)
    shares = torch.where(total > 0, captured, dry)
    shares = shares / shares.sum(-1, keepdim=True)
    return replace(
        links, vapor=mean(links.vapor), sensible=mean(links.sensible),
        rain=mean(links.rain), snow=mean(links.snow), snow_fraction=shares,
        stress=vector_mean(links.stress), tile_water_impulse=vector_mean(impulse),
        vapor_velocity=None, precipitation_velocity=None,
        terms={k: mean(v) for k, v in links.terms.items()},
        sw_surface=mean(links.sw_surface), lw_surface=mean(links.lw_surface),
        toa=mean(links.toa), surface_thermal=mean(links.surface_thermal),
        tile_shortwave=mean(links.tile_shortwave),
    )


def prepare_exchange(receiver, surface, native, tiles, links, out):
    """Apply native impulses once and charge the contributing air columns."""
    grid = tiles.grid
    air = reduce_exchange(links, tiles, surface=False)
    sea = reduce_exchange(links, tiles, surface=True)
    if "ice_sublimation_limited" in out:
        limited = out["ice_sublimation_limited"]
        # If every link spent its share, exhaust the category exactly. An
        # ulp of remaining ice with finite stress can create enormous speeds.
        exhausted = grid.surface_mean((~limited).to(grid.area)) == 0
        stock = native.frozen_mass
        spent = sea.vapor[:, 1:]
        if (spent - stock > 128 * torch.finfo(stock.dtype).eps * stock).any():
            raise FloatingPointError("overlap sublimation exceeds native ice supply")
        spent = torch.where(exhausted | (spent > stock), stock, spent)
        sea = replace(sea, vapor=torch.cat((sea.vapor[:, :1], spent), -1))
        out["ice_sublimation_withheld"] = grid.air_mean(out["ice_sublimation_withheld"])
        out["ice_sublimation_limited"] = grid.air_mean(limited.to(grid.area)) > 0

    candidate, sea, impulses, mid = receiver.prepare(surface, sea, native, return_midpoints=True)
    # Each link owns the work of its own impulse at the shared velocity
    # midpoint, even when multiple air columns force the same native edge.
    # The surface ledger keeps the Hamiltonian's native edge-to-cell split.
    water, ice = (grid.to_air(receiver.wind.vector(u)[:, 0][grid.j]) for u in mid)
    work = ((links.stress[:, 0] * water).sum(-1)
            + (links.stress[:, 1:].sum(1) * ice).sum(-1))
    if tiles.land is not None:
        work = torch.where(tiles.land, 0., work)
    air = air.with_stress_work(grid.air_mean(work))
    a, b = grid.air.cell_area, grid.surface.cell_area
    error = (a * air.terms["stress_work"]).sum() - (b * sea.terms["stress_work"]).sum()
    scale = (grid.area * work.abs()).sum().clamp_min(1.)
    if not torch.isfinite(error) or error.abs() > 2048 * torch.finfo(a.dtype).eps * scale:
        raise FloatingPointError("native and intersection stress work disagree")
    return candidate, air, sea, impulses


def exchange_budget(adapter, grid, air, sea, report):
    """Transfers measured on each native grid, before reducing state budgets.

    Test the boundary impulse against virtual solid rotations of each mesh.
    Work-adjoint transport does not imply exact angular impulse cancellation
    when the two edge sets have different lever arms. Exclude other AM2
    momentum tendencies, e.g. internal column transport and upper damping.
    """
    a, b = grid.air.cell_area, grid.surface.cell_area

    def difference(x, y):
        return ((a * x).sum() - (b * y).sum()) / a.sum()

    def angular(mesh, impulse):
        arm = torch.linalg.cross(mesh.edge_xyz, mesh.edge_normal) * mesh.radius
        return (arm * impulse).sum(0)

    stress = air.stress.sum(1)
    into_air = adapter.mapping.transpose((a[:, None] * (stress + air.water_impulse))[:, None])
    into_surface = report.ocean_impulse + report.ice_impulse
    if report.support_impulse is not None:
        # Include the stationary reaction on land and closed coastal faces.
        into_surface = into_surface + report.support_impulse
    torque = angular(grid.air, into_air) + angular(grid.surface, into_surface)
    norm = grid.air.radius * (into_air.abs().sum() + into_surface.abs().sum())
    return {
        "water_difference_kg_m2": difference(air.water, sea.water),
        "energy_difference_J_m2": difference(air.surface_energy, sea.surface_energy),
        "stress_work_difference_J_m2": difference(air.terms["stress_work"], sea.terms["stress_work"]),
        "shortwave_difference_J_m2": difference(air.sw_surface, sea.sw_surface),
        "axial_angular_impulse_kg_m2_s": torque[2],
        "angular_impulse_relative": torch.linalg.vector_norm(torque) / torch.where(norm > 0, norm, 1.),
    }
