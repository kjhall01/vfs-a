"""Compare upper-ocean currents from native VFS shelf-campaign snapshots."""
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial import cKDTree

from vfs.geometry.mesh.grid import VoronoiMesh
from vfs.geometry.remap import _local_east_north_from_xyz
from vfs.ocean.domain import OceanDomain
from vfs.ocean.temperature.shelf_momentum import shelf_geometry
from workflows.coupled.device import initialization_dtype


def _weights(days, start, end):
    """Integrals of linear snapshot weights over a bracketed time window."""
    if len(days) < 2 or np.any(np.diff(days) <= 0):
        raise ValueError("Supply at least two distinct snapshots in time order")
    if not days[0] <= start < end <= days[-1]:
        raise ValueError(f"Days {start}–{end} need snapshots bracketing both endpoints")
    dt = np.diff(days)
    a = np.clip((start - days[:-1]) / dt, 0, 1)
    b = np.clip((end - days[:-1]) / dt, 0, 1)
    right = 0.5 * dt * (b*b - a*a)
    weights = np.zeros(len(days))
    weights[:-1] += dt * (b-a) - right
    weights[1:] += right
    return weights


def plot_upper_ocean(ds, windows=((90, 120), (120, 150)), depth=200., limit=.1):
    """Plot transport/thickness ratios. Open campaign snapshots with decode_times=False."""
    if depth <= 0 or limit <= 0:
        raise ValueError("depth and limit must be positive")
    if not ds.time.attrs.get("units", "").startswith("seconds since"):
        raise ValueError("Open the snapshots with decode_times=False for model-day windows")
    grid = ds.isel(time=0, drop=True)
    xyz = grid.cell_xyz.values
    with initialization_dtype(torch.float64):
        mesh = VoronoiMesh(len(xyz), generator_xyz=xyz, lloyd_iters=0,
                           radius=ds.attrs["sphere_radius_m"])
    # Match edges by their incident cells, including the stored normal orientation.
    cells = grid.cells_on_edge.values.astype(int)
    lookup = {tuple(sorted(pair)): i for i, pair in enumerate(cells)}
    pairs = mesh.cellsOnEdge.numpy()
    order = np.array([lookup[tuple(sorted(pair))] for pair in pairs])
    sign = torch.from_numpy(np.where(cells[order, 0] == pairs[:, 0], 1., -1.))
    wet = ~grid.land_mask.values.astype(bool)
    domain = OceanDomain(mesh, torch.from_numpy(wet),
                         depth=torch.from_numpy(np.where(wet, grid.ocean_depth_m.values, 1.)))
    domain.set_active_layers(torch.from_numpy(grid.ocean_reference_thickness.values > 0))
    weights = np.array([_weights(ds.time.values / 86400., *window) for window in windows])
    transport = torch.zeros((len(windows), mesh.nEdges), dtype=torch.float64)
    thickness = torch.zeros_like(transport)
    for i in np.flatnonzero(weights.any(axis=0)):
        h = torch.as_tensor(ds.ocean_thickness.isel(time=i).values, dtype=torch.float64)
        u = torch.as_tensor(ds.ocean_normal_wind.isel(time=i).values[order]) * sign[:, None]
        opening = shelf_geometry(SimpleNamespace(mesh=mesh, h=h), domain)[0]
        above = opening.cumsum(1) - opening
        band = torch.minimum(opening, (depth - above).clamp_min(0))
        w = torch.from_numpy(weights[:, i, None])
        transport += w * torch.where(band > 0, band * u, 0.).sum(1)
        thickness += w * band.sum(1)
    edge_mean = torch.where(thickness > 0, transport / thickness, 0.)
    vec = mesh.cell_wind_vector(edge_mean[..., None]).squeeze(-2)
    east, north = _local_east_north_from_xyz(mesh.cell_xyz)
    u, v = ((vec * basis).sum(-1).numpy() for basis in (east, north))
    lon, lat = grid.longitude.values, grid.latitude.values
    area = grid.cell_area.values
    gx, gy = np.meshgrid(np.arange(-179.5, 180), np.arange(-89.5, 90))
    def nearest(x, y):
        x, y = np.deg2rad(x), np.deg2rad(y)
        points = np.stack([np.cos(y)*np.cos(x), np.cos(y)*np.sin(x), np.sin(y)], -1)
        return tree.query(points)[1]
    tree = cKDTree(xyz)
    cell = nearest(gx, gy)
    bins = (np.arange(-180, 181, 5), np.arange(-90, 91, 5))
    x, y = np.meshgrid(bins[0][:-1]+2.5, bins[1][:-1]+2.5)
    def bin_sum(values):
        return np.histogram2d(lon[wet], lat[wet], bins=bins, weights=values[wet])[0].T
    bin_area = bin_sum(area)
    keep = (bin_area > 0) & wet[nearest(x, y)] & (np.abs(y) < 80)
    fig, axes = plt.subplots(len(windows), 1, squeeze=False, figsize=(12, 4*len(windows)),
                             layout="constrained")
    for j, (start, end) in enumerate(windows):
        ax = axes[j, 0]
        ax.set_facecolor("#cbc8c0")
        field = np.where(wet, u[j], np.nan)
        image = ax.pcolormesh(gx, gy, field[cell], cmap="RdBu_r", vmin=-limit, vmax=limit,
                              shading="nearest", rasterized=True)
        ub, vb = [bin_sum(area * component)[keep] / bin_area[keep] for component in (u[j], v[j])]
        # Correct arrow bearings on a longitude–latitude plot.
        arrows = ax.quiver(x[keep], y[keep], ub / np.cos(np.deg2rad(y[keep])), vb,
                           angles="xy", scale_units="xy", scale=.018, width=.0016)
        ax.quiverkey(arrows, .84, 1.04, .1, "0.1 m/s at equator", labelpos="E")
        ax.set(xlim=(-180, 180), ylim=(-85, 85), xlabel="Longitude (°)", ylabel="Latitude (°)")
        ax.set_title(f"Upper {depth:g} m   ·   Model days {start:g}–{end:g}", loc="left")
    fig.colorbar(image, ax=list(axes[:, 0]), label="Mean eastward current (m/s)", extend="both")
    return fig
