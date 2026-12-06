"""Prepare full-depth SODA4.15.2 ocean and sea-ice initial conditions for a VFS campaign.

Run from the root of a vfs-a checkout in the campaign environment. Requires
gsw in addition to the campaign dependencies. --help lists the inputs.
"""

import argparse
from dataclasses import replace
from datetime import date
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import gsw
import netCDF4
import numpy as np
from scipy.spatial import cKDTree
import torch

from workflows.coupled import campaign
from workflows.coupled.component_io import write_component_ic
from workflows.coupled.grid_io import atomic_path
from workflows.coupled.state_io import clock_attrs, grid_coordinates
from vfs.ice.ridging import CategoryIce, RidgingState
from vfs.ice.snow import SnowState
from vfs.ocean.temperature.shelf_momentum import shelf_geometry


def archive(component):
    grid = "OR" if component == "ocean" else "REG"
    return f"https://dsrs.atmos.umd.edu/DATA/SODA4.15.2_{grid}/{component}"


def source_file(cache, component, stamp):
    grid = "or" if component == "ocean" else "reg"
    name = f"soda4.15.2_5dy_{component}_{grid}_{stamp:%Y_%m_%d}.nc"
    path = cache / name
    if path.is_file():
        print(f"Using cached {name}", flush=True)
    else:
        print(f"Downloading {name}", flush=True)
        with atomic_path(path) as tmp:
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--retry",
                    "3",
                    "--output",
                    str(tmp),
                    f"{archive(component)}/{name}",
                ],
                check=True,
            )
            with netCDF4.Dataset(tmp) as ds:
                if len(ds.dimensions["time"]) != 1:
                    raise ValueError(f"Expected one five-day record in {name}")
    return path


def read(var, prefix, stride):
    # Reading contiguous planes is faster than strided HDF5 hyperslabs.
    plane = var[prefix + (slice(None), slice(None))]
    return np.ma.filled(plane[::stride, ::stride].astype(float), np.nan)


def sampled_levels(ds, stride):
    # Read the archive's compressed depth chunks once. Latitude bands bound
    # peak memory on the laptop, even though the native grid is 3600 x 2700.
    names = ("temp", "salt", "u", "v")
    chunk = ds["temp"].chunking()
    block = chunk[1] if isinstance(chunk, (list, tuple)) else 1
    nz, ny, nx = ds["temp"].shape[1:]
    band = max(stride, (300 // stride) * stride)
    for start in range(0, nz, block):
        stop = min(start + block, nz)
        fields = []
        for name in names:
            sampled = np.empty(
                (stop - start, len(range(0, ny, stride)), len(range(0, nx, stride))),
                dtype=np.float32,
            )
            for row in range(0, ny, band):
                data = ds[name][0, start:stop, row : row + band, :][
                    :, ::stride, ::stride
                ]
                offset = row // stride
                sampled[:, offset : offset + data.shape[1]] = np.ma.filled(data, np.nan)
            fields.append(sampled)
        yield from zip(*fields)


def sphere(lon, lat):
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    return np.stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), -1
    )


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-15)


class Bins:
    """Sample quadrature on the SODA grid, assigned to actual VFS Voronoi cells."""

    def __init__(self, ds, point, stride, target):
        self.lon = read(ds[f"geolon_{point}"], (), stride)
        self.lat = read(ds[f"geolat_{point}"], (), stride)
        self.xyz = sphere(self.lon, self.lat)
        self.weight = read(ds["area_t" if point == "t" else "area_u"], (), stride)
        self.assign(target)

    @classmethod
    def regular(cls, lon, lat, target):
        obj = cls.__new__(cls)
        x, y = np.meshgrid(lon, lat)
        obj.xyz = sphere(x, y)
        obj.weight = np.cos(np.deg2rad(y))
        obj.assign(target)
        return obj

    def assign(self, target):
        self.n = len(target)
        self.cell = (
            cKDTree(target).query(self.xyz.reshape(-1, 3))[1].reshape(self.weight.shape)
        )

    def mean(self, value, valid):
        mask = valid & np.isfinite(value) & (self.weight > 0)
        ids, w = self.cell[mask], self.weight[mask]
        total = np.bincount(ids, weights=w, minlength=self.n)
        amount = np.bincount(ids, weights=w * value[mask], minlength=self.n)
        return np.divide(amount, total, out=np.full(self.n, np.nan), where=total > 0)


def vectors(bins):
    # Geographic tangents of the native curvilinear velocity grid. Longitude
    # wraps at i boundaries. Use one-sided j derivatives at the tripolar fold.
    r = bins.xyz
    di = np.roll(r, -1, axis=1) - np.roll(r, 1, axis=1)
    ex = unit(di - r * (di * r).sum(-1, keepdims=True))
    ey = unit(np.cross(r, ex))
    dy = np.gradient(r, axis=0)
    ey *= np.where((dy * ey).sum(-1, keepdims=True) >= 0, 1.0, -1.0)
    return ex, ey


def fill_profiles(profiles, wet, xyz, z):
    available = np.isfinite(profiles)
    donor = wet & available.any(1)
    missing = wet & ~available.any(1)
    if not donor.any():
        raise ValueError("Source has no coverage of target wet cells")
    if missing.any():
        donor_ids = np.flatnonzero(donor)
        distance, idx = cKDTree(xyz[donor]).query(xyz[missing])
        print(
            f"Nearest profile for {missing.sum()} cells, max distance "
            f"{2*6371*np.arcsin(np.clip(distance.max()/2, 0, 1)):.0f} km",
            flush=True,
        )
        profiles[missing] = profiles[donor_ids[idx]]
    for c in np.flatnonzero(wet):
        ok = np.isfinite(profiles[c])
        profiles[c] = np.interp(z, z[ok], profiles[c, ok])
    profiles[~wet] = 0
    return profiles


def layer_means(profile, bounds, h):
    """Integrate piecewise-constant source layers over target thickness."""
    bottom = h.cumsum(1)
    top = bottom - h
    result = np.zeros_like(h)
    for k in range(len(bounds) - 1):
        lo = 0 if k == 0 else bounds[k]
        hi = np.inf if k == len(bounds) - 2 else bounds[k + 1]
        overlap = np.maximum(0, np.minimum(bottom, hi) - np.maximum(top, lo))
        result += profile[:, k, None] * overlap
    return np.divide(result, h, out=np.zeros_like(h), where=h > 0)


def dates(ds):
    t = ds["time"]
    vals = netCDF4.num2date(ds["time_bounds"][0], t.units, calendar=t.calendar)
    return tuple(v.isoformat() for v in vals)


def map_ocean(ds, xyz, dz, wet, stride, opening, left, right, normal, use_supported_ts):
    tracers = Bins(ds, "t", stride, xyz)
    velocity = Bins(ds, "c", stride, xyz)
    ex, ey = vectors(velocity)
    z = np.asarray(ds["st_ocean"][:])
    bounds = np.asarray(ds["st_edges_ocean"][:])
    if (len(bounds) != len(z) + 1 or not np.isfinite(bounds).all() or np.any(np.diff(bounds) <= 0)
            or not np.isfinite(z).all() or np.any(np.diff(z) <= 0)):
        raise ValueError("Invalid SODA vertical layer bounds")
    profiles = np.empty((5, len(xyz), len(z)))
    excluded_ts = 0
    for k, (pt, sp, u, v) in enumerate(sampled_levels(ds, stride)):
        depth = z[k]
        if k % 10 == 0:
            print(f"Mapping SODA level {k+1}/{len(z)} ({depth:.0f} m)", flush=True)
        ok = np.isfinite(pt) & np.isfinite(sp)
        if k == 0:
            surface_wet = ok.copy()
        p = gsw.p_from_z(-depth, tracers.lat)
        sa = gsw.SA_from_SP(sp, p, tracers.lon, tracers.lat)
        converted = gsw.CT_from_pt(sa, pt)
        if use_supported_ts:
            keep = ((sa > 0) & (sa < 42 - 1e-10)
                    & (converted >= -2.5 + 1e-10) & (converted <= 40 - 1e-10))
            excluded_ts += int((ok & ~keep).sum())
            ok = ok & keep
        profiles[0, :, k] = tracers.mean(converted, ok)
        profiles[1, :, k] = tracers.mean(sa, ok)
        vok = np.isfinite(u) & np.isfinite(v)
        for j in range(3):
            profiles[2 + j, :, k] = velocity.mean(
                ex[..., j] * u + ey[..., j] * v, vok
            )
    for profile in profiles:
        fill_profiles(profile, wet, xyz, z)
    ct, sa = [layer_means(a, bounds, dz) for a in profiles[:2]]
    if use_supported_ts:
        print(f"Excluded {excluded_ts} source T/S sample-level pairs before averaging")
    active = dz > 0
    for name, field, invalid in (
        ("Conservative Temperature (deg C)", ct, (ct < -2.5) | (ct > 40)),
        ("Absolute Salinity (g/kg)", sa, (sa <= 0) | (sa >= 42)),
    ):
        bad = active & (~np.isfinite(field) | invalid)
        if bad.any():
            ids = np.argwhere(bad)
            lo, hi = np.nanmin(field[active]), np.nanmax(field[active])
            for cell, level in ids[:8]:
                x, y, zc = xyz[cell]
                print(f"{name}: cell={cell}, level={level}, "
                      f"lon={np.degrees(np.arctan2(y,x)):.2f}, "
                      f"lat={np.degrees(np.arcsin(zc)):.2f}, value={field[cell,level]:.12g}")
            raise ValueError(f"{name}: {len(ids)} unsupported wet layers, range [{lo}, {hi}]. "
                             "Inspect source units and values; --use-supported-ts omits "
                             "unsupported source T/S pairs before remapping.")
    ue = np.zeros_like(opening)
    for j, profile in enumerate(profiles[2:]):
        ue += normal[:, j, None] * layer_means(
            (profile[left] + profile[right]) / 2, bounds, opening
        )

    return ct, sa, ue, tracers, surface_wet, bounds, excluded_ts


def map_ice(ice, tracers, surface_wet, xyz, wet, stride, receiver, dtype):
    # REG ice has geographic coordinates. Its open-water points may have
    # missing ice diagnostics. Resolve the coastline from native SODA T cells.
    icebins = Bins.regular(ice["xt"][::stride], ice["yt"][::stride], xyz)
    near = cKDTree(tracers.xyz.reshape(-1, 3)).query(icebins.xyz.reshape(-1, 3))[1]
    surface_wet = surface_wet.ravel()[near].reshape(icebins.weight.shape)
    conc = np.zeros_like(surface_wet, dtype=float)
    for k in range(len(ice.dimensions["ct"])):
        conc += np.nan_to_num(read(ice["cn"], (0, k), stride))
    valid_conc = (conc >= 0) & (conc <= 1.00001)
    conc = np.clip(conc, 0, 1)
    thick = np.nan_to_num(read(ice["hi"], (0,), stride))
    snow = np.nan_to_num(read(ice["hs"], (0,), stride))
    # hi and hs are means over ice. VFS counts snow as part of total solid.
    rho_i = receiver.H.slab.parameters.density
    rho_s = receiver.snow.parameters.density
    # SIS MI already includes both ice and snow per horizontal area.
    # Use that independently averaged inventory for the total. Use HS/HI
    # only to partition it, avoiding the product of two five-day means.
    solid = np.nan_to_num(read(ice["mi"], (0,), stride))
    if np.any(solid < 0) or np.any(snow < 0) or np.any(thick < 0):
        raise ValueError("Negative SODA solid inventory or thickness")
    snow_share = np.divide(
        snow * rho_s,
        thick * rho_i + snow * rho_s,
        out=np.zeros_like(snow),
        where=(thick + snow) > 0,
    )
    valid_ice = surface_wet & valid_conc & ((solid > 0) == (conc > 0))
    rejected_ice = int((surface_wet & ~valid_ice).sum())
    print(
        f"Excluded {rejected_ice} inconsistent ice samples of {surface_wet.sum()} wet samples"
    )
    if not valid_ice.any():
        raise ValueError("No consistent wet ice-grid samples")
    equivalent = np.divide(
        solid, rho_i * conc, out=np.zeros_like(solid), where=conc > 0
    )

    def surface_mean(value):
        a = icebins.mean(value, valid_ice)[:, None]
        return fill_profiles(a, wet, xyz, np.array([0.0]))[:, 0]

    areas, volumes, snows = [], [], []
    for members in ((equivalent > 0) & (equivalent < 0.7), equivalent >= 0.7):
        a = conc * members
        areas.append(surface_mean(a))
        volumes.append(surface_mean(a * equivalent))
        snows.append(surface_mean(solid * snow_share * members))
    area, volume, sm = [
        torch.as_tensor(np.stack(x, axis=1), dtype=dtype) for x in (areas, volumes, snows)
    ]
    return area, volume, sm, rejected_ice


def make(args):
    cfg = campaign.CampaignConfig(**campaign.read_config(args.config)).validate()
    # File preparation uses one CPU process and no compiled kernels.
    cfg = replace(
        cfg,
        device="cpu",
        compile=False,
        fixed_mesh_transport=False,
        resident_coupled=False,
        resident_atmosphere=False,
        continuity_halo=False,
    )
    cfg, xyz, info = campaign.load_mesh(cfg, args.mesh)
    geo = campaign.load_geography(args.geography, mesh_sha256=info["sha256"], xyz=xyz)
    if not cfg.partial_cell_layers:
        raise ValueError("This initializer targets the partial-cell Earth campaign")
    start = date(cfg.start_year, 1, 1)
    stamp = args.source_date or date(cfg.start_year, 1, 2)
    args.cache.mkdir(parents=True, exist_ok=True)
    paths = [source_file(args.cache, comp, stamp) for comp in ("ocean", "ice")]
    torch.set_num_threads(cfg.threads)
    adapter, air, receiver, original = campaign.build(
        cfg,
        args.source,
        None,
        smoke_no_radiation=True,
        generator_xyz=xyz,
        geography=geo,
    )
    adapter.campaign_mesh_sha256 = info["sha256"]
    mesh = adapter.model.mesh
    xyz = mesh.cell_xyz.numpy()
    wet = ~geo["land"]
    old = original.coupled.ocean.ocean
    h = old.column.layer_reference.clone()
    dz = (h * torch.as_tensor(wet)[:, None]).numpy()
    opening = shelf_geometry(old, receiver.H.model.ocean.domain, h=h)[0].numpy()
    left, right = mesh.cellsOnEdge.numpy().T
    normal = mesh.edge_normal.numpy()
    stride = args.stride
    with netCDF4.Dataset(paths[0]) as ds, netCDF4.Dataset(paths[1]) as ice:
        window = dates(ds)

        def center(d):
            t = d["time"]
            return netCDF4.num2date(t[0], t.units, calendar=t.calendar).isoformat()

        if (ds["time"].size != 1 or ice["time"].size != 1 or center(ds) != center(ice)
                or ("time_bounds" in ice.variables and dates(ice) != window)):
            raise ValueError("Ocean and ice must describe the same single SODA record")
        if not (
            window[0] <= start.isoformat() + "T00:00:00" < window[1]
        ):
            raise ValueError(f"Source windows must match and contain {start}: {window}")
        ct, sa, ue, tracers, surface_wet, bounds, excluded_ts = map_ocean(
            ds, xyz, dz, wet, stride, opening, left, right, normal, args.use_supported_ts
        )
        area, volume, sm, rejected_ice = map_ice(
            ice, tracers, surface_wet, xyz, wet, stride, receiver, h.dtype
        )

    def tensor(value):
        return torch.as_tensor(value, dtype=h.dtype)

    # Land padding follows the model's valid inactive-column convention.
    sal = np.where(dz > 0, sa, 34.0)
    ocean = receiver.H.model.state(
        u_e=tensor(ue),
        h=h,
        conservative_temperature=tensor(ct),
        absolute_salinity=tensor(sal),
        tracer=torch.ones_like(h)[..., None],
        tke=1e-4 * torch.as_tensor(wet)[:, None],
        eddy_energy=cfg.eddy_initial_energy_J_kg,
    )
    packice = CategoryIce(area, volume, torch.zeros((len(left), 1), dtype=h.dtype))
    coupled = RidgingState(ocean, packice)
    bare = SnowState(coupled, sm)
    sea = replace(
        receiver.snow.initialize(bare, cfg.ice_temperature_K), land=original.land
    )
    sea, _, _ = receiver.snow.phase_step(sea, 1, torch.zeros_like(area[:, :1]))
    receiver.check_geometry(adapter, air, sea)
    provenance = dict(
        sources=[f"{archive(c)}/{p.name}" for c, p in zip(("ocean", "ice"), paths)],
        source_bounds=window,
        excluded_ice_samples=rejected_ice,
        sample_stride=stride,
        excluded_thermohaline_source_samples=excluded_ts,
        use_supported_ts=args.use_supported_ts,
        depth_bounds_m=bounds.tolist(),
        ice_drift="from rest",
        sea_level="VFS reference thickness",
        grid=info["sha256"],
        geography=adapter.geography_hash,
    )
    identity = campaign.fingerprint(cfg, adapter, True, info["sha256"])
    grid = grid_coordinates(adapter, air, receiver, sea)
    grid.attrs["soda4_initialization"] = json.dumps(provenance)
    payload = campaign.pack(adapter, air, receiver, sea, identity, {})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        out = Path(tmp) / "initial.nc"
        write_component_ic(out, "ocean", payload, grid, clock_attrs(adapter))
        # Publish the finished file only if no other process has claimed this path.
        os.link(out, args.output)
    print(f"Wrote {args.output} for {start} using {window}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "mesh", "geography", "source", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--source-date",
        type=date.fromisoformat,
        help="SODA filename date (default Jan 2 of start year)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=4,
        help="sample every Nth native row and column; 1 uses all",
    )
    parser.add_argument("--use-supported-ts", action="store_true",
                        help="Exclude source CT/SA pairs outside the VFS domain before remapping")
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.suffix != ".nc" or args.stride < 1:
        parser.error("Give a new .nc output path and a positive stride")
    with torch.no_grad():
        make(args)


if __name__ == "__main__":
    main()
