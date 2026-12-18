"""Read one campaign file at a time and retain native diagnostics and coverage."""

import json
import re
from collections import Counter

import cftime
import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

from ..climate import DAY, open_state
from .fields import DEPTH, LAT, LON, PRESSURE, Grid, div

MAP_UNITS = {
    "upper100_u": "m s-1",
    "upper100_v": "m s-1",
    "snapshot_sst": "degC",
    "snapshot_sst_departure": "degC",
    "sst_above_freezing": "degC",
    "ice_concentration": "1",
    "ice_volume_per_area": "m",
    "land_skin_K": "K",
    "soil_water_kg_m2": "kg m-2",
    "land_snow_kg_m2": "kg m-2",
    "sst": "degC",
    "precipitation": "mm day-1",
    "evaporation": "mm day-1",
    "p_minus_e": "mm day-1",
    "uos": "m s-1",
    "vos": "m s-1",
}
SECTION_DIMS = {
    "air_temperature": ("lat_band", "pressure_hpa"),
    "eastward_wind": ("lat_band", "pressure_hpa"),
    "pacific_temperature": ("pacific_lon", "depth_m"),
    "peak_wind_profile": ("air_level",),
    "peak_pressure_profile": ("air_level",),
}
SECTION_UNITS = {
    "air_temperature": "K",
    "eastward_wind": "m s-1",
    "pacific_temperature": "degC",
    "peak_wind_profile": "m s-1",
    "peak_pressure_profile": "hPa",
}


def catalog(directory, prefix):
    files = {}
    for path in directory.glob(prefix + "_*.nc"):
        try:
            t = int(path.stem.split("_")[-1])
        except ValueError as err:
            raise ValueError(f"Expected campaign filename with integer model seconds: {path}") from err
        if t in files:
            raise ValueError(f"Duplicate output time {t}: {files[t]} and {path}")
        files[t] = path
    return dict(sorted(files.items()))


def state_support(times, index, start, end):
    """Nearest-sample supports, capped at half the scheduled spacing on each side."""
    t = times[index]
    pre = (DAY / 4 if t <= 14 * DAY else DAY) / 2
    post = (DAY / 4 if t < 14 * DAY else DAY) / 2
    left = max(t - pre, (t + times[index - 1]) / 2) if index else t - pre
    right = min(t + post, (t + times[index + 1]) / 2) if index + 1 < len(times) else t + post
    return max(start, left), min(end, right)


class Months:
    """Split bounded means at CF calendar month boundaries (including Julian leap years)."""

    def __init__(self, clock):
        self.units, self.calendar = clock
        self.data = {}
        self.coverage = Counter()

    def add(self, kind, left, right, fields):
        while left < right:
            dt = cftime.num2date(left, self.units, self.calendar)
            key = f"{dt.year:04}-{dt.month:02}"
            year, month = (dt.year + 1, 1) if dt.month == 12 else (dt.year, dt.month + 1)
            next_month = cftime.date2num(
                cftime.datetime(year, month, 1, calendar=self.calendar), self.units, self.calendar
            )
            stop = min(right, next_month)
            weight = stop - left
            self.coverage[key, kind] += weight
            bucket = self.data.setdefault(key, {})
            for name, x in fields.items():
                if name not in bucket:
                    bucket[name] = (np.zeros_like(x, dtype=float), np.zeros_like(x, dtype=float))
                total, valid = bucket[name]
                good = np.isfinite(x)
                total += np.where(good, x, 0.0) * weight
                valid += good * weight
            left = stop

    def dataset(self, coords):
        months = sorted(self.data)
        ds = xr.Dataset(coords={"month": months, **coords})
        names = sorted({k for bucket in self.data.values() for k in bucket})
        for kind in ["snapshot", "surface"]:
            ds[kind + "_coverage_days"] = (
                "month",
                [self.coverage[m, kind] / DAY for m in months],
                {"units": "days"},
            )
        for name in names:
            template = next(b[name][0] for b in self.data.values() if name in b)
            zero = np.zeros_like(template)
            totals, valid = zip(*(self.data[m].get(name, (zero, zero)) for m in months))
            dims = ("month", *SECTION_DIMS.get(name, ("cell",)))
            ds[name] = (
                dims,
                div(np.array(totals), np.array(valid)),
                {"units": (MAP_UNITS | SECTION_UNITS)[name]},
            )
            ds[name + "_valid_days"] = (dims, np.asarray(valid) / DAY, {"units": "days"})
        for dim, values, units in [
            ("lat_band", LAT, "degrees_north"),
            ("pressure_hpa", PRESSURE, "hPa"),
            ("pacific_lon", LON, "degrees_east"),
            ("depth_m", DEPTH, "m"),
        ]:
            if dim in ds.dims:
                ds.coords[dim] = (dim, values, {"units": units})
        ds.attrs.update(clock_units=self.units, calendar=self.calendar)
        return ds


def diagnostics(run, start, end):
    if (run / "diagnostics.csv").is_file():
        df = pd.read_csv(run / "diagnostics.csv")
    elif (run / "diagnostics.nc").is_file():
        with xr.open_dataset(run / "diagnostics.nc", decode_times=False) as ds:
            df = ds.to_dataframe().reset_index().rename(columns={"time": "seconds"})
    else:
        return pd.DataFrame()
    df = df.sort_values("seconds").drop_duplicates("seconds", keep="last")
    df = df[df.seconds.between(start, end)].copy()
    df["day"] = df.seconds / DAY
    for col, rate in [
        ("numerical_energy_residual_J_m2", "numerical_rate_W_m2"),
        ("upstream_residual_J_m2", "upstream_rate_W_m2"),
    ]:
        if col in df:
            df[rate] = df[col].diff() / df.seconds.diff()
    return df


def extreme_events(df, files, grid):
    times = np.array(list(files))
    events = []
    for field, mode in [
        ("max_air_speed_m_s", "max"),
        ("max_ocean_speed_m_s", "max"),
        ("max_ice_speed_m_s", "max"),
        ("min_ocean_thickness_m", "min"),
        ("ice_mass_kg", "min"),
        ("ice_mass_kg", "max"),
        ("numerical_rate_W_m2", "absmax"),
    ]:
        if field not in df or not df[field].notna().any():
            continue
        x = df[field]
        i = x.idxmin() if mode == "min" else (abs(x) if mode == "absmax" else x).idxmax()
        row = df.loc[i]
        event = {"field": field, "statistic": mode, "day": row.day, "value": row[field]}
        if len(times):
            near = times[np.argmin(abs(times - row.seconds))]
            event.update(
                snapshot=files[near].name,
                snapshot_day=near / DAY,
                offset_hours=(near - row.seconds) / 3600,
            )
        if field == "max_ocean_speed_m_s" and "max_ocean_edge" in row and pd.notna(row.max_ocean_edge):
            edge = int(row.max_ocean_edge)
            event.update(edge=edge, level=row.get("max_ocean_level", np.nan))
            if grid is not None and 0 <= edge < len(grid.pairs):
                event.update(
                    latitude=grid.coords["edge_latitude"].values[edge],
                    longitude=grid.coords["edge_longitude"].values[edge],
                )
        events.append(event)
    return pd.DataFrame(events)


def run_evaluation(run, dest, start_day=None, end_day=None):
    files = catalog(run / "snapshots", "state")
    averages = catalog(run / "averages", "surface")
    full_diag = diagnostics(run, -np.inf, np.inf)
    times = sorted(set(files) | set(averages) | set(full_diag.get("seconds", [])))
    if not times:
        raise ValueError(f"No campaign snapshots, surface averages or diagnostics in {run}")
    # A run with just surface means begins at the first saved left bound.
    first = times[0]
    if averages:
        with netCDF4.Dataset(next(iter(averages.values()))) as first_file:
            first = min(first, float(first_file["time_bounds"][0, 0]))
    start = first if start_day is None else start_day * DAY
    end = times[-1] if end_day is None else end_day * DAY
    if not np.isfinite([start, end]).all() or start > end:
        raise ValueError("The start and end days must be finite and ordered")
    df = full_diag[full_diag.seconds.between(start, end)].copy() if not full_diag.empty else full_diag
    if len(df):
        # The first interval rate in a sliced window may start before that window.
        for col in ["numerical_rate_W_m2", "upstream_rate_W_m2"]:
            if col in df:
                df.loc[df.index[0], col] = np.nan
        df.to_csv(dest / "diagnostics.csv", index=False)
    months = None
    grid = None
    coords = {}
    clock = None
    identity = {}
    rows, sections, sample_times = [], [], []
    flux_source = "window means" if averages else "last coupling interval of each snapshot"
    last_flux_end = -np.inf
    flux_count = 0

    def check_clock(t, actual, attrs):
        nonlocal clock, months
        if actual != t:
            raise ValueError(f"Filename timestamp {t} differs from NetCDF time {actual}")
        new = (attrs.get("units"), attrs.get("calendar", "standard"))
        if not str(new[0]).startswith("seconds since "):
            raise ValueError(f"Expected campaign time in seconds; got {new}")
        if clock is None:
            clock, months = new, Months(new)
        elif new != clock:
            raise ValueError(f"Incompatible campaign clocks: {clock}, {new}")

    def check_geometry(get, attrs, names):
        for name in names:
            x = get(name)
            if name not in identity:
                identity[name] = np.asarray(x).copy()
            elif not np.array_equal(identity[name], x):
                raise ValueError(f"Incompatible campaign grid: {name}")
        for name in ["mesh_sha256", "geography_sha256"]:
            if name in attrs:
                if name in identity and identity[name] != attrs[name]:
                    raise ValueError(f"Incompatible campaign grid: {name}")
                identity[name] = attrs[name]

    def add_surface(left, right, field):
        nonlocal last_flux_end, flux_count
        if not np.isfinite([left, right]).all():
            return  # Day zero has no preceding interval.
        if right <= left or left < last_flux_end:
            raise ValueError(f"Invalid or overlapping surface interval {left} to {right}")
        last_flux_end = right
        left, right = max(start, left), min(end, right)
        if right <= left:
            return
        flux_count += 1
        data = {}
        for name in ["precipitation", "evaporation", "sst", "uos", "vos"]:
            values = field(name)
            if values is not None:
                data[name] = values * DAY if name in ["precipitation", "evaporation"] else values
        if "precipitation" in data and "evaporation" in data:
            data["p_minus_e"] = data["precipitation"] - data["evaporation"]
        months.add("surface", left, right, data)

    if averages:
        for t, path in averages.items():
            if t <= start:
                continue
            with netCDF4.Dataset(path) as ds:
                # Convert NetCDF fill values to NaN, as xarray does for snapshots.
                ds.set_always_mask(False)
                left, right = ds["time_bounds"][0]
                if left >= end:
                    break
                if right != t:
                    raise ValueError(f"{path}: window does not end at the file timestamp")
                check_clock(t, ds["time"][0], ds["time"].__dict__)
                names = ["cell_area", "latitude", "longitude", "land_mask"]
                check_geometry(lambda k: ds[k][:], ds.__dict__, names)
                if not coords:
                    coords = {k: ("cell", ds[k][:]) for k in names}
                add_surface(
                    left, right, lambda k: np.ma.filled(ds[k][0], np.nan) if k in ds.variables else None
                )
    all_t = list(files)
    for i, (t, path) in enumerate(files.items()):
        left, right = state_support(all_t, i, start, end)
        chosen = start <= t <= end
        # Snapshot flux bounds can extend into a selected window from the next file.
        if not chosen and right <= left and (averages or t < start or i and all_t[i - 1] >= end):
            continue
        with open_state(path) as state:
            check_clock(t, state.time.item(), state.time.attrs)
            check_geometry(
                lambda k: state[k].values,
                state.attrs,
                [
                    "cell_area",
                    "latitude",
                    "longitude",
                    "land_mask",
                    "cell_xyz",
                    "cells_on_edge",
                    "air_hybrid_a",
                    "air_hybrid_b",
                    "ocean_nominal_thickness",
                    "ocean_depth_m",
                ],
            )
            if grid is None:
                grid = Grid(state)
                coords = grid.coords
            if not averages and "surface_flux_time_bounds" in state:
                a, b = state.surface_flux_time_bounds.values
                if np.isfinite(b) and b != t:
                    raise ValueError(f"{path}: snapshot flux end differs from snapshot time")
                add_surface(
                    a,
                    b,
                    lambda k: (
                        state[k].values if k in ("precipitation", "evaporation") and k in state else None
                    ),
                )
            if chosen or right > left:
                series, maps, section = grid.snapshot(state)
                months.add(
                    "snapshot",
                    left,
                    right,
                    maps
                    | {
                        k: section[k]
                        for k in ("air_temperature", "eastward_wind", "pacific_temperature")
                    },
                )
                if chosen:
                    rows.append(dict(day=t / DAY, **series))
                    sections.append(section)
                    sample_times.append(t)
    metrics = pd.DataFrame(rows)
    if len(metrics):
        metrics.to_csv(dest / "snapshot_metrics.csv", index=False)
        data = xr.Dataset(
            coords={
                "time": ("time", sample_times, {"units": clock[0], "calendar": clock[1]}),
                "lat_band": LAT,
                "pressure_hpa": PRESSURE,
                "pacific_lon": LON,
                "depth_m": DEPTH,
            }
        )
        for k, dims in SECTION_DIMS.items():
            data[k] = (("time", *dims), np.stack([s[k] for s in sections]), {"units": SECTION_UNITS[k]})
        data.to_netcdf(
            dest / "sections.nc",
            engine="netcdf4",
            encoding={k: {"zlib": True, "complevel": 2} for k in data.data_vars},
        )
    monthly = months.dataset(coords) if months and months.data else xr.Dataset()
    if monthly.data_vars:
        monthly.attrs["surface_source"] = flux_source
        monthly.to_netcdf(
            dest / "monthly.nc",
            engine="netcdf4",
            encoding={k: {"zlib": True, "complevel": 2} for k in monthly.data_vars},
        )
    events = extreme_events(df, files, grid)
    if len(events):
        events.to_csv(dest / "events.csv", index=False)
    if df.empty and metrics.empty and not monthly.data_vars:
        raise ValueError("No records or covered intervals in the requested window")
    restarts = []
    log = run / "run.log"
    if log.is_file():
        with log.open(errors="replace") as stream:
            for line in stream:
                match = re.search(r"Resumed .* at day ([\d.]+)", line)
                if match and start / DAY <= float(match[1]) <= end / DAY:
                    restarts.append(float(match[1]))
    info = {
        "run": run.name,
        "start_day": start / DAY,
        "end_day": end / DAY,
        "diagnostic_records": len(df),
        "snapshots": len(metrics),
        "surface_intervals": flux_count,
        "surface_source": flux_source,
        "restarts": restarts,
        "calendar": clock[1] if clock else None,
    }
    for name in ["status", "configuration"]:
        path = run / (name + ".json")
        if path.is_file():
            saved = json.loads(path.read_text())
            info[name] = saved.get("status") if name == "status" else saved
    (dest / "coverage.json").write_text(json.dumps(info, indent=2) + "\n")
    return info, df, metrics, events, monthly
