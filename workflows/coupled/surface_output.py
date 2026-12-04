"""Cell-based surface fields from accepted coupling intervals, on the native grid."""
import numpy as np
import torch
import xarray as xr

from vfs.geometry.remap import _local_east_north_from_xyz

from .component_io import write_component_fields
from .grid_io import write_netcdf
from .state_io import array, attach_mesh_attributes

FLUX_ATTRS = {
    "precipitation": {"long_name": "Total surface precipitation (rain and snow)",
                      "standard_name": "precipitation_flux", "units": "kg m-2 s-1", "positive": "down"},
    "evaporation": {"long_name": "Net upward surface water vapor flux (includes sublimation and dew)",
                    "standard_name": "water_evaporation_flux", "units": "kg m-2 s-1", "positive": "up"},
}
SST_ATTRS = {"long_name": "Sea surface Conservative Temperature (top ocean layer, including under ice)",
             "units": "degC"}


def sea_surface_temperature(sea):
    ocean = sea.coupled.ocean.ocean
    h = ocean.h[:, 0]
    return ocean.temp_h[:, 0] / h.clamp_min(torch.finfo(h.dtype).tiny)


CURRENT_ATTRS = {
    name: {"long_name": f"{direction.capitalize()} current in the top ocean layer",
           "standard_name": f"{direction}_sea_water_velocity", "units": "m s-1"}
    for name, direction in (("uos", "eastward"), ("vos", "northward"))
}


def surface_currents(sea, domain):
    ocean = sea.coupled.ocean.ocean
    mesh = ocean.mesh
    normal = ocean.u_e[:, :1]
    if domain is not None:
        normal = torch.where(domain.wet_edge[:, None], normal, 0.)
    vector = mesh.cell_wind_vector(normal)[:, 0]
    east, north = _local_east_north_from_xyz(mesh.cell_xyz)
    return {"uos": (vector * east).sum(-1), "vos": (vector * north).sum(-1)}


def snapshot_fields(ds, sea, last, clock, domain=None):
    sst = array(sea_surface_temperature(sea))
    fields = {"sst": sst, **{k: array(v) for k, v in surface_currents(sea, domain).items()}}
    for name, attrs in {"sst": SST_ATTRS, **CURRENT_ATTRS}.items():
        ds[name] = (("time", "cell"), np.where(ds.land_mask.values, np.nan, fields[name])[None], attrs)
    for name, attrs in FLUX_ATTRS.items():
        rate = array(last[name]) / last["dt"] if last is not None else np.full_like(sst, np.nan)
        ds[name] = (("time", "cell"), rate[None], {**attrs, "cell_methods": "time: mean",
                    "comment": "Mean over the preceding coupling interval; see surface_flux_time_bounds."})
    end = int(ds.time.values[0])
    bounds = [end - last["dt"], end] if last is not None else [np.nan, np.nan]
    ds["surface_flux_time_bounds"] = (("time", "bounds"), [bounds], clock)


class SurfaceAverages:
    """Integrate accepted water transfers and linearly interpolated endpoint SST."""

    def __init__(self, period, start, saved=None):
        self.period = period
        self.start = start
        self.sums = {}
        self.last = None
        if saved:
            self.last = saved["last"]
            self.start = saved["start"]
            self.sums = saved["sums"]

    def pack(self):
        return dict(period=self.period, start=self.start, sums=self.sums, last=self.last)

    def accumulate(self, start, end, amounts, sst0, sst1, emit, *, currents=None):
        dt = end - start
        pos = start
        window_start, sums = self.start, self.sums.copy()
        while self.period and pos < end:
            boundary = (pos // self.period + 1) * self.period
            stop = min(end, boundary)
            span = stop - pos
            midpoint = ((pos - start) + (stop - start)) / (2 * dt)
            increments = {name: value * (span / dt) for name, value in amounts.items()}
            increments["sst"] = (sst0 + (sst1 - sst0) * midpoint) * span
            if currents is not None:
                before, after = currents
                for name, first in before.items():
                    increments[name] = (first + (after[name] - first) * midpoint) * span
            for name, value in increments.items():
                sums[name] = sums.get(name, 0) + value
            if stop == boundary:
                emit(window_start, stop, sums)
                window_start, sums = stop, {}
            pos = stop
        self.start, self.sums = window_start, sums
        self.last = dict(dt=dt, **amounts)

    def flush(self, end, emit):
        if self.sums:
            emit(self.start, end, self.sums)
        self.start = end
        self.sums = {}


def write_surface_mean(directory, grid, clock, start, end, sums, *, split=False):
    # Surface files need native horizontal topology but no subsurface columns.
    horizontal = {"cell", "edge", "vertex", "xyz", "pair", "max_vertices"}
    coords = {name: field for name, field in grid.coords.items() if set(field.dims) <= horizontal}
    ds = xr.Dataset(coords=coords, attrs={**grid.attrs, "vfs_format": "coupled_surface_mean_v1"})
    ds = ds.assign_coords(time=("time", [end], {**clock, "bounds": "time_bounds"}))
    ds["time_bounds"] = (("time", "bounds"), [[start, end]], clock)
    for name, attrs in {**FLUX_ATTRS, "sst": SST_ATTRS, **CURRENT_ATTRS}.items():
        if name in CURRENT_ATTRS and name not in sums:
            continue  # A partial window restored from an older checkpoint.
        mean = array(sums[name]) / (end - start)
        if name == "sst" or name in CURRENT_ATTRS:
            mean = np.where(ds.land_mask.values, np.nan, mean)
        ds[name] = (("time", "cell"), mean[None], {**attrs, "cell_methods": "time: mean"})
    attach_mesh_attributes(ds)
    path = directory / f"surface_{end:08d}.nc"
    if split:
        write_component_fields(path, ds)
    else:
        directory.mkdir(exist_ok=True)
        write_netcdf(path, ds)
