"""Instantaneous native-grid campaign diagnostics."""
from pathlib import Path

import xarray as xr

from .component_io import write_component_fields
from .state_io import FIELDS, array, attach_mesh_attributes, clock_attrs, grid_coordinates
from .surface_output import snapshot_fields


def snapshot_path(seconds):
    return Path("snapshots") / f"state_{seconds:08d}.nc"


def snapshot(directory, adapter, air, receiver, sea, *, last_flux=None):
    """Native mesh NetCDF; instantaneous snapshots, never time averages."""

    f = adapter.model.physical_fields(air.atmosphere)
    s = sea.coupled.ocean.ocean

    data = {
        "air_temperature": (
            ("cell", "air_interface"),
            array(f["temperature"]),
            {"units": "K"},
        ),
        "air_pressure": (
            ("cell", "air_interface"),
            array(adapter.model.column.interface_pressure(air.atmosphere.ps)),
            {"units": "Pa"},
        ),
        "surface_pressure": (
            ("cell",),
            array(air.atmosphere.ps.reshape(-1)),
            {"units": "Pa"},
        ),
        "air_normal_wind": (
            ("edge", "air_level"),
            array(air.atmosphere.u_e),
            {"units": "m s-1"},
        ),
        "cloud_fraction": (("cell", "air_interface"), array(air.cloud_fraction), {"units": "1"}),
    }
    ocean = {
        "ocean_temperature": (
            ("cell", "ocean_level"),
            array(s.temperature()),
            {"units": "degC", "long_name": "Conservative Temperature"},
        ),
        "ocean_salinity": (
            ("cell", "ocean_level"),
            array(s.salinity()),
            {"units": "g kg-1"},
        ),
        "ocean_thickness": (("cell", "ocean_level"), array(s.h), {"units": "m"}),
        "ocean_normal_wind": (
            ("edge", "ocean_level"),
            array(s.u_e),
            {"units": "m s-1"},
        ),
        "ocean_tke": (
            ("cell", "ocean_level"),
            array(sea.coupled.ocean.specific_tke()),
            {"units": "m2 s-2"},
        ),
        "ocean_eddy_energy": (
            ("cell", "ocean_level"),
            array(sea.coupled.ocean.specific_eddy_energy()),
            {"units": "J kg-1", "long_name": "mesoscale eddy energy reservoir"},
        ),
        "ice_area": (("cell", "category"), array(sea.coupled.ice.area), {"units": "1"}),
        "ice_volume": (
            ("cell", "category"),
            array(sea.coupled.ice.volume),
            {"units": "m"},
        ),
        "ice_temperature": (
            ("cell", "category"),
            array(receiver.snow.temperature(sea)),
            {
                "units": "K",
                "comment": "273.15 on absent categories; mask using ice_area",
            },
        ),
        "ice_cold_content": (
            ("cell", "category"),
            array(sea.cold_content),
            {"units": "J m-2"},
        ),
        "ice_normal_wind": (
            ("edge", "ice_level"),
            array(sea.coupled.ice.velocity),
            {"units": "m s-1"},
        ),
        "snow_mass": (("cell", "category"), array(sea.snow_mass), {"units": "kg m-2"}),
    }
    if sea.land is not None:
        for name, field in vars(sea.land).items():
            dims = ("land_cell", "soil_layer") if field.ndim == 2 else ("land_cell",)
            ocean["land_" + name] = (dims, array(field), {"units": FIELDS["land_" + name][1]})
    if air.tke_energy is not None:
        data["air_tke_energy"] = (("cell", "air_interface"), array(air.tke_energy),
                                  {"units": "J m-2", "long_name": "TKE in native CP control volume"})
    for k in ("vapor", "liquid", "ice"):
        data["air_" + k] = (
            ("cell", "air_interface"),
            array(f[k]),
            {"units": "kg kg-1"},
        )
    def dataset(values, component=None):
        grid = grid_coordinates(adapter, air, receiver, sea, component=component)
        ds = xr.Dataset(values).expand_dims(time=[air.time_seconds]).assign_coords(grid.coords)
        ds.attrs.update(grid.attrs, vfs_format="coupled_snapshot_v1", description="VFS coupled instantaneous state")
        ds.time.attrs.update(clock_attrs(adapter))
        return ds

    if getattr(receiver, "exchange_grid", None) is None:
        ds = air_ds = dataset({**data, **ocean})
    else:
        air_ds, ds = dataset(data, "atmos"), dataset(ocean, "ocean")
    snapshot_fields(ds, sea, last_flux, clock_attrs(adapter), receiver.H.model.ocean.domain, air_ds=air_ds)
    h = ds.ocean_thickness
    depth = (h.cumsum("ocean_level") - h / 2).where((h > 0) & (ds.land_mask == 0))
    depth.attrs.update(long_name="ocean layer midpoint below instantaneous free surface", units="m", positive="down")
    ds.coords["ocean_layer_depth"] = depth
    air_ds.coords["air_pressure"] = air_ds["air_pressure"]
    for part in ([ds] if ds is air_ds else [air_ds, ds]):
        attach_mesh_attributes(part)
        write_component_fields(directory, snapshot_path(air.time_seconds), part)
