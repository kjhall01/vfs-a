"""Component-owned initial conditions and native campaign output."""
from dataclasses import replace

import torch
import xarray as xr

from .continuation import check_grid, check_state_layout
from .grid_io import write_netcdf
from .state_io import checkpoint, read_checkpoint

OCEAN_KEYS = ("ocean", "ice", "tke_h", "eddy_h", "snow_mass", "cold_content")


def component_grid(ds, component):
    excluded = {
        "atmos": ("ocean_", "ice_", "category", "soil_", "land_cell"),
        "ocean": ("air_", "soil_", "land_cell"),
        "land": ("air_", "ocean_", "ice_", "category"),
    }[component]
    return ds.drop_vars([name for name in ds.coords if name.startswith(excluded)])


def write_component_fields(directory, relative_path, ds):
    groups = {"atmos": [], "ocean": [], "land": []}
    for name in ds.data_vars:
        if name == "time_bounds":
            continue
        if name.startswith("air_") or name in ("precipitation", "evaporation", "surface_flux_time_bounds",
                                                "surface_pressure", "cloud_fraction"):
            owner = "atmos"
        elif name.startswith(("ocean_", "ice_")) or name in ("sst", "uos", "vos", "snow_mass"):
            owner = "ocean"
        elif name.startswith("land_"):
            owner = "land"
        else:
            raise ValueError(f"unknown campaign output field {name}")
        groups[owner].append(name)
    for component, fields in groups.items():
        if not fields:
            continue
        if "time_bounds" in ds:
            fields.append("time_bounds")
        part = component_grid(ds.drop_vars(set(ds.data_vars) - set(fields)), component)
        part.attrs["component"] = component
        dest = directory / component / relative_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_netcdf(dest, part)


def selected_state(payload, component):
    if component == "atmos":
        keys = ("atmosphere", "cloud_fraction")
        if "tke_energy" in payload["air"]:
            keys += ("tke_energy",)
        return {"air": {key: payload["air"][key] for key in keys}}
    keys = OCEAN_KEYS if component == "ocean" else ("land",)
    return {key: payload[key] for key in keys}


def write_component_ic(path, component, payload, grid, clock):
    state = selected_state(payload, component)
    checkpoint(path, dict(state, fingerprint=payload["fingerprint"]), grid=component_grid(grid, component),
               time_attrs=clock, component=component, seconds=payload["air"]["time_seconds"])


def write_initial_conditions(directory, payload, grid, clock):
    for component in ("atmos", "ocean", "land"):
        if component == "land" and "land" not in payload:
            continue
        path = directory / component / "initial.nc"
        path.parent.mkdir(exist_ok=True)
        write_component_ic(path, component, payload, grid, clock)



def atmosphere_from_snapshot(ds, adapter, air):
    def field(name, dims):
        if ds[name].dims != ("time", *dims) or ds.sizes["time"] != 1:
            raise ValueError(f"incompatible atmospheric snapshot dimensions: {name}")
        return torch.as_tensor(ds[name].values[0].copy(), device=air.atmosphere.ps.device,
                               dtype=air.atmosphere.ps.dtype)

    interface = ("cell", "air_interface")
    state = adapter.model.state_from_fields(
        temperature=field("air_temperature", interface), surface_pressure=field("surface_pressure", ("cell",))[:, None],
        normal_wind=field("air_normal_wind", ("edge", "air_level")), vapor=field("air_vapor", interface),
        liquid=field("air_liquid", interface), ice=field("air_ice", interface))
    k = field("air_tke_energy", interface) if "air_tke_energy" in ds else air.tke_energy
    new = replace(air, atmosphere=state, cloud_fraction=field("cloud_fraction", interface), tke_energy=k)
    return selected_state({"air": adapter.pack(new)}, "atmos")


def apply_initial_conditions(paths, fresh, grid, clock, adapter, air):
    """Replace physical fields only. Keep the destination clock, caches and budgets."""
    merged = dict(fresh, air=dict(fresh["air"]))
    for component, path in paths.items():
        if component == "land" and "land" not in fresh:
            raise ValueError("--land-ic requires a campaign with land")
        check_grid(path, grid, clock, component=component)
        with xr.open_dataset(path, decode_cf=False) as ds:
            is_snapshot = ds.attrs["vfs_format"] == "coupled_snapshot_v1"
            donor = atmosphere_from_snapshot(ds, adapter, air) if is_snapshot else None
        if donor is None:
            donor = selected_state(read_checkpoint(path, component=component), component)
        if component == "atmos":
            merged["air"].update(donor["air"])
        else:
            merged.update(donor)
    check_state_layout(merged, fresh)
    return merged
