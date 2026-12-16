"""Rebuild and validate both native grids before restoring a coupled state."""
from dataclasses import asdict
import json

import numpy as np
import torch
import xarray as xr

from . import campaign as c

FORMAT = "two_grid_restart_v1"


def restart_grid(adapter, air, receiver, sea, cfg, xyz, points, iterations):
    """Keep original generator inputs. Normalizing relaxed centers again can move edges."""
    ds = c.grid_coordinates(adapter, air, receiver, sea)
    ds.attrs.update(model_settings=json.dumps(asdict(cfg), sort_keys=True),
                    radiation_enabled=int(adapter.radiation is not None),
                    ocean_lloyd_iterations=iterations,
                    air_mesh_sha256=adapter.campaign_mesh_sha256 or "",
                    ocean_mesh_sha256=adapter.ocean_mesh_sha256 or "")
    for prefix, generators in (("air", xyz), ("surface", points)):
        if generators is not None:
            ds.coords[prefix + "_generator_xyz"] = ((prefix + "_cell", "xyz"), generators)
    return ds


def read_setup(path):
    """Recover static inputs only. State loading still requires a strict comparison."""
    with xr.open_dataset(path, decode_cf=False) as ds:
        if ds.attrs.get("vfs_format") != FORMAT:
            raise ValueError("expected a two-grid NetCDF restart")
        setup = dict(config=json.loads(ds.attrs["model_settings"]),
                     radiation=bool(ds.attrs["radiation_enabled"]),
                     ocean_cells=ds.sizes["surface_cell"],
                     iterations=int(ds.attrs["ocean_lloyd_iterations"]),
                     air_hash=ds.attrs["air_mesh_sha256"] or None,
                     ocean_hash=ds.attrs["ocean_mesh_sha256"] or None)
        for prefix in ("air", "surface"):
            name = prefix + "_generator_xyz"
            setup[prefix] = ds[name].values if name in ds else None
        if "land_cell_index" in ds:
            setup["geography"] = dict(land=ds.surface_land_mask.values.astype(bool),
                                      height_m=ds.surface_height_m.values,
                                      depth_m=ds.ocean_depth_m.values)
        return setup


def restore(path, current, identity, adapter, air, receiver, sea, cfg):
    """Reject changed topology, geometry, physics, clock, or missing reservoirs."""
    with xr.open_dataset(path, decode_times=False, mask_and_scale=False) as ds:
        if ds.attrs.get("vfs_format") != FORMAT or ds.attrs.get("fingerprint") != identity:
            raise ValueError("two-grid restart mesh, geography or configuration differs")
        for name in current.attrs:
            if ds.attrs.get(name) != current.attrs[name]:
                raise ValueError(f"two-grid restart metadata differs: {name}")
        for key, value in c.clock_attrs(adapter).items():
            if ds.time.attrs.get(key) != value:
                raise ValueError(f"two-grid restart calendar differs: {key}")
        for name, field in current.coords.items():
            if (name not in ds or ds[name].dims != field.dims or
                    not np.array_equal(ds[name].values, field.values)):
                raise ValueError(f"two-grid restart coordinate differs: {name}")

    payload = c.read_checkpoint(path)
    c.check_state_layout(payload, c.pack(adapter, air, receiver, sea, identity, {}))
    saved = payload["air"]
    if not torch.equal(saved["surface"]["land"], air.surface["land"]):
        raise ValueError("two-grid restart atmospheric mask differs")
    if saved["radiation"].keys() != air.radiation.keys():
        raise ValueError("two-grid restart radiation cache differs")
    ledger = payload["ledger"]
    if (not c.initial_ledger(adapter, air, receiver, sea).keys() <= ledger.keys()
            or ledger["steps"] * cfg.physics_dt != saved["time_seconds"]):
        raise ValueError("two-grid restart ledger or clock differs")
    last = payload["surface_output"]["last"]
    if saved["time_seconds"] and (last is None or last["dt"] != cfg.physics_dt
            or any(last[key].shape != adapter.model.mesh.cell_area.shape for key in ("precipitation", "evaporation"))):
        raise ValueError("two-grid restart lost the preceding exchange")
    return *c.unpack(payload, adapter, receiver, sea, identity), last
