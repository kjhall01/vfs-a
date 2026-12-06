"""Generate a component IC from two cached SODA-shaped five-day records."""
from dataclasses import asdict, replace
import json

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("pyam21")
pytest.importorskip("gsw")
from test_coupled_campaign import c, config, source
from vfs.geometry.mesh.grid import VoronoiMesh
from workflows.coupled import soda4_ic


def cached_records(directory, year):
    lon = np.arange(0, 360, 10.)
    lat = np.arange(-85, 90, 10.)
    x, y = np.meshgrid(lon, lat)
    clock = {"units": f"days since {year}-01-01", "calendar": "julian"}
    ds = xr.Dataset(coords={"time": ("time", [1.], clock), "xt": lon, "yt": lat})
    ds["time_bounds"] = (("time", "bounds"), [[-1.5, 3.5]])
    ice = ds.copy()
    ds["st_ocean"] = ("st_ocean", [10., 100.])
    ds["st_edges_ocean"] = ("st_edges_ocean", [0., 50., 200.])
    for name, value in (("geolon_t", x), ("geolon_c", x), ("geolat_t", y), ("geolat_c", y),
                        ("area_t", np.ones_like(x)), ("area_u", np.ones_like(x))):
        ds[name] = (("yt", "xt"), value)
    for name, value in (("temp", -1.85), ("salt", 34.), ("u", 0.01), ("v", 0.)):
        ds[name] = (("time", "st_ocean", "yt", "xt"), np.full((1, 2, *x.shape), value))
    ds["salt"].values[:, :, 0, 0] = 50.
    ice["cn"] = (("time", "ct", "yt", "xt"), np.full((1, 1, *x.shape), 0.5))
    for name, value in (("hi", 1.), ("hs", 0.05), ("mi", 450.)):
        ice[name] = (("time", "yt", "xt"), np.full((1, *x.shape), value))
    ds.to_netcdf(directory / f"soda4.15.2_5dy_ocean_or_{year}_01_02.nc")
    ice.to_netcdf(directory / f"soda4.15.2_5dy_ice_reg_{year}_01_02.nc")


def test_generate_and_load_ocean_ice_ic(tmp_path, source, config):
    cfg = replace(config, shelf_redi=True, partial_cell_layers=True, matched_shelf_momentum=True,
                  backscatter_fraction=1e-5)
    config_file = tmp_path / "configuration.json"
    config_file.write_text(json.dumps({**asdict(cfg), "_run": {"inputs": {}}}))
    mesh_file = tmp_path / "mesh.npy"
    geo = tmp_path / "geography.npz"
    xyz = VoronoiMesh(cfg.cells, lloyd_iters=0, verbose=False).cell_xyz.numpy()
    np.save(mesh_file, xyz)
    land = xyz[:, 2] > 0.5
    np.savez(geo, land=land, height_m=land * 10., depth_m=np.where(land, 0., 160.))
    cached_records(tmp_path, cfg.start_year)
    inputs = ["--config", str(config_file), "--mesh", str(mesh_file), "--geography", str(geo),
              "--source", str(source)]
    output = tmp_path / "soda4.nc"
    args = inputs + ["--cache", str(tmp_path), "--output", str(output), "--stride", "2", "--use-supported-ts"]
    soda4_ic.main(args)
    with xr.open_dataset(output, decode_times=False) as ds:
        assert ds.attrs["vfs_format"] == "ocean_ic_v1" and ds.time.item() == 0
        assert "air_atmosphere_ps" not in ds and "land_skin" not in ds
        assert np.array_equal(ds.land_mask, land) and np.isfinite(ds.ocean_u_e).all()
        assert json.loads(ds.attrs["soda4_initialization"])["excluded_thermohaline_source_samples"] == 2
        assert ds.ice_volume.max() > 0 and ds.snow_mass.max() > 0
    run = tmp_path / "run"
    assert c.main(inputs + ["--output", str(run), "--ocean-ice-ic", str(output),
                            "--smoke-no-radiation", "--stop-after-days", str(cfg.physics_dt / c.DAY)]) == 0
    with xr.open_dataset(output, decode_times=False) as donor, xr.open_dataset(run / "ocean/initial.nc", decode_times=False) as start:
        for field in ("ocean_u_e", "ocean_h", "ocean_temp_h", "ocean_salt_h", "ice_area", "ice_volume", "snow_mass"):
            np.testing.assert_array_equal(start[field], donor[field])
    with pytest.raises(SystemExit):
        soda4_ic.main(args)
