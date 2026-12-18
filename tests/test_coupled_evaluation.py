"""Calendar weighting, shelf masks and report entry points for saved campaign output."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from vfs_plotting.evaluate.campaign import (
    DAY,
    diagnostics,
    run_evaluation,
    state_support,
)
from vfs_plotting.evaluate.fields import Grid, isotherm_depth, layer_overlap

CLOCK = {"units": "seconds since 2000-01-01 00:00:00", "calendar": "julian"}


def surface(run, start, end, rain, missing_currents=False):
    """Small native-grid campaign surface archive; ends may split calendar months."""
    folder = run / "averages"
    folder.mkdir(exist_ok=True)
    coords = {
        "cell_area": ("cell", [1.0, 3.0]),
        "land_mask": ("cell", [0, 1]),
        "latitude": ("cell", [-65.0, 45.0]),
        "longitude": ("cell", [140.0, -90.0]),
        "time": ("time", [end], dict(CLOCK, bounds="time_bounds")),
    }
    ds = xr.Dataset(coords=coords)
    ds["time_bounds"] = (("time", "bounds"), [[start, end]], CLOCK)
    for k, x in [("precipitation", [rain, 2 * rain]), ("evaporation", [0.5, 0.25])]:
        ds[k] = (("time", "cell"), [np.array(x) / DAY])
    ds["sst"] = (("time", "cell"), [[12.0, np.nan]])
    if not missing_currents:
        ds["uos"] = (("time", "cell"), [[1.0, np.nan]])
    ds.to_netcdf(folder / f"surface_{end:08d}.nc")


def test_calendar_windows_missing_values_and_cli(tmp_path):
    pytest.importorskip("matplotlib")
    from vfs_plotting.evaluate.__main__ import main

    t = 60 * DAY  # March 1, following leap day in the Julian year 2000
    surface(tmp_path, t - 2 * 3600, t + 3600, 2, missing_currents=True)
    surface(tmp_path, t + 3600, t + 4 * 3600, 6)
    dest = tmp_path / "figures"
    assert main([str(tmp_path), "--output", str(dest)]) == 0
    with xr.open_dataset(dest / "monthly.nc", decode_times=False) as ds:
        np.testing.assert_array_equal(ds.month, ["2000-02", "2000-03"])
        np.testing.assert_allclose(ds.surface_coverage_days, [2 / 24, 4 / 24])
        np.testing.assert_allclose(ds.precipitation[:, 0], [2, 5])
        np.testing.assert_allclose(ds.p_minus_e[:, 0], [1.5, 4.5])
        np.testing.assert_allclose(ds.uos_valid_days[:, 0], [0, 3 / 24])
        assert np.isnan(ds.sst[:, 1]).all()
    assert (dest / "water-cycle.png").is_file()
    assert "window means" in (dest / "index.html").read_text()
    from html.parser import HTMLParser

    class Links(HTMLParser):
        def handle_starttag(self, tag, attrs):
            for key, path in attrs:
                if key in ("href", "src"):
                    assert (dest / path).is_file()

    Links().feed((dest / "index.html").read_text())


def test_gap_and_transition_support():
    times = [13.75 * DAY, 14 * DAY, 15 * DAY, 18 * DAY]
    spans = [state_support(times, i, 0, 20 * DAY) for i in range(4)]
    assert spans[0][1] == spans[1][0]
    assert spans[1][1] == spans[2][0] == 14.5 * DAY
    assert spans[2][1] == 15.5 * DAY and spans[3][0] == 17.5 * DAY


def test_overlap_rejected_and_window_clipped(tmp_path):
    dest = tmp_path / "out"
    dest.mkdir()
    surface(tmp_path, 0, 7200, 1)
    surface(tmp_path, 3600, 10800, 3)
    with pytest.raises(ValueError, match="overlapping"):
        run_evaluation(tmp_path, dest)
    (tmp_path / "averages/surface_00010800.nc").unlink()
    *_, ds = run_evaluation(tmp_path, dest, 1800 / DAY, 5400 / DAY)
    assert ds.surface_coverage_days.item() == pytest.approx(1 / 24)


def test_ocean_reductions():
    h = np.array([[40.0, 90.0, 0], [30, 0, 0]])
    z = h.cumsum(1) - h / 2
    t = np.array([[25.0, 15.0, 0.0], [24.0, 0.0, 0.0]])
    np.testing.assert_array_equal(layer_overlap(h, 100), [[40, 60, 0], [30, 0, 0]])
    np.testing.assert_allclose(isotherm_depth(t, h, z), [52.5, np.nan])
    # The averaged interior interface lies below the shared bed. The second slot
    # closes although both columns still have water in their second layer.
    grid = object.__new__(Grid)
    grid.pairs = np.array([[0, 1]])
    grid.partial = True
    grid.wet = np.array([True, True])
    grid.bed = np.array([100.0, 25.0])
    grid.side = np.array([[0.5, 0.5]])
    np.testing.assert_array_equal(
        grid.open_faces(np.array([[60.0, 40.0], [20.0, 5.0]])), [[True, False]]
    )


def test_restart_rows_use_elapsed_seconds(tmp_path):
    pd.DataFrame(
        {
            "seconds": [0, 21600, 21600, 22800, 43200],
            "numerical_energy_residual_J_m2": [0, 10, 12, 13, 30],
        }
    ).to_csv(tmp_path / "diagnostics.csv", index=False)
    df = diagnostics(tmp_path, 0, 43200)
    np.testing.assert_allclose(df.numerical_rate_W_m2.iloc[1:], [12 / 21600, 1 / 1200, 17 / 20400])


def test_snapshot_and_average_precedence(tmp_path):
    # Synthetic four-cell spherical graph with a known wind, thermocline, and ice inventory.
    from itertools import combinations

    xyz = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3)
    pair = np.array(list(combinations(range(4), 2)))
    geometry = {
        "cell_xyz": (("cell", "xyz"), xyz),
        "cells_on_edge": (("edge", "pair"), pair),
        "latitude": ("cell", np.rad2deg(np.arcsin(xyz[:, 2]))),
        "longitude": ("cell", np.rad2deg(np.arctan2(xyz[:, 1], xyz[:, 0]))),
        "edge_latitude": ("edge", np.zeros(6)),
        "edge_longitude": ("edge", np.arange(6.0)),
        "land_mask": ("cell", np.zeros(4, int)),
        "cell_area": ("cell", np.full(4, 1.0e6)),
        "air_hybrid_a": ("air_interface", [100.0, 0, 0]),
        "air_hybrid_b": ("air_interface", [0.0, 0.5, 1.0]),
        "ocean_nominal_thickness": ("ocean_level", [40.0, 60.0]),
        "ocean_depth_m": ("cell", np.full(4, 100.0)),
    }
    original = xr.Dataset(coords=geometry, attrs={"vfs_format": "coupled_snapshot_v1"})
    for k, val, dim in [
        ("air_pressure", [100.0, 50000, 100000], "air_interface"),
        ("air_temperature", [215.0, 240, 285], "air_interface"),
        ("ocean_temperature", [25.0, 15.0], "ocean_level"),
        ("ocean_thickness", [40.0, 60.0], "ocean_level"),
        ("ocean_salinity", [35.0, 35.0], "ocean_level"),
        ("ice_area", [0.25, 0.1], "category"),
        ("ice_volume", [0.5, 0.1], "category"),
    ]:
        original[k] = (("cell", dim), np.tile(val, (4, 1)))
    for name, dim, val in [
        ("air_normal_wind", "air_level", [-30.0, 25.0]),
        ("ocean_normal_wind", "ocean_level", [0.5, 0.1]),
        ("ice_normal_wind", "ice_level", [1.0]),
    ]:
        original[name] = (("edge", dim), np.tile(val, (6, 1)))
    for k in ["precipitation", "evaporation"]:
        original[k] = ("cell", np.full(4, 8 / DAY))
    sd = tmp_path / "snapshots"
    sd.mkdir()
    dest = tmp_path / "out"
    dest.mkdir()
    for day in [1, 2]:
        t = day * DAY
        ds = original.expand_dims(time=[t])
        ds.time.attrs = CLOCK
        ds["surface_flux_time_bounds"] = (("time", "bounds"), [[t - 1200, t]])
        ds.to_netcdf(sd / f"state_{t:08}.nc")
    info, _, m, _, monthly = run_evaluation(tmp_path, dest, 0, 2)
    np.testing.assert_allclose(m.south_ice_extent_km2, [2, 2])
    np.testing.assert_allclose(m.max_reversing_jump_m_s, [55, 55])
    assert info["surface_intervals"] == 2
    np.testing.assert_allclose(monthly.surface_coverage_days, 2400 / DAY)
    np.testing.assert_allclose(monthly.precipitation, 8.0)
    surface_dir = tmp_path / "averages"
    surface_dir.mkdir()
    avg = ds[["precipitation", "evaporation"]].copy()
    avg.precipitation.values[:] = 3 / DAY
    avg["time_bounds"] = (("time", "bounds"), [[0, 2 * DAY]])
    avg.to_netcdf(surface_dir / f"surface_{2 * DAY:08}.nc")
    info, _, _, _, monthly = run_evaluation(tmp_path, dest, 0, 2)
    assert info["surface_source"] == "window means"
    np.testing.assert_allclose(monthly.surface_coverage_days, 2.0)
    np.testing.assert_allclose(monthly.precipitation, 3.0)
    # Current snapshots and surface means must describe the very same cells.
    avg = avg.assign_coords(latitude=avg.latitude + 1.0)
    avg.to_netcdf(surface_dir / f"surface_{2 * DAY:08}.nc")
    with pytest.raises(ValueError, match="Incompatible campaign grid: latitude"):
        run_evaluation(tmp_path, dest, 0, 2)
