"""File-level restart and surface-output comparisons through the campaign CLI."""
import csv
import json
from dataclasses import asdict, replace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import xarray as xr
import yaml

pytest.importorskip("pyam21")
from test_coupled_campaign import c, config, source
from test_pyam21_workflow import same_tree
from workflows.coupled.surface_output import SurfaceAverages


def test_restart_selects_and_retains_full_column_upwind(source, config, tmp_path):
    path, run = tmp_path / "config.yaml", tmp_path / "run"
    settings = asdict(config)
    settings.pop("atmosphere_vertical_momentum")  # YAML created before the option existed.
    settings.pop("atmosphere_vertical_entropy")
    settings.pop("column_remap")
    path.write_text(yaml.safe_dump(settings))
    assert c.main(["--config", str(path), "--source", str(source), "--output", str(run),
                   "--smoke-no-radiation", "--stop-after-days", str(60 / c.DAY)]) == 0
    defaults = json.loads((run / "configuration.json").read_text())
    assert defaults["atmosphere_vertical_momentum"] == defaults["atmosphere_vertical_entropy"] == "centered"
    assert defaults["column_remap"] == "minimum_norm"
    # Explicit CLI beats the old YAML, then plain --restart retains the new setting.
    assert c.main(["--restart", "--output", str(run), "--config", str(path),
                   "--atmosphere-vertical-momentum", "upwind", "--atmosphere-vertical-entropy", "upwind",
                   "--column-remap", "smooth", "--stop-after-days", str(120 / c.DAY)]) == 0
    assert c.main(["--restart", "--output", str(run), "--stop-after-days", str(180 / c.DAY)]) == 0
    saved = json.loads((run / "configuration.json").read_text())
    assert saved["atmosphere_vertical_momentum"] == "upwind"
    assert saved["atmosphere_vertical_entropy"] == "upwind"
    assert saved["column_remap"] == "smooth"
    assert c.read_checkpoint(run / "restarts/restart_00000180.nc")["air"]["time_seconds"] == 180


def test_restart_reads_edited_config_and_reuses_input_paths(config, source, tmp_path):
    config_file, run = tmp_path / "settings.yaml", tmp_path / "run"
    config_file.write_text(yaml.safe_dump(asdict(config)))
    assert c.main(["--config", str(config_file), "--output", str(run), "--source", str(source),
                   "--island", "--smoke-no-radiation", "--stop-after-days", str(60 / c.DAY)]) == 0
    settings_file = run / "configuration.json"
    settings = json.loads(settings_file.read_text())
    settings["atmosphere_vertical_momentum"] = "upwind"
    settings_file.write_text(json.dumps(settings))

    assert c.main(["--restart", "--output", str(run), "--stop-after-days", str(120 / c.DAY)]) == 0
    updated = json.loads(settings_file.read_text())
    assert updated["atmosphere_vertical_momentum"] == "upwind"
    assert updated["_run"]["inputs"] == settings["_run"]["inputs"]
    assert updated["_run"]["radiation_enabled"] is False
    assert not (run / "manifest.json").exists()
    assert (run / "restarts/restart_00000120.nc").is_file()


def test_rates_and_linear_sst_across_unaligned_windows():
    averages = SurfaceAverages(6, 0)
    records = []
    def emit(start, end, sums):
        records.append((start, end, {k: float(v) / (end - start) for k, v in sums.items()}))
    for start, end, precip, evap in [(0, 4, 8., -4.), (4, 12, 48., 16.)]:
        averages.accumulate(start, end, {"precipitation": torch.tensor(precip), "evaporation": torch.tensor(evap)},
                            torch.tensor(float(start)), torch.tensor(float(end)), emit)
    assert [(a, b) for a, b, _ in records] == [(0, 6), (6, 12)]
    assert [r["precipitation"] for _, _, r in records] == pytest.approx([20/6, 6])
    assert [r["evaporation"] for _, _, r in records] == pytest.approx([0, 2])
    assert [r["sst"] for _, _, r in records] == pytest.approx([3, 9])


def test_restart_in_place_replays_partial_average_without_duplicate_outputs(config, source, tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(asdict(replace(config, average_hours=0.05))))
    flags = ["--source", str(source), "--config", str(path), "--smoke-no-radiation", "--island"]
    full, run = tmp_path / "full", tmp_path / "split"
    def until(seconds):
        return ["--stop-after-days", str(seconds / c.DAY)]
    monkeypatch.setattr(c, "snapshot_times", lambda days: [0, 120, 360])
    assert c.main(flags + ["--output", str(full)] + until(360)) == 0
    assert c.main(flags + ["--output", str(run)] + until(120)) == 0
    assert not (run / "snapshots").exists()
    assert not (run / "averages").exists()
    start = run / "restarts/restart_00000120.nc"
    assert c.read_checkpoint(start)["surface_output"]["start"] == 0
    with xr.open_dataset(run / "atmos/snapshots/state_00000000.nc", decode_times=False) as initial:
        assert initial.precipitation.isnull().all() and initial.evaporation.isnull().all()
    with xr.open_dataset(run / "ocean/snapshots/state_00000000.nc", decode_times=False) as initial:
        assert initial.sst.where(initial.land_mask == 1).isnull().all()
        assert np.isfinite(initial.sst.values[0, initial.land_mask.values == 0]).all()
    # Simulate files written beyond the most recent durable checkpoint.
    (run / "atmos/snapshots/state_00000300.nc").write_bytes(b"superseded")
    with (run / "diagnostics.csv").open("a") as f:
        fieldnames = (run / "diagnostics.csv").read_text().splitlines()[0].split(",")
        csv.DictWriter(f, fieldnames).writerow({"seconds": 300})
    from netCDF4 import Dataset
    with Dataset(run / "diagnostics.nc", "a") as ds:
        ds["time"][len(ds.dimensions["time"])] = 300
    monkeypatch.chdir(run)
    with patch.object(c, "fingerprint", return_value="different-development-checkout"):
        assert c.main(["--restart"] + until(360)) == 0
    for seconds in (180, 360):
        file = f"atmos/averages/surface_{seconds:08d}.nc"
        with xr.open_dataset(full/file, decode_times=False) as a, xr.open_dataset(run/file, decode_times=False) as b:
            xr.testing.assert_identical(a, b)
            assert b.time_bounds.values.tolist() == [[seconds - 180, seconds]]
            assert b.precipitation.units == b.evaporation.units == "kg m-2 s-1"
        file = f"ocean/averages/surface_{seconds:08d}.nc"
        with xr.open_dataset(full/file, decode_times=False) as a, xr.open_dataset(run/file, decode_times=False) as b:
            xr.testing.assert_identical(a, b)
            assert {"sst", "uos", "vos"} <= set(b.data_vars)
            assert "precipitation" not in b
    first = c.read_checkpoint(full / "restarts/restart_00000360.nc")
    with xr.open_dataset(run/"atmos/snapshots/state_00000360.nc", decode_times=False) as ds:
        assert ds.surface_flux_time_bounds.values.tolist() == [[300, 360]]
        last = first["surface_output"]["last"]
        for field in ("precipitation", "evaporation"):
            np.testing.assert_array_equal(ds[field].values[0], last[field].numpy()/last["dt"])
    with xr.open_dataset(run/"ocean/snapshots/state_00000360.nc", decode_times=False) as ds:
        np.testing.assert_equal(ds.sst.values[:, ds.land_mask.values == 0],
                                ds.ocean_temperature.isel(ocean_level=0).values[:, ds.land_mask.values == 0])
    continued = c.read_checkpoint(run / "restarts/restart_00000360.nc")
    assert first.pop("fingerprint") != continued.pop("fingerprint")
    same_tree(continued, first)
    with (run / "diagnostics.csv").open() as f:
        assert [int(row["seconds"]) for row in csv.DictReader(f)] == [0, 120, 360]
    with xr.open_dataset(run / "diagnostics.nc", decode_times=False) as ds:
        assert ds.time.values.tolist() == [0, 120, 360]
    assert list((run / "history").glob("*/atmos/snapshots/state_00000300.nc"))
    assert c.main(["--restart"] + until(360)) == 0


def test_bad_grid_preserves_run_and_last_good_is_selected(source, config, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(asdict(config)))
    run = tmp_path / "run"
    flags = ["--config", str(path), "--source", str(source), "--output", str(run),
             "--smoke-no-radiation", "--stop-after-days", str(180 / c.DAY)]
    step = c.advance
    def fail_second(*args, **kwargs):
        if args[1].time_seconds == 60:
            raise RuntimeError("test interruption")
        return step(*args, **kwargs)
    with patch.object(c, "advance", side_effect=fail_second):
        assert c.main(flags) == 1
    saved = {name: (run / name).read_bytes() for name in
             ("last_good_restart.nc", "configuration.json", "status.json")}
    path.write_text(yaml.safe_dump(asdict(replace(config, atmosphere_top_pa=700.))))
    assert c.main(flags + ["--restart"]) == 1
    assert all((run/name).read_bytes() == contents for name, contents in saved.items())
    assert "air_hybrid" in (run/"run.log").read_text()
    assert c.main(["--restart", "--output", str(run), "--stop-after-days", str(120/c.DAY)]) == 0
    assert not (run / "manifest.json").exists()
    assert "last_good_restart.nc" in (run / "run.log").read_text()


def test_fork_accepts_separate_grid_files_and_rejects_same_size_reordering(source, config, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(asdict(config)))
    flags = ["--config", str(path), "--source", str(source), "--smoke-no-radiation"]
    original = tmp_path / "original"
    assert c.main(flags + ["--island", "--output", str(original), "--stop-after-days", str(60/c.DAY)]) == 0
    checkpoint = original / "restarts/restart_00000060.nc"
    mesh, geography = tmp_path / "moved.npy", tmp_path / "moved.npz"
    with xr.open_dataset(checkpoint, decode_times=False) as ds:
        xyz = ds.cell_xyz.values
        np.save(mesh, xyz)
        np.savez(geography, land=ds.land_mask.values.astype(bool), height_m=ds.surface_height_m.values,
                 depth_m=ds.ocean_depth_m.values)
    args = flags + ["--mesh", str(mesh), "--geography", str(geography), "--resume", str(checkpoint),
                    "--stop-after-days", str(120/c.DAY)]
    assert c.main(args + ["--output", str(tmp_path / "fork")]) == 0
    np.save(mesh, np.roll(xyz, 1, axis=0))
    rejected = tmp_path / "rejected"
    assert c.main(args + ["--output", str(rejected)]) == 1
    assert "cell_xyz" in json.loads((rejected / "status.json").read_text())["error"]


def test_mix_component_ics_from_different_dates(config, source, tmp_path, monkeypatch):
    """Exercise a pre-split diagnostic snapshot with a SODA-style complete checkpoint."""
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(asdict(config)))
    flags = ["--config", str(cfg), "--source", str(source), "--smoke-no-radiation", "--island",
             "--stop-after-days", str(120 / c.DAY)]
    monkeypatch.setattr(c, "snapshot_times", lambda days: [0, 120])
    old = tmp_path / "old"
    assert c.main(flags + ["--output", str(old)]) == 0
    from vfs_plotting import summarize
    summary = summarize(sorted((old / "atmos/snapshots").glob("state_*.nc")), lat_bins=4)
    assert "sst" in summary and "zonal_wind" in summary
    donor = tmp_path / "legacy_atmos.nc"
    with xr.open_dataset(old / "atmos/snapshots/state_00000120.nc", decode_cf=False) as ds:
        ds = ds.load()
        ds.attrs.pop("component")
        ds["surface_height_m"].values[:] += 10  # air can cross a geography edit
        ds.to_netcdf(donor)
    mixed = tmp_path / "mixed"
    ic = old / "restarts/restart_00000000.nc"
    assert c.main(flags + ["--atmos-ic", str(donor), "--ocean-ice-ic", str(ic), "--output", str(mixed)]) == 0
    start = c.read_checkpoint(mixed / "restarts/restart_00000000.nc")
    ocean = c.read_checkpoint(ic)
    weather = c.read_checkpoint(old / "restarts/restart_00000120.nc")
    assert start["air"]["time_seconds"] == start["ledger"]["steps"] == 0
    assert start["surface_output"]["sums"] == {}
    for key in ("ocean", "ice", "cold_content", "snow_mass", "tke_h", "eddy_h", "land"):
        same_tree(start[key], ocean[key])
    for key, value in start["air"]["atmosphere"].items():
        torch.testing.assert_close(value, weather["air"]["atmosphere"][key], rtol=1e-12, atol=1e-12)
    assert not torch.equal(start["air"]["atmosphere"]["u_e"], ocean["air"]["atmosphere"]["u_e"])
    with xr.open_dataset(mixed / "diagnostics.nc", decode_times=False) as diag:
        assert diag.numerical_energy_residual_J_m2.isel(time=0).item() == 0
    clone = tmp_path / "clone"
    assert c.main(flags + ["--output", str(clone), "--atmos-ic", str(mixed / "atmos/initial.nc"),
                           "--ocean-ice-ic", str(mixed / "ocean/initial.nc"),
                           "--land-ic", str(mixed / "land/initial.nc")]) == 0
    same_tree(start, c.read_checkpoint(clone / "restarts/restart_00000000.nc"))
    from netCDF4 import Dataset
    with Dataset(donor, "a") as nc:
        nc["cells_on_edge"][0] = nc["cells_on_edge"][0][::-1]
    wrong = tmp_path / "wrong"
    assert c.main(flags + ["--output", str(wrong), "--atmos-ic", str(donor)]) != 0
    assert "cells_on_edge" in json.loads((wrong / "status.json").read_text())["error"]


def test_day847_preset_is_opt_in():
    path = c.ROOT / "workflows/coupled/earth_shelf_4096_day847_tke.yaml"
    cfg = c.CampaignConfig(**c.read_config(path)).validate()
    fork = yaml.safe_load(path.read_text())["fork"]
    assert fork["time_seconds"] == 73214400 == 30506 * cfg.physics_dt
    assert (cfg.cells, cfg.atmosphere_levels, cfg.ocean_levels) == (4096, 32, 40)
    assert (cfg.days, cfg.atmosphere_dt, cfg.ocean_dt, cfg.radiation_dt) == (1095, 600, 1200, 4800)
    assert (cfg.atmosphere_vertical_momentum, cfg.atmosphere_vertical_entropy,
            cfg.column_remap, cfg.atmosphere_turbulence) == ("upwind", "local_upwind", "smooth", "tke")
    old = c.CampaignConfig(**c.read_config(path.with_name("earth_shelf_4096_395d_native_drag.yaml")))
    assert (old.atmosphere_vertical_momentum, old.atmosphere_vertical_entropy,
            old.column_remap, old.atmosphere_turbulence) == ("centered", "centered", "minimum_norm", "am2")


def test_day957_parallel_preset():
    path = c.ROOT / "workflows/coupled/earth_shelf_4096_day957_parallel.yaml"
    cfg = c.CampaignConfig(**c.read_config(path)).validate()
    assert yaml.safe_load(path.read_text())["fork"]["time_seconds"] == 957 * c.DAY
    assert cfg.resident_coupled and cfg.coupled_workers == 2 and cfg.threads == 4
    assert (cfg.atmosphere_vertical_momentum, cfg.atmosphere_vertical_entropy,
            cfg.column_remap, cfg.atmosphere_turbulence) == ("upwind", "local_upwind", "smooth", "tke")
    assert cfg.ocean_dynamic_convection and cfg.ocean_convective_length_cap_m == 20.
    assert (cfg.ocean_dynamics_integrator, cfg.ocean_dt, cfg.barotropic_dt) == ("split_explicit", 1200, 150)
    assert replace(cfg, resident_coupled=False).validate()
    preset = path.with_name("earth_shelf_4096_day957_ocean_boundaries.yaml")
    enabled = c.CampaignConfig(**c.read_config(preset)).validate()
    assert not cfg.ocean_penetrating_shortwave and cfg.ocean_bottom_drag_coefficient == 0
    assert enabled == replace(cfg, ocean_penetrating_shortwave=True, ocean_bottom_drag_coefficient=.0025)
    assert yaml.safe_load(preset.read_text())["fork"]["output"] != yaml.safe_load(path.read_text())["fork"]["output"]


def test_ocean_boundaries_restart(config, source, tmp_path):
    path, run = tmp_path / "legacy.yaml", tmp_path / "run"
    options = dict(ocean_bottom_drag_coefficient=.003, ocean_penetrating_shortwave=True,
                   ocean_shortwave_fast_fraction=.45, ocean_shortwave_fast_length_m=1.,
                   ocean_shortwave_slow_length_m=19.)
    path.write_text(yaml.safe_dump({k: v for k, v in asdict(config).items() if k not in options}))
    def segment(seconds, *flags):
        assert c.main(["--output", str(run), "--stop-after-days", str(seconds / c.DAY), *flags]) == 0
        return json.loads((run / "configuration.json").read_text())

    initial = segment(60, "--config", str(path), "--source", str(source), "--smoke-no-radiation")
    assert not initial["ocean_penetrating_shortwave"] and initial["ocean_bottom_drag_coefficient"] == 0.
    segment(120, "--restart", "--ocean-bottom-drag-coefficient", ".003", "--ocean-penetrating-shortwave",
            "--ocean-shortwave-fast-fraction", ".45", "--ocean-shortwave-fast-length-m", "1",
            "--ocean-shortwave-slow-length-m", "19")
    saved = segment(180, "--restart")
    assert {k: saved[k] for k in options} == options
    ledger = c.read_checkpoint(run / "restarts/restart_00000180.nc")["ledger"]
    assert all(ledger[key] == 0 for key in c.OCEAN_BOUNDARY_SUMS if "shortwave" in key)
    assert not segment(240, "--restart", "--no-ocean-penetrating-shortwave")["ocean_penetrating_shortwave"]


@pytest.mark.parametrize("key,value", [
    ("ocean_bottom_drag_coefficient", -1.), ("ocean_bottom_drag_coefficient", True),
    ("ocean_penetrating_shortwave", "false"), ("ocean_shortwave_fast_fraction", 1.1),
    ("ocean_shortwave_fast_fraction", float("nan")), ("ocean_shortwave_fast_length_m", 0.),
    ("ocean_shortwave_slow_length_m", float("inf")),
])
def test_ocean_boundary_config_validation(config, key, value):
    with pytest.raises(ValueError, match="ocean"):
        replace(config, **{key: value}).validate()


def test_config_fork_keeps_clock_radiation_and_ledger(config, source, tmp_path):
    from test_coupled_campaign import synthetic

    old, new = tmp_path / "control", tmp_path / "tke"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(asdict(config)))
    flags = ["--config", str(path), "--source", str(source), "--radiation-data", "synthetic"]
    checkpoint = old / "restarts/restart_00000060.nc"
    fork = dict(checkpoint=str(checkpoint), output=str(new), time_seconds=60)
    settings = dict(asdict(config), fork=fork, atmosphere_turbulence="tke",
                    atmosphere_vertical_entropy="local_upwind", column_remap="smooth",
                    atmosphere_vertical_momentum="upwind")
    with patch("workflows.pyam21.radiation.build_radiation", side_effect=synthetic):
        assert c.main(flags + ["--island", "--output", str(old), "--stop-after-days", str(60 / c.DAY)]) == 0
        original = checkpoint.read_bytes()
        path.write_text(yaml.safe_dump(settings))
        with pytest.raises(SystemExit):
            c.main(flags + ["--resume", str(old / "restarts/restart_00000000.nc")])
        assert not new.exists()
        with pytest.raises(SystemExit):
            c.main(flags + ["--output", str(old)])
        assert c.main(flags + ["--stop-after-days", str(120 / c.DAY)]) == 0
        with pytest.raises(SystemExit):
            c.main(flags + ["--restart", "--output", str(new)])
        assert c.main(["--restart", "--output", str(new), "--stop-after-days", str(180 / c.DAY)]) == 0
    assert checkpoint.read_bytes() == original
    donor = c.read_checkpoint(checkpoint)
    start = c.read_checkpoint(new / "restarts" / checkpoint.name)
    assert start["air"]["time_seconds"] == 60 and start["air"]["radiation"]
    same_tree(donor["air"]["radiation"], start["air"]["radiation"])
    same_tree(donor["ledger"], start["ledger"])
    assert start["air"]["tke_energy"].count_nonzero() == 0
    final = c.read_checkpoint(new / "restarts/restart_00000180.nc")
    assert final["ledger"]["steps"] == 3
    assert "fork" not in json.loads((new / "configuration.json").read_text())


def test_ocean_dynamic_convection_restart(source, config, tmp_path):
    path, run = tmp_path / "config.yaml", tmp_path / "run"
    legacy = asdict(config)
    legacy.pop("ocean_dynamic_convection")
    legacy.pop("ocean_convective_length_cap_m")
    path.write_text(yaml.safe_dump(legacy))
    observed = []
    build = c.build

    def capture(*args, **kwargs):
        result = build(*args, **kwargs)
        closure = result[2].H.model.closure
        observed.append((closure.dynamic_convection, closure.convective_length_cap_m))
        return result

    def segment(seconds, *flags):
        with patch.object(c, "build", capture):
            assert c.main(["--output", str(run), "--stop-after-days", str(seconds / c.DAY), *flags]) == 0

    segment(60, "--config", str(path), "--source", str(source), "--smoke-no-radiation")
    segment(120, "--restart", "--ocean-dynamic-convection", "--ocean-convective-length-cap-m", "12.5")
    segment(180, "--restart")
    segment(240, "--restart", "--no-ocean-dynamic-convection")
    assert observed == [(False, 20.), (True, 12.5), (True, 12.5), (False, 12.5)]


def test_ocean_convection_config_validation(config):
    with pytest.raises(ValueError, match="ocean_dynamic_convection"):
        replace(config, ocean_dynamic_convection="false").validate()
    for cap in [False, -2., 0., float("inf"), float("nan"), "20"]:
        with pytest.raises(ValueError, match="ocean_convective_length_cap_m"):
            replace(config, ocean_convective_length_cap_m=cap).validate()
