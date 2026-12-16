"""Exercise radiation clocks and NetCDF restart with spawned geographic workers."""
from dataclasses import asdict, replace
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import yaml

pytest.importorskip("pyam21")
from test_coupled_campaign import config, source
from test_radiation_mapping import NativeGridRadiationPackage
from workflows.coupled import campaign, resident_run
from workflows.coupled.resident_run import worker


class AnalyticOptics(NativeGridRadiationPackage):
    """Use the real driver with analytic fluxes that depend on the patch's latitude boxes."""

    def __init__(self, namelist, data_dir, boxes, pref, **kwargs):
        super().__init__()
        self.sw = SimpleNamespace()
        self.scale = torch.tensor([1 + (lo + hi) / 8 for _, (lo, hi) in boxes], dtype=torch.float64)

    def __call__(self, *args):
        out = super().__call__(*args)
        for key in ("hsw", "ufsw", "dfsw"):
            out[key] = out[key] * self.scale[:, None]
        return out


def worker_with_analytic_optics(*args):
    # Spawn starts a fresh interpreter; patch only the optical package there too.
    with patch("workflows.pyam21.radiation.SeaEsfRad", AnalyticOptics):
        worker(*args)


@pytest.mark.parametrize("split", [False, True])
def test_radiating_campaign_changes_worker_count_on_cached_restart(config, source, tmp_path, monkeypatch, split):
    # A coastal strip spans every octant, even with narrow eight-worker patches.
    monkeypatch.setattr(campaign, "island_height", lambda mesh: 100 * (0.35 - mesh.cell_xyz[:, 2].abs()).clamp_min(0))
    cfg = replace(config, cells=128, halo=4, shelf_redi=True, partial_cell_layers=True,
                  matched_shelf_momentum=True, ice_ocean_drag="native_edge", ale_dt=120)
    if split:
        cfg = replace(cfg, atmosphere_turbulence="tke", column_remap="smooth",
                      atmosphere_vertical_momentum="upwind", atmosphere_vertical_entropy="local_upwind",
                      atmosphere_dynamics_integrator="ssprk43", ocean_dynamic_convection=True,
                      ocean_ct_limiter="donor_entropy", ocean_dynamics_integrator="split_explicit",
                      barotropic_dt=5, gm_energy_scheme="quadratic_funded_donor_parcel",
                      ocean_bottom_drag_coefficient=0.0025, ocean_penetrating_shortwave=True)
    settings = tmp_path / "campaign.yaml"
    settings.write_text(yaml.safe_dump(asdict(cfg)))
    tables = tmp_path / "tables"
    tables.mkdir()
    for name in ("stdlvls", "h2ocoeff_ckd_speccombwidebds_hi00", "h2ockd2.1_data"):
        (tables / name).write_text("analytic optics test fixture")
    monkeypatch.setattr(resident_run, "worker", worker_with_analytic_optics)
    distributed, serial = tmp_path / "workers", tmp_path / "serial"
    args = ["--config", str(settings), "--island", "--source", str(source), "--radiation-data", str(tables)]
    end = ["--stop-after-days", str(180 / campaign.DAY)]
    with patch("workflows.pyam21.radiation.SeaEsfRad", AnalyticOptics):
        assert campaign.main(args + ["--output", str(serial)] + end) == 0
        assert campaign.main(args + ["--output", str(distributed), "--resident-coupled", "--coupled-workers", "4",
                                     "--threads", "4", "--stop-after-days", str(60 / campaign.DAY)]) == 0
        assert json.loads((distributed / "configuration.json").read_text())["halo"] == 4
        # The 60 s call is cached. The 120 s call refreshes both bands.
        assert campaign.main(["--restart", "--output", str(distributed), "--coupled-workers", "8",
                              "--threads", "8", "--halo", "2"] + end) == 0

    assert json.loads((distributed / "configuration.json").read_text())["halo"] == 2

    def read(folder, seconds):
        return campaign.read_checkpoint(folder / "restarts" / f"restart_{seconds:08d}.nc")

    early = read(distributed, 60)["air"]["radiation"]
    assert early["lw_alarm"] == early["sw_alarm"] == 61
    assert early["saved"]["vfs_radiation_pflux"].shape[0] == cfg.cells
    expected, actual = read(serial, 180), read(distributed, 180)
    cache = actual["air"]["radiation"]
    assert cache["saved"]["solar_save"].max() > 0
    assert not torch.equal(early["saved"]["solar_save"], cache["saved"]["solar_save"])
    torch.testing.assert_close(cache, expected["air"]["radiation"], rtol=2e-12, atol=1e-12)
    for key in ("atmosphere", "surface", "memory", "cloud_fraction"):
        torch.testing.assert_close(actual["air"][key], expected["air"][key], rtol=2e-12, atol=1e-12)
    if split:
        torch.testing.assert_close(actual["air"]["tke_energy"], expected["air"]["tke_energy"],
                                   rtol=2e-12, atol=1e-12)
        for field in campaign.OCEAN_BOUNDARY_SUMS:
            assert actual["ledger"][field] > 0
            assert actual["ledger"][field] == pytest.approx(expected["ledger"][field], rel=2e-12)
    for key in ("ocean", "ice", "land", "snow_mass", "cold_content", "eddy_h", "tke_h"):
        torch.testing.assert_close(actual[key], expected[key], rtol=2e-12, atol=1e-12)
    assert actual["ledger"]["external"] == pytest.approx(expected["ledger"]["external"], rel=1e-12)
