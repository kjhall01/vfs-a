"""TKE opt-in, coupled energy accounting, advection and restart checks."""
# ruff: noqa: F401, F811 -- fixtures imported from adjacent workflow tests

from dataclasses import replace

import pytest
import torch

pytest.importorskip("pyam21")
from test_coupled_campaign import config, source

from workflows.coupled import campaign as c
from workflows.pyam21.dynamics import advance_dynamics


@torch.no_grad()
def test_atmosphere_workers_with_tke(source, config):
    from workflows.pyam21.resident import ResidentAtmosphere

    cfg = replace(config, cells=128, atmosphere_turbulence="tke", atmosphere_vertical_entropy="local_upwind")
    adapter, air, _, _ = c.build(cfg, source, None, smoke_no_radiation=True)
    mesh = adapter.model.mesh
    k = (1 + mesh.cell_xyz[:, :1]) * torch.ones_like(air.tke_energy)
    u = mesh.edge_xyz[:, :1] * torch.arange(cfg.atmosphere_levels).to(k)
    air = replace(air, atmosphere=replace(air.atmosphere, u_e=u), tke_energy=k)
    expected = advance_dynamics(adapter, air, cfg.atmosphere_dt)
    adapter.resident_atmosphere = ResidentAtmosphere(adapter.model, 2)
    try:
        result = advance_dynamics(adapter, air, cfg.atmosphere_dt)
        assert not torch.equal(result.tke_energy, k)
        torch.testing.assert_close(result.tke_energy, expected.tke_energy, rtol=2e-12, atol=1e-12)
        torch.testing.assert_close(result.atmosphere.u_e, expected.atmosphere.u_e, rtol=2e-12, atol=1e-12)
    finally:
        adapter.resident_atmosphere.close()


@pytest.mark.parametrize("integrator", ["ssprk3", "ssprk43"])
def test_thermal_workflow(source, config, tmp_path, integrator):
    cfg = replace(config, atmosphere_turbulence="tke", atmosphere_dynamics_integrator=integrator)
    adapter, a, receiver, w = c.build(cfg, source, None, smoke_no_radiation=True)
    assert adapter.physics.vturb.stable is None and adapter.physics.vturb.entrain is not None
    assert adapter.physics.vdiff.c.do_conserve_energy
    assert a.tke_energy.count_nonzero() == 0
    A = adapter.model.mesh.cell_area
    k = 3.0 * (1 + adapter.model.mesh.cell_xyz[:, :1]) * torch.ones_like(a.tke_energy)
    wind = adapter.model.mesh.edge_xyz[:, :1] * torch.arange(k.shape[1] - 1).to(k)
    a = replace(a, atmosphere=replace(a.atmosphere, u_e=wind))
    before = c.inventories(adapter, a, receiver, w)
    a = replace(a, tke_energy=k)
    inventory = c.inventories(adapter, a, receiver, w)
    assert (
        abs(inventory["energy"] - before["energy"] - float((A * k.sum(1)).sum() / A.sum())) < 2e-5
    )
    other = advance_dynamics(adapter, a, 15, integrator=integrator)
    assert (other.tke_energy >= 0).all() and not torch.equal(other.tke_energy, k)
    torch.testing.assert_close(
        (A * other.tke_energy.sum(1)).sum(), (A * k.sum(1)).sum(), atol=0, rtol=2e-14
    )
    a, w, _ = c.advance(adapter, a, receiver, w, cfg.physics_dt, cfg)
    assert a.tke_energy.sum() > 0 and torch.isfinite(a.tke_energy).all()
    path = tmp_path / "test.nc"
    c.save_restart(path, adapter, a, receiver, w, "test", {})
    p = c.read_checkpoint(path)
    c.check_state_layout(p, c.pack(adapter, a, receiver, w, "test", {}))
    b, z, _ = c.unpack(p, adapter, receiver, w, "test")
    assert torch.equal(b.tke_energy, a.tke_energy)
    first = c.advance(adapter, a, receiver, w, cfg.physics_dt, cfg)[0]
    second = c.advance(adapter, b, receiver, z, cfg.physics_dt, cfg)[0]
    assert torch.equal(first.tke_energy, second.tke_energy)
    assert torch.equal(first.atmosphere.entropy_content, second.atmosphere.entropy_content)
    del p["air"]["tke_energy"]
    with pytest.raises(ValueError, match="TKE"):
        c.check_state_layout(c.pack(adapter, a, receiver, w, "test", {}), p)


def test_tke_cli_legacy_restart(source, config, tmp_path):
    import json
    from dataclasses import asdict

    import xarray as xr

    path = tmp_path / "config.json"
    settings = asdict(config)
    settings.pop("atmosphere_turbulence")
    path.write_text(json.dumps(settings))
    run = tmp_path / "run"
    flags = ["--output", str(run)]
    assert (
        c.main(
            flags
            + [
                "--config",
                str(path),
                "--source",
                str(source),
                "--smoke-no-radiation",
                "--stop-after-days",
                str(60 / c.DAY),
            ]
        )
        == 0
    )
    assert (
        c.main(
            flags
            + [
                "--restart",
                "--energy-trace",
                "--atmosphere-turbulence",
                "tke",
                "--atmosphere-vertical-entropy",
                "local_upwind",
                "--stop-after-days",
                str(120 / c.DAY),
            ]
        )
        == 0
    )
    trace = [json.loads(line) for line in (run / "energy_stages.jsonl").read_text().splitlines()]
    entry = next(r for r in trace if r.get("stage") == "atmosphere_surface_exchange")
    assert entry["details"]["air_tke_residual_max_J_m2"] < 1.0e-8
    assert c.main(flags + ["--restart", "--stop-after-days", str(180 / c.DAY)]) == 0
    with xr.open_dataset(run / "restarts/restart_00000180.nc", decode_cf=False) as ds:
        assert ds.air_tke_energy.dims == ("cell", "air_interface")
        assert ds.air_tke_energy.units == "J m-2"
        assert (ds.air_tke_energy >= 0.0).all()
