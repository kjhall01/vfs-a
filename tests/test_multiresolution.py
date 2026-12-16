"""Reciprocal coupling, flux partition, physical budgets and native output."""
import csv
from dataclasses import asdict, replace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import xarray as xr
import yaml

pytest.importorskip("pyam21")
from test_coupled_campaign import c, config, source, synthetic
from test_pyam21_workflow import same_tree
from vfs import VoronoiMesh
from workflows.coupled import multiresolution
from workflows.coupled.driver import exchange_step
from workflows.coupled.overlap import prepare_exchange, reduce_exchange
from workflows.exchange import Exchange, OverlapTiles
from workflows.pyam21.surface import fund_ice_sublimation, prepare_surface, tile_fluxes


def mesh(n):
    return VoronoiMesh(n, lloyd_iters=0, verbose=False, rotation_scheme="compatible")


def build(config, source, ocean_cells, radiation):
    with patch("workflows.pyam21.radiation.build_radiation", side_effect=synthetic):
        return c.build(config, source, "synthetic" if radiation else None,
                       smoke_no_radiation=not radiation, ocean_mesh=mesh(ocean_cells))


def test_matching_mesh_reproduces_existing_exchange(source, config):
    # Rebuild the surface object from the same generators in the same order.
    cfg = replace(config, ocean_penetrating_shortwave=True, ice_ocean_drag="native_edge",
                  ice_stress_substeps=2)
    with patch("workflows.pyam21.radiation.build_radiation", side_effect=synthetic):
        a0, t0, r0, s0 = c.build(cfg, source, "synthetic")
    a, t, r, s = build(cfg, source, cfg.cells, True)
    assert r.exchange_grid.identity and a.model.mesh is not s.coupled.ocean.ocean.mesh
    for n in range(2):
        t0, s0, y0 = c.advance(a0, t0, r0, s0, cfg.physics_dt, cfg)
        t, s, y = c.advance(a, t, r, s, cfg.physics_dt, cfg)
        same_tree(c.pack(a, t, r, s, "same", y), c.pack(a0, t0, r0, s0, "same", y0))


@pytest.mark.parametrize("radiation,substeps", [(True, 0), (True, 3), (False, 2)])
def test_first_law_and_moving_ice(config, source, radiation, substeps):
    cfg = replace(config, ice_ocean_drag="native_edge", ice_stress_substeps=substeps,
                  ocean_penetrating_shortwave=True)
    adapter, air, receiver, sea = build(cfg, source, 83, radiation)
    grid = receiver.exchange_grid
    a, b = grid.air.cell_area, grid.surface.cell_area
    wet = sea.coupled.ocean
    s = wet.ocean
    u = .07 * s.mesh.edge_normal[:, :1].expand_as(s.u_e)
    moving = s.with_tensors(u, s.h, s.temp_h, s.salt_h, s.tracer_h)
    ice = sea.coupled.ice
    assert ice.area.max() > 0
    drift = torch.where(receiver.H.metric(sea.coupled) > 0, .02 * s.mesh.edge_normal[:, 1:2], 0.)
    sea = replace(sea, coupled=replace(sea.coupled, ocean=replace(wet, ocean=moving),
                                       ice=replace(ice, velocity=drift)))
    for n in range(2):
        before = c.inventories(adapter, air, receiver, sea)
        with patch.object(receiver, "finish", wraps=receiver.finish) as finish:
            t, end, x, ar, sr = exchange_step(adapter, air, receiver, sea, 60)
        y = finish.call_args.args[2]
        after = c.inventories(adapter, t, receiver, end)
        forcing = (a * (x.toa + ar.energy_changes["am2_energy_residual"])).sum()/a.sum()
        assert abs(after["energy"] - before["energy"] - forcing) < 2.e-5
        assert abs(after["water"] - before["water"]) < 4.e-10
        assert torch.equal(end.coupled.ocean.ocean.salt_h, s.salt_h)
        assert sr.energy_residual.abs().max() < 2.e-5
        assert sr.water_residual.abs().max() < 1.e-10
        assert abs(a @ x.water - b @ y.water) / a.sum() < 1.e-15
        audit = ar.column_result["exchange_budget"]
        assert abs(audit["stress_work_difference_J_m2"]) < 1.e-12
        assert abs(audit["energy_difference_J_m2"]) < 2.e-10
        assert 0 < audit["angular_impulse_relative"] < 1.
        for key in x.terms:
            assert abs(a @ x.terms[key] - b @ y.terms[key]) / a.sum() < 2.e-10, key
        # Check the net *native* impulses for both recipient fluids. This
        # includes rain/snow, evaporation and condensation, plus stress.
        want = receiver.wind.transpose((-b[:, None]*(y.water_impulse + y.stress.sum(1)))[:, None])
        scale = want.abs().max()
        torch.testing.assert_close(sr.ocean_impulse + sr.ice_impulse, want,
                                   rtol=2.e-13, atol=float(scale)*2.e-15)
        expected = adapter.mapping.transpose((a[:, None] * x.water_impulse)[:, None])
        torch.testing.assert_close(ar.carrier_impulse[:, -1:], expected)
        for name, values in ar.column_result["link_fluxes"].items():
            assert len(values) == len(grid.area)
            torch.testing.assert_close(grid.air_mean(values).sum(1), ar.fluxes[name],
                                       rtol=1.e-12, atol=1.e-13)
        assert len(x.rain) == cfg.cells and len(y.rain) == 83
        if radiation:
            assert torch.any(sr.subsurface_shortwave > 0)
            assert (sr.subsurface_shortwave <= y.tile_shortwave[:, 0]).all()
            assert abs(a @ x.sw_surface - b @ y.tile_shortwave.sum(1)) / a.sum() < 1.e-10
        else:
            assert not sr.subsurface_shortwave.any()
        air, sea = t, end


def test_overlapping_columns_cannot_spend_the_same_ice_twice(source, config):
    a, _, r, sea = build(config, source, 68, False)
    g = r.exchange_grid
    tiles = OverlapTiles.gather(g, r.tiles(sea))
    one = torch.ones_like(g.air.cell_area)
    zero = torch.zeros_like(one)
    share = torch.tensor([.2, .4, .4], dtype=one.dtype).expand(len(g.area), -1)
    stock = torch.tensor([.04, .14], dtype=one.dtype).expand(len(g.area), -1)
    tiles = replace(tiles, fraction=share, frozen_mass=stock)
    vd = dict(dtmass=one, delta_t=zero, dflux_t=zero, delta_tr=zero[:, None],
              dflux_tr=zero[:, None], delta_u=zero, delta_v=zero)
    # The second ice category binds only after the first humidity re-solve.
    raw = [dict(flux_q=q*one[g.i], dedq_atm=-one[g.i], **{k: zero[g.i] for k in (
        "flux_t", "flux_u", "flux_v", "dhdt_atm", "dhdt_surf", "dedq_surf",
        "dedt_surf", "dtaudu_atm", "dtaudv_atm")}) for q in (0., 1., .6)]
    sfc = {k: g.air_mean(sum(share[:, i]*r[k] for i, r in enumerate(raw))) for k in raw[0]}
    cpl = a.physics.couple(vd, sfc, {}, update_ocean=False)
    assert (.4 * (.6 - cpl["delta_q"]) < .14).all()
    cpl, raw, info = fund_ice_sublimation(a.physics, vd, {}, sfc, cpl, tiles, 1., raw)
    assert info["ice_sublimation_limited"].all()
    q = tile_fluxes(raw, tiles, vd, cpl)["flux_q"]
    assert torch.bincount(g.j).max() > 1
    torch.testing.assert_close(g.surface_mean(q[:, 1:]), stock[:g.surface.nCells])
    torch.testing.assert_close(g.air_mean(q.sum(-1)), cpl["flux_q"])


def test_stress_on_last_ice_does_work_on_exposed_water(source, config):
    cfg = replace(config, ice_ocean_drag="native_edge", ice_stress_substeps=3)
    a, air, r, sea = build(cfg, source, 68, False)
    g = r.exchange_grid
    native = r.tiles(sea)
    tiles = OverlapTiles.gather(g, native)
    start = prepare_surface(air, tiles)
    col, geo = a.mapping.columns(start.atmosphere, start.cloud_fraction)
    out, *_ = a.column_call(start, 60, col, geo, surface_tiles=tiles)
    # Exhaust every bit of frozen stock under a finite zonal ice stress.
    out["ice_sublimation_limited"] = tiles.frozen_mass > 0
    out["ice_sublimation_withheld"] = torch.zeros_like(tiles.frozen_mass)
    for field in ("lprec", "fprec"):
        out[field] = torch.zeros_like(out[field])
    flux = out["link_fluxes"]
    flux["flux_q"] = torch.zeros_like(flux["flux_q"])
    flux["flux_v"] = torch.zeros_like(flux["flux_v"])
    flux["flux_u"] = torch.zeros_like(flux["flux_u"])
    flux["flux_u"][:, 1:] = -.1 * tiles.fraction[:, 1:]
    links = Exchange.from_am2(a, start, 60, col, out, tiles)
    end, x, y, (water, ice, _) = prepare_exchange(r, sea, native, tiles, links, out)
    assert native.frozen_mass.max() > 0 and not end.coupled.ice.volume.any()
    assert not end.coupled.ice.velocity.any() and not ice.any()
    b = g.surface.cell_area
    expected = r.wind.transpose((-b[:, None] * y.stress.sum(1))[:, None])
    torch.testing.assert_close(water, expected)
    # Both grids started from rest. All work ends up in the liquid kick.
    gain = (water * end.coupled.ocean.ocean.u_e[:, :1]).sum() / 2
    assert gain > 0
    torch.testing.assert_close(g.air.cell_area @ x.terms["stress_work"], -gain)


def test_canceling_mass_preserves_water_momentum(source, config):
    a, air, r, sea = build(config, source, 68, False)
    g = r.exchange_grid
    tiles = OverlapTiles.gather(g, r.tiles(sea))
    start = prepare_surface(air, tiles)
    col, geo = a.mapping.columns(start.atmosphere, start.cloud_fraction)
    out, *_ = a.column_call(start, 60, col, geo, surface_tiles=tiles)
    links = Exchange.from_am2(a, start, 60, col, out, tiles)
    # Exactly compensating upward and downward mass, different donors.
    p, q = (g.i == 0).nonzero().flatten()[:2]
    vapor = torch.zeros_like(links.vapor)
    vapor[p, 0], vapor[q, 0] = 1., -g.area[p]/g.area[q]
    v = torch.zeros_like(links.vapor_velocity)
    v[p, 0] = a.mapping.east[0]
    links = replace(links, vapor=vapor, vapor_velocity=v, rain=links.rain*0, snow=links.snow*0)
    result = reduce_exchange(links, tiles, surface=False)
    assert result.water[0].abs() < 1.e-15
    torch.testing.assert_close(result.water_impulse[0], g.air_weight[p]*v[p, 0])


def test_cli_native_snapshots_and_schedules(config, source, tmp_path):
    cfg = replace(config, shelf_redi=True, partial_cell_layers=True, matched_shelf_momentum=True,
                  ocean_dynamics_integrator="split_explicit", barotropic_dt=10,
                  ice_ocean_drag="native_edge", ocean_bottom_drag_coefficient=.0025,
                  ocean_penetrating_shortwave=True, atmosphere_turbulence="tke",
                  ocean_dynamic_convection=True, ale_dt=120)
    path = tmp_path/"case.yaml"
    path.write_text(yaml.safe_dump(asdict(cfg)))
    root = tmp_path/"run"
    args = ["--config", str(path), "--source", str(source), "--ocean-cells", "64",
            "--steps", "2", "--radiation-data", "synthetic", "--output", str(root)]
    with patch("workflows.pyam21.radiation.build_radiation", side_effect=synthetic):
        assert multiresolution.main(args) == 0
    with (root/"diagnostics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(x["seconds"]) for x in rows] == [0, 60, 120]
    assert float(rows[-1]["ale_steps"]) == 1
    assert float(rows[-1]["ocean_bottom_drag_tke_J_m2"]) > 0
    assert float(rows[-1]["ocean_subsurface_shortwave_J_m2"]) > 0
    with (root/"exchange.csv").open() as f:
        transfers = list(csv.DictReader(f))
    assert [int(x["seconds"]) for x in transfers] == [60, 120]
    assert max(abs(float(x["energy_difference_J_m2"])) for x in transfers) < 1.e-9
    for part, size, var in (("atmos", 16, "precipitation"), ("ocean", 64, "sst")):
        with xr.open_dataset(root/part/"snapshots/state_00000120.nc", decode_cf=False) as ds:
            assert ds.sizes["cell"] == size and ds.sizes["edge"] == 3*size - 6
            assert ds[var].shape == (1, size)
            assert ("ocean_temperature" in ds) == (part == "ocean")
            assert ("air_temperature" in ds) == (part == "atmos")
    with pytest.raises(SystemExit):
        multiresolution.main(args)


def test_invalid_two_grid_configuration(config, source):
    land = np.arange(config.cells) == 0
    geography = dict(land=land, height_m=land * 500., depth_m=np.full(config.cells, 200.))
    with pytest.raises(ValueError, match="coastal geometry"):
        c.build(config, source, None, geography=geography, ocean_mesh=mesh(64), smoke_no_radiation=True)
    with pytest.raises(ValueError, match="serial"):
        c.build(replace(config, compile=True), source, None, ocean_mesh=mesh(64), smoke_no_radiation=True)


@torch.no_grad()
def test_coastal_matching_mesh_replays_shared_grid(config, source):
    cfg = replace(config, ocean_penetrating_shortwave=True)
    with patch("workflows.pyam21.radiation.build_radiation", side_effect=synthetic):
        a0, t0, r0, s0 = c.build(cfg, source, "synthetic", island=True)
        a, t, r, s = c.build(cfg, source, "synthetic", island=True, ocean_mesh=mesh(cfg.cells))
    assert r.exchange_grid.identity
    for _ in range(2):
        t0, s0, y0 = c.advance(a0, t0, r0, s0, cfg.physics_dt, cfg)
        t, s, y = c.advance(a, t, r, s, cfg.physics_dt, cfg)
        same_tree(c.pack(a, t, r, s, "same", y), c.pack(a0, t0, r0, s0, "same", y0))


@torch.no_grad()
def test_mixed_coast_runoff_energy_and_reaction(config, source):
    cfg = replace(config, ocean_penetrating_shortwave=True, ice_ocean_drag="native_edge",
                  ice_stress_substeps=2, shelf_redi=True, partial_cell_layers=True,
                  matched_shelf_momentum=True)
    surface = mesh(83)
    mask = surface.cell_xyz[:, 0].numpy() > 0.2
    geo = dict(land=mask, height_m=mask * 800., depth_m=np.linspace(40., 200., len(mask)))
    with patch("workflows.pyam21.radiation.build_radiation", side_effect=synthetic):
        a, air, r, sea = c.build(cfg, source, "synthetic", geography=geo, ocean_mesh=surface)
    g, l = r.exchange_grid, r.land_surface
    A, B = g.air.cell_area, g.surface.cell_area
    assert l.mesh is g.surface
    assert ((r.air_land_fraction > .1) & (r.air_land_fraction < .9)).any()
    torch.testing.assert_close(A @ r.air_land_fraction, B[l.land].sum())
    torch.testing.assert_close(a.model.column.phi_s, r.air_land_fraction * 7840.)
    assert sea.coupled.ocean.ocean.column.active_layers[l.wet].sum(-1).min() < cfg.ocean_levels
    air = replace(air, atmosphere=replace(air.atmosphere, u_e=torch.full_like(air.atmosphere.u_e, 2.)))
    sea = replace(sea, land=l.column.initialize(sea.land.skin, soil_water=150.))
    coast = r.H.model.ocean.domain.coast_edge
    for _ in range(2):
        old = c.inventories(a, air, r, sea)
        with patch.object(r, "finish", wraps=r.finish) as finish:
            t, end, x, ar, sr = exchange_step(a, air, r, sea, 60)
        y = finish.call_args.args[2]
        runoff = sea.land.water() - end.land.water() - y.water[l.land]
        assert sr.runoff_received.max() > 0
        torch.testing.assert_close(sr.runoff_received, l.cells(0., l.route(runoff)), atol=2.e-12, rtol=0.)
        torch.testing.assert_close(sr.runoff_gravity_heat, 7840. * sr.runoff_received)
        assert not end.coupled.ocean.ocean.u_e[coast].any()
        assert not end.coupled.ice.velocity[coast].any()
        assert not end.coupled.ice.volume[l.land].any()
        assert sr.support_impulse[coast].abs().max() > 0
        assert not sr.subsurface_shortwave[l.land].any()
        assert not ar.column_result["open_water_shortwave"][l.land].any()
        assert y.sw_surface[l.land].max() > 0
        force = -B[:, None] * (y.water_impulse + y.stress.sum(1))
        torch.testing.assert_close(sr.support_impulse + sr.ocean_impulse + sr.ice_impulse,
                                   r.wind.transpose(force[:, None]), atol=.1, rtol=2.e-12)
        for k in x.terms:
            assert abs(A @ x.terms[k] - B @ y.terms[k]) / A.sum() < 2.e-10, k
        assert sr.water_residual.abs().max() < 1.e-10
        assert sr.energy_residual.abs().max() < 2.e-5
        new = c.inventories(a, t, r, end)
        forcing = A @ (x.toa + ar.energy_changes["am2_energy_residual"]) / A.sum()
        assert abs(new["energy"] - old["energy"] - forcing) < 2.e-5
        assert abs(new["water"] - old["water"]) < 4.e-10
        assert new["salt"] == old["salt"]
        air, sea = t, end


@torch.no_grad()
def test_link_evaporation_cannot_double_spend_land(config, source):
    a, air, r, sea = c.build(config, source, None, smoke_no_radiation=True, island=True, ocean_mesh=mesh(64))
    g, l = r.exchange_grid, r.land_surface
    assert torch.bincount(g.j)[l.land].max() > 1
    soil = l.column.initialize(torch.full_like(sea.land.skin, 310.), soil_water=0.)
    sea = replace(sea, land=replace(soil, canopy=torch.full_like(soil.canopy, 1.e-7)))
    native = r.tiles(sea)
    tiles = replace(native, availability=torch.ones_like(native.availability))
    with patch.object(r, "tiles", return_value=tiles), patch.object(r, "finish", wraps=r.finish) as finish:
        _, end, _, ar, _ = exchange_step(a, air, r, sea, 600)
    y = finish.call_args.args[2]
    torch.testing.assert_close(y.vapor[l.land, 0], sea.land.canopy, atol=1.e-20, rtol=0.)
    assert end.land.canopy.min() >= 0
    q = ar.column_result["link_fluxes"]["flux_q"]
    torch.testing.assert_close(g.air_mean(q.sum(-1)), ar.fluxes["flux_q"], atol=1.e-15, rtol=0.)
    assert y.vapor[l.wet, 0].max() > sea.land.canopy.max()


@pytest.mark.parametrize("coastal", [True, False])
def test_two_grid_restart_cli_bitwise(config, source, tmp_path, coastal):
    cfg = replace(config, shelf_redi=True, partial_cell_layers=True, matched_shelf_momentum=True,
                  ocean_dynamics_integrator="split_explicit", barotropic_dt=10, ale_dt=120,
                  atmosphere_turbulence="tke", ocean_penetrating_shortwave=True)
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(asdict(cfg)))
    full, branch = tmp_path / "full", tmp_path / "branch"
    common = ["--source", str(source), "--radiation-data", "synthetic"]
    args = ["--config", str(path), "--ocean-cells", "64", "--output", str(full),
            "--steps", "3", "--restart-every", "1"]
    if coastal:
        args.append("--island")
    first = full / "restarts/restart_00000060.nc"
    with patch("workflows.pyam21.radiation.build_radiation", side_effect=synthetic):
        multiresolution.main(common + args)
        multiresolution.main(common + ["--resume", str(first), "--output", str(branch), "--steps", "1"])
        multiresolution.main(common + ["--restart", "--output", str(branch), "--steps", "1"])
        with pytest.raises(ValueError, match="restart"):
            multiresolution.main(common + ["--resume", str(first), "--output", str(tmp_path/"bad"),
                                           "--steps", "1", "--ocean-cells", "63"])
    for stamp in ("00000060", "00000120", "00000180"):
        name = f"restarts/restart_{stamp}.nc"
        same_tree(c.read_checkpoint(full / name), c.read_checkpoint(branch / name))
    for name, start in (("exchange.csv", 120), ("diagnostics.csv", 60)):
        def rows(directory):
            with (directory/name).open() as f:
                return [row for row in csv.DictReader(f) if int(row["seconds"]) >= start]
        assert rows(full) == rows(branch)
    with xr.open_dataset(first, decode_cf=False) as ds:
        assert ds.air_atmosphere_u_e.dims == ("air_edge", "air_level")
        assert ds.ocean_u_e.dims == ("surface_edge", "ocean_level")
        assert ds.snow_mass.dims == ("surface_cell", "category")
    if coastal:
        snapshot = "snapshots/state_00000180.nc"
        with xr.open_dataset(branch/"land"/snapshot) as land, xr.open_dataset(branch/"ocean"/snapshot) as ocean:
            assert land.sizes["cell"] == 64
            np.testing.assert_array_equal(land.land_cell_index, np.flatnonzero(ocean.land_mask))
            assert np.isnan(ocean.sst[0].values[ocean.land_mask.values.astype(bool)]).all()
        with xr.open_dataset(branch/"atmos"/snapshot) as air:
            assert air.sizes["cell"] == 16
            assert ((air.land_fraction > 0) & (air.land_fraction < 1)).any()


def test_restart_checks_both_meshes_geography_and_clock(config, source, tmp_path):
    from netCDF4 import Dataset
    from workflows.coupled.grid_io import write_geography, write_mesh, read_mesh

    model = tmp_path / "model.yaml"
    model.write_text(yaml.safe_dump(asdict(config)))
    air_mesh, surface_mesh = tmp_path / "air.nc", tmp_path / "coast.nc"
    geography = tmp_path / "geo.nc"
    xyz = mesh(51).cell_xyz.numpy()
    write_mesh(air_mesh, mesh(config.cells).cell_xyz.numpy())
    write_mesh(surface_mesh, xyz)
    _, sha = read_mesh(surface_mesh)
    mask = xyz[:, 1] > 0.
    geo = dict(land=mask, height_m=mask * 100., depth_m=np.where(mask, 0., 190.))
    write_geography(geography, geo, xyz, sha)
    common = ["--source", str(source), "--steps", "1"]
    root = tmp_path / "earth"
    multiresolution.main(common + ["--config", str(model), "--mesh", str(air_mesh),
                                   "--ocean-mesh", str(surface_mesh), "--geography", str(geography),
                                   "--smoke-no-radiation", "--output", str(root)])
    checkpoint = root / "restarts/restart_00000060.nc"
    output = tmp_path / "bad"
    resume = common + ["--resume", str(checkpoint), "--output", str(output)]
    geo["depth_m"][~mask] -= 5.
    write_geography(geography, geo, xyz, sha)
    with pytest.raises(ValueError, match="restart"):
        multiresolution.main(resume + ["--geography", str(geography)])
    for opt, file in (("--mesh", air_mesh), ("--ocean-mesh", surface_mesh)):
        wrong = tmp_path / "permuted.nc"
        write_mesh(wrong, np.roll(read_mesh(file)[0], 1, axis=0))
        with pytest.raises(ValueError, match="restart"):
            multiresolution.main(resume + [opt, str(wrong)])
    assert not output.exists()
    # A stale CSV tail after interruption must not duplicate the next step.
    for name in ("exchange.csv", "diagnostics.csv"):
        with (root / name).open("a") as f:
            f.write("120,stale\n")
    for file in (model, air_mesh, surface_mesh, geography):
        file.unlink()
    multiresolution.main(common + ["--restart", "--output", str(root)])
    for name in ("exchange.csv", "diagnostics.csv"):
        with (root / name).open() as f:
            assert [x["seconds"] for x in csv.DictReader(f)].count("120") == 1
        assert "stale" in next((root / "history").glob("*/" + name)).read_text()
    with Dataset(checkpoint, "r+") as ds:
        ds["time"][...] = 0
    with pytest.raises(ValueError, match="clock"):
        multiresolution.main(resume)
