"""Exercise the split through the same matched-shelf ocean as the campaign."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from test_coupled_campaign import c, config, source, same_tree
from vfs.ocean.barotropic import subcycle


def test_configuration_requires_fast_step_and_matched_mesh(config):
    cfg = replace(config, partial_cell_layers=True, shelf_redi=True, matched_shelf_momentum=True,
                  ocean_dynamics_integrator="split_explicit", ice_ocean_drag="native_edge", threads=4)
    good = replace(cfg, barotropic_dt=15)
    good.validate()
    replace(good, resident_coupled=True).validate()
    for change in (dict(barotropic_dt=None), dict(barotropic_dt=-1), dict(matched_shelf_momentum=False),
                   dict(ocean_dynamics_integrator="ssprk43")):
        with pytest.raises(ValueError, match="split_explicit|barotropic_dt"):
            replace(good, **change).validate()


@torch.no_grad()
def test_shelf_flux_matches_wave_and_restart_replays(config, source, tmp_path):
    cfg = replace(config, ocean_levels=8, ocean_depth_m=5000., top_layer_m=10.,
                  shelf_redi=True, partial_cell_layers=True, matched_shelf_momentum=True,
                  ocean_ct_limiter="ordinary_fct", ice_ocean_drag="native_edge",
                  ocean_dynamics_integrator="split_explicit", barotropic_dt=15)
    depths = np.resize([8., 40., 11., 5000., 5600., 300., 600., 2000.], cfg.cells)
    land = np.arange(cfg.cells) == 3
    geo = dict(land=land, depth_m=depths, height_m=300. * land)
    adapter, air, receiver, sea = c.build(cfg, source, None, smoke_no_radiation=True, geography=geo)
    initial = sea.coupled.ocean.ocean
    domain = receiver.H.model.ocean.domain
    mesh = initial.mesh
    u = .07 * mesh.edge_xyz[:, :1] * domain.active_edge_layers
    moving = initial.with_tensors(u, initial.h, initial.temp_h, initial.salt_h, initial.tracer_h)
    sea = replace(sea, coupled=replace(sea.coupled, ocean=replace(sea.coupled.ocean, ocean=moving)))
    waves = []

    def capture(*args, **kwargs):
        wave = subcycle(*args, **kwargs)
        waves.append(wave)
        return wave

    with patch("vfs.ice.split_explicit.subcycle", side_effect=capture):
        stage, _ = receiver.snow.dynamics_step(sea, cfg.ocean_dt, integrator="split_explicit",
                                               barotropic_dt=cfg.barotropic_dt, drag=False)
    assert waves
    end = stage.coupled.ocean.ocean
    torch.testing.assert_close(end.column.eta(end.h), waves[-1].eta, atol=4e-12, rtol=1e-11)
    assert end.u_e[~domain.active_edge_layers].count_nonzero() == 0
    for field in ("h", "salt_h", "temp_h", "tracer_h"):
        before = getattr(moving, field)
        if before is None:
            continue
        area = mesh.cell_area.reshape(-1, *([1] * (before.ndim - 1)))
        torch.testing.assert_close((area * before).sum((0, 1)), (area * getattr(end, field)).sum((0, 1)),
                                   rtol=1e-14, atol=0.)

    identity = c.fingerprint(cfg, adapter, True)
    air, sea, _ = c.advance(adapter, air, receiver, sea, cfg.physics_dt, cfg)
    path = tmp_path / "restart.nc"
    c.save_restart(path, adapter, air, receiver, sea, identity, {})
    restored_air, restored_sea, _ = c.unpack(c.read_checkpoint(path), adapter, receiver, sea, identity)
    a, s, report = c.advance(adapter, air, receiver, sea, cfg.physics_dt, cfg)
    b, t, replay = c.advance(adapter, restored_air, receiver, restored_sea, cfg.physics_dt, cfg)
    same_tree(c.pack(adapter, a, receiver, s, identity, {}), c.pack(adapter, b, receiver, t, identity, {}))
    assert report == replay


@torch.no_grad()
def test_nonlinear_wave_converges_to_native_hamiltonian_solution(config, source):
    from vfs.geometry.mesh import VoronoiMesh

    cfg = replace(config, cells=48, ocean_levels=6, ocean_depth_m=5000., top_layer_m=10.,
                  shelf_redi=True, partial_cell_layers=True, matched_shelf_momentum=True,
                  backscatter=False, ice_ocean_drag="native_edge", ocean_ct_limiter="ordinary_fct")
    # A compact sphere gives fine-grid wave Courant numbers at modest test cost.
    mesh = VoronoiMesh(cfg.cells, radius=650000., lloyd_iters=0, rotation_scheme="compatible")
    land = np.arange(cfg.cells) == 7
    geography = dict(land=land, depth_m=np.resize([4000., 5000., 3400., 2800.], cfg.cells),
                     height_m=100. * land)
    _, _, receiver, sea = c.build(cfg, source, None, smoke_no_radiation=True, mesh=mesh, geography=geography)
    s = sea.coupled.ocean.ocean
    h = s.h.clone()
    h[:, 0] += torch.as_tensor(~land) * .3 * mesh.cell_xyz[:, 1]
    water = s.with_tensors(s.u_e, h, 10. * h, 35. * h, s.tracer_h)
    ice = sea.coupled.ice
    bare = replace(ice, area=0. * ice.area, velocity=0. * ice.velocity, volume=0. * ice.volume)
    sea = replace(sea, coupled=replace(sea.coupled, ocean=replace(sea.coupled.ocean, ocean=water),
                                       ice=bare), snow_mass=0. * sea.snow_mass, cold_content=0. * sea.cold_content)
    initial_energy = receiver.snow.total_energy(sea)

    def evolve(dt, integrator, duration=2400):
        out = sea
        for _ in range(duration // dt):
            out, _ = receiver.snow.dynamics_step(out, dt, integrator=integrator,
                                                  barotropic_dt=dt / 8, drag=False)
        o = out.coupled.ocean.ocean
        drift = (receiver.snow.total_energy(out) - initial_energy) / mesh.cell_area.sum()
        return o.column.eta(o.h), o.u_e, drift

    reference = evolve(60, "ssprk43")
    coarse = evolve(1200, "split_explicit")
    fine = evolve(600, "split_explicit")
    for k in (0, 1):
        assert (coarse[k] - reference[k]).norm() > 3. * (fine[k] - reference[k]).norm()
    assert fine[2].abs() < coarse[2].abs()

    # Detect secular rotational splitting error against the wave's own energy
    # scale. Absolute thermal enthalpy would obscure several orders of magnitude.
    mechanical = receiver.H.model.energy.base.mechanical
    initial_wave = mechanical.terms(water)["free_surface"] / mesh.cell_area.sum()
    _, _, day_drift = evolve(1200, "split_explicit", duration=86400)
    assert day_drift.abs() < 0.01 * initial_wave
