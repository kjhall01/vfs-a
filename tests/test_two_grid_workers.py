"""Two-grid ocean patches share a native state only at the exchange boundary."""
import csv
from dataclasses import asdict, replace
import json
from unittest.mock import patch

import pytest
import torch
import yaml

pytest.importorskip("pyam21")
from test_coupled_campaign import c, config, source, synthetic
from test_multiresolution import mesh
from workflows.coupled.ocean_workers import ocean_workers


@pytest.mark.parametrize("coastal,threads", [(True, 4), (False, 2)])
@torch.no_grad()
def test_patches_match_global_dynamics(config, source, coastal, threads):
    cfg = replace(config, resident_coupled=True, threads=threads, halo=2, ice_stress_substeps=2,
                  shelf_redi=True, partial_cell_layers=True, matched_shelf_momentum=True,
                  ice_ocean_drag="native_edge", ale_dt=120, ocean_dt=30,
                  ocean_dynamics_integrator="split_explicit", barotropic_dt=5,
                  ocean_dynamic_convection=True, ocean_ct_limiter="donor_entropy",
                  gm_energy_scheme="quadratic_funded_donor_parcel",
                  ocean_bottom_drag_coefficient=0.0025, ocean_penetrating_shortwave=True)
    with patch("workflows.pyam21.radiation.build_radiation", side_effect=synthetic):
        a, air, r, sea = c.build(cfg, source, "synthetic", island=coastal, ocean_mesh=mesh(256))
    ocean = sea.coupled.ocean
    s = ocean.ocean
    u = .04 * s.mesh.edge_xyz[:, :1] * r.H.model.ocean.domain.active_edge_layers
    moving = s.with_tensors(u, s.h, s.temp_h, s.salt_h, s.tracer_h)
    sea = replace(sea, coupled=replace(sea.coupled, ocean=replace(ocean, ocean=moving)))

    def compare(x, y):
        if isinstance(x, dict):
            assert x.keys() == y.keys()
            for key in x:
                compare(x[key], y[key])
        elif isinstance(x, torch.Tensor):
            torch.testing.assert_close(x, y, rtol=2.e-12, atol=1.e-12)
        else:
            assert x == y

    with pytest.raises(ValueError, match="active ocean worker"):
        c.advance(a, air, r, sea, cfg.physics_dt, cfg)
    t, w = air, sea
    with ocean_workers(r, sea, cfg) as workers:
        assert workers.air_threads == threads - 2
        for step in range(2):
            old = c.copy_tree(c.water_fields(w))
            air, sea, serial = c.advance(a, air, r, sea, cfg.physics_dt, replace(cfg, resident_coupled=False))
            previous = w
            t, w, report = c.advance(a, t, r, w, cfg.physics_dt, cfg, ocean_workers=workers)
            compare(c.water_fields(previous), old)
            compare(c.pack(a, air, r, sea, "test", {}), c.pack(a, t, r, w, "test", {}))
            assert report["ale_steps"] == step
            assert report.keys() == serial.keys()
            for key in serial:
                assert report[key] == pytest.approx(serial[key], rel=2.e-12, abs=1.e-9), key


def test_worker_restart_and_serial_fork(config, source, tmp_path):
    from test_pyam21_workflow import same_tree
    from workflows.coupled.multiresolution import main

    cfg = replace(config, shelf_redi=True, partial_cell_layers=True, matched_shelf_momentum=True,
                  ice_ocean_drag="native_edge", ice_stress_substeps=2, ale_dt=120,
                  ocean_dynamics_integrator="split_explicit", barotropic_dt=5)
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(asdict(cfg)))
    common = ["--source", str(source), "--smoke-no-radiation"]
    full, fork = tmp_path / "full", tmp_path / "fork"
    main(common + ["--config", str(path), "--ocean-cells", "96", "--output", str(full),
                   "--steps", "2", "--island", "--restart-every", "1", "--threads", "4",
                   "--resident-coupled", "--coupled-workers", "2", "--halo", "2"])
    main(common + ["--resume", str(full / "restarts/restart_00000060.nc"),
                   "--output", str(fork), "--steps", "1"])
    end = "restarts/restart_00000120.nc"
    same_tree(c.read_checkpoint(full/end), c.read_checkpoint(fork/end))
    with (fork/"timing.csv").open() as stream:
        row, = csv.DictReader(stream)
        assert float(row["advance_wall_s"]) > 0
        assert (row["seconds"], row["threads"], row["ocean_workers"], row["halo"]) == ("120", "4", "2", "2")
    serial = tmp_path / "serial"
    main(common + ["--resume", str(full/end), "--output", str(serial), "--steps", "1",
                   "--no-resident-coupled", "--threads", "1"])
    old = c.read_checkpoint(full/end)
    new = c.read_checkpoint(serial/end)
    assert old.pop("fingerprint") != new.pop("fingerprint")
    same_tree(old, new)
    with pytest.raises(ValueError, match="restart"):
        main(common + ["--restart", "--output", str(full), "--steps", "1", "--threads", "2"])
    path.write_text(yaml.safe_dump(asdict(replace(cfg, mixing_substeps=3))))
    with pytest.raises(ValueError, match="restart"):
        main(common + ["--resume", str(full/end), "--output", str(tmp_path/"changed"),
                       "--steps", "1", "--config", str(path), "--threads", "1"])


def test_scale_replay(config, source, tmp_path):
    from tools.profile_two_grid import main
    from workflows.coupled import multiresolution

    cfg = replace(config, shelf_redi=True, partial_cell_layers=True, matched_shelf_momentum=True,
                  ice_ocean_drag="native_edge", ice_stress_substeps=2, ale_dt=120)
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(asdict(cfg)))
    initial, results = tmp_path / "initial", tmp_path / "results"
    multiresolution.main(["--config", str(path), "--ocean-cells", "64", "--output", str(initial),
                          "--source", str(source), "--smoke-no-radiation", "--steps", "1"])
    main(["--resume", str(initial/"restarts/restart_00000060.nc"), "--source", str(source),
          "--output", str(results), "--warmup", "0", "--intervals", "1", "--threads", "2"])
    serial, workers = json.loads((results/"summary.json").read_text())
    assert serial["workers"] == 0 and workers["workers"] == 2
    assert serial["speedup"] == 1 and workers["speedup"] > 0
    assert len(workers["advance_s"]) == 1
    assert all(delta < 1e-9 for _, delta, _ in workers["field_differences"])
