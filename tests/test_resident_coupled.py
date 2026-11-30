"""Owned cells, compact land rows and native edges survive repeated coupled steps."""
from dataclasses import replace

import pytest
import torch

pytest.importorskip("pyam21")
from test_coupled_campaign import config, source
from workflows.coupled import campaign
from workflows.coupled.resident_run import resident_workers


@pytest.mark.parametrize(("workers", "halo", "substeps"), [(2, 2, 0), (4, 5, 0), (8, 5, 0), (2, 2, 32)])
@torch.no_grad()
def test_coastal_workers_continue_through_ale(config, source, workers, halo, substeps):
    cfg = replace(config, coupled_workers=workers, halo=halo, ice_stress_substeps=substeps, cells=128, threads=1, shelf_redi=True, partial_cell_layers=True,
                  matched_shelf_momentum=True, ice_ocean_drag="native_edge", ale_dt=120)
    adapter, air, receiver, sea = campaign.build(cfg, source, None, island=True, smoke_no_radiation=True)
    mesh = adapter.model.mesh
    geometry = dict(land=receiver.land_surface.land.numpy(), height_m=campaign.island_height(mesh).numpy(),
                    depth_m=receiver.H.model.ocean.domain.depth[:, 0].numpy())
    payload = campaign.pack(adapter, air, receiver, sea, "test", {})
    with resident_workers(adapter, receiver, cfg, source, geometry, payload, exchange_fields=True) as workers:
        for _, rows in workers.parts:
            inside = torch.zeros(mesh.nCells, dtype=torch.bool)
            inside[rows["cell"].ids[rows["cell"].owned]] = True
            for _ in range(halo):
                incident = inside[mesh.cellsOnEdge].any(1)
                inside[mesh.cellsOnEdge[incident].flatten()] = True
            patch_cells = rows["cell"].ids
            assert torch.isin(inside.nonzero().flatten(), patch_cells).all()
            # Alignment may append up to 31 cells from the next ring.
            assert len(patch_cells) - int(inside.sum()) <= (-int(inside.sum())) % 32
            inside[mesh.cellsOnEdge[inside[mesh.cellsOnEdge].any(1)].flatten()] = True
            assert inside[patch_cells].all()
        for n in range(2):
            stop, report, surface = workers.campaign_step(cfg.physics_dt)
            flux = {}
            air, sea, serial = campaign.advance(adapter, air, receiver, sea, cfg.physics_dt, cfg,
                                                surface_amounts=flux, exchange_fields=flux)
            expected = campaign.pack(adapter, air, receiver, sea, "replay", {})
            expected["air"]["fingerprint"] = "replay"
            expected["flux"] = flux
            actual = workers.gather()
            assert stop == air.time_seconds
            assert report["ale_steps"] == n
            assert report.keys() == serial.keys()
            for key in ("ale_deferred_columns", "ale_changed_columns", "gm_limited_interfaces",
                        "tke_limited_interfaces", "tke_deferred_columns", "ice_sublimation_limited_tiles"):
                assert report[key] == serial[key]
            for key in ("external", "upstream", "gm_exchange_J_m2", "redi_exchange_J_m2"):
                assert report[key] == pytest.approx(serial[key], abs=1e-9)
            for key in ("precipitation", "evaporation"):
                torch.testing.assert_close(surface[key], flux[key], rtol=1e-13, atol=1e-14)
            # The local node ordering may select a different CPU math tail.
            # Retain field identity, dtype and shape checks for every native array.
            def compare(a, b):
                if isinstance(a, dict):
                    assert a.keys() == b.keys()
                    for key in a:
                        compare(a[key], b[key])
                elif isinstance(a, torch.Tensor):
                    torch.testing.assert_close(a, b, rtol=2e-12, atol=1e-12)
                else:
                    assert a == b
            compare(expected, actual)


def test_worker_budget(config):
    cfg = replace(config, resident_coupled=True, coupled_workers=4, threads=8,
                  ice_ocean_drag="native_edge", shelf_redi=True, partial_cell_layers=True)
    assert cfg.validate().coupled_workers == 4
    assert cfg.halo == 5
    for invalid in (1, 0, -2, 2.5, True):
        with pytest.raises(ValueError, match="halo must be an integer of at least 2"):
            replace(cfg, halo=invalid).validate()
    with pytest.raises(ValueError, match="divisible by coupled_workers"):
        replace(cfg, threads=6).validate()
    with pytest.raises(ValueError, match="coupled_workers must be"):
        replace(cfg, coupled_workers=3).validate()
