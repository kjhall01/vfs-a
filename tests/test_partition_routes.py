import multiprocessing as mp
from types import SimpleNamespace

import pytest
import torch

from workflows.coupled.partition_routes import RunoffRoute, ShelfNeighbors, SharedRows


def _probe(rank, exchange, result):
    torch.set_num_threads(1)
    owners = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 1])
    owners = torch.arange(len(owners)) % exchange.workers if exchange.workers > 2 else owners
    land = torch.tensor([True]*7 + [False, False])
    area = torch.arange(1, 10, dtype=torch.float64)
    outlet = torch.tensor([0, 0, 0, 1, 0, 0, 1])
    catchment = SimpleNamespace(land=land, wet=~land, mesh=SimpleNamespace(cell_area=area),
                                outlet=outlet, runoff_drop=area[land])
    route = RunoffRoute(catchment, owners, rank)
    for amount in (torch.tensor([1e16, 1., 1., 3., 1., 1., 4.], dtype=area.dtype),
                   area[land], area[land].square()):
        expected = torch.zeros_like(area[~land]).index_add_(0, outlet, amount*area[land])/area[~land]
        actual = route.route(amount[owners[land] == rank], exchange)
        assert torch.equal(actual, expected[owners[~land] == rank])
    faces = torch.tensor([[0,1],[0,2],[1,3],[2,3],[3,4],[4,5],[5,7],[4,7],[4,8]])
    shelf = ShelfNeighbors(faces, owners, rank)
    for cell in range(len(owners)):
        failed = torch.arange(len(owners)) == cell
        expected = failed.clone()
        expected[faces[failed[faces].any(1)].flatten()] = True
        assert torch.equal(shelf.hold(failed[owners == rank], exchange), expected[owners == rank])
    from vfs.ocean.stratified.remap import ThermalProjectionInfeasible
    local_ids = torch.arange(len(owners))[owners == rank]
    current = torch.ones((len(local_ids), 2), dtype=area.dtype)
    target = current * 2
    calls = []
    def attempt(candidate):
        calls.append(1)
        failed = (local_ids == 0) & (candidate[:,0] == 2)
        if failed.any():
            raise ThermalProjectionInfeasible("test column", failed)
        return candidate
    remapped, deferred = shelf.remap(attempt, current, target, torch.ones_like(local_ids, dtype=torch.bool), exchange)
    assert len(calls) == 2
    assert torch.equal(deferred, local_ids <= 2)
    assert torch.equal(remapped, torch.where(deferred[:,None], current, target))
    result.send(True)


@pytest.mark.parametrize("workers", [2, 4])
def test_cross_partition_routes(workers):
    ctx = mp.get_context("spawn")
    exchange = SharedRows(ctx, workers, 64)
    children = []
    results = []
    try:
        for rank in range(workers):
            rx, tx = ctx.Pipe(False)
            child = ctx.Process(target=_probe, args=(rank, exchange, tx))
            child.start()
            tx.close()
            children.append(child)
            results.append(rx)
        for rx in results:
            assert rx.poll(45) and rx.recv()
        for child in children:
            child.join(10)
            assert child.exitcode == 0
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
            child.join()
        for rx in results:
            rx.close()
