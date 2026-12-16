"""Regression checks for the atmospheric stage and collective limiter decisions."""

from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pipe

import torch

from vfs.atmosphere.bounded_transport import bounded_transfer
from workflows.pyam21.dynamics import _advect_tke
from workflows.pyam21.resident import _Collective


def test_collective_limiter_and_subcycled_donor():
    cells = torch.arange(12)
    edges = cells
    south = cells < 6
    nodes = torch.arange(24).reshape(-1, 2)
    left = torch.cat((nodes.flatten(), nodes[:, 0]))
    right = torch.cat((nodes.roll(-1, 0).flatten(), nodes[:, 1]))
    mass = torch.ones(24, dtype=torch.float64)
    amounts = mass[:, None].expand(-1, 2) * 0.5
    carrier = torch.cat((torch.full_like(mass, 2), torch.zeros_like(mass[:12])))
    flux = carrier[:, None].expand(-1, 2).clone() * 0.5
    # Only southern owned amounts violate a floor in the high-order update.
    flux[0] = flux.new_tensor([1.9, 0.1])
    expected, _, report = bounded_transfer(mass, amounts, left, right, carrier, flux)
    assert report["substeps"] == 3
    shared = torch.empty((12, 2, 4), dtype=mass.dtype)
    peers = Pipe()

    def run(rank):
        owned = south if rank == 0 else ~south
        collective = _Collective(
            peers[rank], (cells, edges, owned, owned), cells[owned], [shared]
        )
        local = amounts.clone()
        local.reshape(12, 2, 2)[~owned] = -123.0
        collective.refresh_donor(local)
        assert torch.equal(local, amounts)
        actual, _, info = bounded_transfer(
            mass, local, left, right, carrier, flux, partition=collective
        )
        assert info["substeps"] == report["substeps"]
        assert torch.equal(actual, expected)

        # Only the south needs three TKE donor steps. Truncate the halo
        # fluxes so the remote mass and energy must both come from owners.
        m = torch.where(south[:, None], 1., 3.).expand(-1, 2).to(mass)
        k = (1 + nodes).to(mass)
        i, j = nodes.flatten(), nodes.roll(-1, 0).flatten()
        f = torch.full_like(mass, 2)
        expected_k = _advect_tke(k, (m, i, j, f), 1.)
        f[~(owned[i // 2] | owned[j // 2])] = 0
        actual_k = _advect_tke(k, (m, i, j, f), 1., collective)
        torch.testing.assert_close(actual_k, expected_k, rtol=0, atol=0)
        torch.testing.assert_close(actual_k.sum(), k.sum())

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            list(executor.map(run, range(2)))
    finally:
        for peer in peers:
            peer.close()
