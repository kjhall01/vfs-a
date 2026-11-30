"""CPU gather for the ordered horizontal/vertical faces built by _carrier_graph."""

import numpy as np
import torch


class FixedMeshTransport:
    def __init__(self, mesh, *, backend="inductor"):
        if mesh.cellsOnEdge.device.type != "cpu":
            raise ValueError("fixed mesh transport requires a CPU mesh")
        self.n_edges = mesh.nEdges
        self.n_cells = mesh.nCells
        self.slots = []
        for owners in mesh.cellsOnEdge.T.numpy():
            counts = np.bincount(owners, minlength=mesh.nCells)
            slots = np.full((counts.max(), mesh.nCells), -1, dtype=np.int64)
            counts.fill(0)
            for edge, cell in enumerate(owners):
                slots[counts[cell], cell] = edge
                counts[cell] += 1
            self.slots.append(torch.from_numpy(slots))
        self.reduce = torch.compile(self._reduce, backend=backend, fullgraph=True, dynamic=False)

    def _reduce(self, flux, outgoing):
        # With N interfaces, E*N horizontal faces precede C*(N-1) vertical faces.
        channels = flux.shape[1]
        levels = (flux.shape[0] + self.n_cells) // (self.n_edges + self.n_cells)
        horizontal, vertical = flux.split(
            (self.n_edges * levels, self.n_cells * (levels - 1)), dim=0
        )
        horizontal = horizontal.reshape(self.n_edges, levels, channels)
        vertical = vertical.reshape(self.n_cells, levels - 1, channels)
        zero = flux.new_zeros((self.n_cells, 1, channels))
        total = zero.expand(-1, levels, -1)

        # Match the two index_add passes exactly: first left endpoints, then right.
        # Within each pass, visit horizontal edges by ID, then the vertical face.
        for side, slots in enumerate(self.slots):
            for edges in slots.unbind():
                value = horizontal[edges.clamp_min(0)]
                value = torch.where(edges[:, None, None] >= 0, value, 0.)
                if outgoing:
                    demand = value if side == 0 else -value
                    total = total + demand.clamp_min(0)
                else:
                    total = total - value if side == 0 else total + value
            value = (torch.cat((vertical, zero), dim=1) if side == 0
                     else torch.cat((zero, vertical), dim=1))
            if outgoing:
                demand = value if side == 0 else -value
                total = total + demand.clamp_min(0)
            else:
                total = total - value if side == 0 else total + value
        return total.reshape(-1, channels)
