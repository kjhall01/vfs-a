"""Node-local exchanges for coupled patches, runoff catchments and shelf faces."""
from math import prod

import torch


class SharedRows:
    """Workers write disjoint owner rows, read requested rows, then reuse the buffer."""

    def __init__(self, ctx, workers, capacity):
        self.buffer = ctx.RawArray("d", capacity)
        self.barrier = ctx.Barrier(workers)
        self.workers = workers

    def select(self, values, source_ids, requested_ids, count):
        tail = values.shape[1:]
        width = prod(tail)
        result = values.new_empty((len(requested_ids), *tail))
        if not width or not count:
            return result
        source = values.reshape(len(source_ids), width)
        dest = result.view(len(requested_ids), width)
        # Bound memory even for wide column memory or tracer arrays.
        capacity = len(self.buffer) * 8 // values.element_size()
        chunk = min(width, capacity // count)
        for start in range(0, width, chunk):
            size = min(chunk, width - start)
            shared = torch.frombuffer(self.buffer, dtype=values.dtype, count=count * size).view(count, size)
            shared.index_copy_(0, source_ids, source[:, start:start + size])
            self.barrier.wait()
            dest[:, start:start + size] = shared.index_select(0, requested_ids)
            self.barrier.wait()
        return result

    def maximum(self, rank, value):
        # Used for scalar flags and small vectors of column extrema.
        shape = (self.workers, *value.shape)
        shared = torch.frombuffer(self.buffer, dtype=value.dtype, count=prod(shape)).view(shape)
        shared[rank].copy_(value)
        self.barrier.wait()
        result = shared.amax(0)
        self.barrier.wait()
        return result


class RunoffRoute:
    """Sum area-weighted land sources at each owned outlet, in serial donor order."""

    def __init__(self, catchment, owners, rank):
        area = catchment.mesh.cell_area
        owned_land = owners[catchment.land] == rank
        owned_wet = owners[catchment.wet] == rank
        received = owned_wet[catchment.outlet]
        self.land_rows = owned_land.nonzero().flatten()
        self.received_rows = received.nonzero().flatten()
        self.land_area = area[catchment.land][owned_land]
        self.wet_area = area[catchment.wet][owned_wet]
        self.outlets = (owned_wet.long().cumsum(0) - 1)[catchment.outlet[received]]
        self.land_count = len(owned_land)

    def route(self, amount, exchange):
        if amount.shape != self.land_area.shape or amount.dtype != self.land_area.dtype:
            raise ValueError("expected one runoff amount per owned land cell")
        mass = exchange.select(amount * self.land_area, self.land_rows, self.received_rows, self.land_count)
        return torch.zeros_like(self.wet_area).index_add_(0, self.outlets, mass) / self.wet_area


class ShelfNeighbors:
    """Defer owned cells sharing an active face with a failed column."""

    def __init__(self, active_faces, owners, rank):
        self.rank = rank
        owned = owners == rank
        index = owned.long().cumsum(0) - 1
        left, right = active_faces.T
        self.owned = owned.nonzero().flatten()
        self.neighbors = torch.cat((right[owned[left]], left[owned[right]]))
        self.local = index[torch.cat((left[owned[left]], right[owned[right]]))]
        self.count = len(owners)

    def hold(self, failed, exchange):
        if failed.shape != self.owned.shape or failed.dtype != torch.bool:
            raise ValueError("expected one failure flag per owned column")
        neighbor_failed = exchange.select(failed, self.owned, self.neighbors, self.count)
        hold = failed.clone()
        hold[self.local[neighbor_failed]] = True
        return hold

    def remap(self, attempt, current, target, requested, exchange):
        """Retry from the same committed state on every rank after infeasibility."""
        from vfs.ocean.stratified.remap import ThermalProjectionInfeasible
        deferred = torch.zeros_like(requested)
        while True:
            failed = torch.zeros_like(requested)
            error = None
            try:
                result = attempt(torch.where(deferred[:, None], current, target))
            except ThermalProjectionInfeasible as exc:
                failed = exc.columns
                error = exc
            status = torch.tensor([error is not None])
            if not exchange.maximum(self.rank, status).item():
                return result, deferred
            additional = self.hold(failed, exchange) & requested & ~deferred
            progress = torch.tensor([bool(additional.any())])
            if not exchange.maximum(self.rank, progress).item():
                raise ThermalProjectionInfeasible("distributed remap cannot defer more columns", failed) from error
            deferred |= additional
