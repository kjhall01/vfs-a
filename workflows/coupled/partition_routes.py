"""Static cross-partition routes for the coastal coupled interval.

Each rank keeps its owned rows in global cell order. The caller supplies
one duplex connection between ranks; both enter the same operation in order.
"""
import torch


def _exchange(rank, pipe, outbound, count):
    # Ordered send/receive avoids both ranks blocking on a full pipe.
    payload = outbound.contiguous().numpy().tobytes()
    if rank == 0:
        pipe.send_bytes(payload)
        incoming = pipe.recv_bytes()
    else:
        incoming = pipe.recv_bytes()
        pipe.send_bytes(payload)
    if len(incoming) != count * outbound.element_size():
        raise ValueError("partition message has the wrong length")
    if not count:
        return outbound.new_empty(0)
    return torch.frombuffer(bytearray(incoming), dtype=outbound.dtype)


class RunoffRoute:
    """Area-weighted runoff into the globally selected wet outlets."""
    def __init__(self, catchment, owners, rank, pipe):
        self.rank, self.pipe = rank, pipe
        land, wet = catchment.land, catchment.wet
        area = catchment.mesh.cell_area
        source = owners[land]
        destination = owners[wet][catchment.outlet]
        sending = source == rank
        receiving = destination == rank
        self.land_area = area[land][sending]
        self.wet_area = area[wet][owners[wet] == rank]
        self.runoff_drop = catchment.runoff_drop[sending]
        self.send_remote = ~receiving[sending]
        self.receive_remote = ~sending[receiving]
        # Preserve source order even when contributions from both ranks land
        # at one outlet. Pre-summing each rank can change the rounding.
        local_wet = (owners[wet] == rank).long().cumsum(0) - 1
        self.outlets = local_wet[catchment.outlet[receiving]]
        self.remote_count = int(self.receive_remote.sum())

    def route(self, amount):
        if amount.shape != self.land_area.shape or amount.dtype != self.land_area.dtype:
            raise ValueError("expected one runoff amount per owned land cell")
        mass = amount * self.land_area
        remote = _exchange(self.rank, self.pipe, mass[self.send_remote], self.remote_count)
        ordered = mass.new_empty(self.outlets.shape)
        ordered[self.receive_remote] = remote
        ordered[~self.receive_remote] = mass[~self.send_remote]
        total = torch.zeros_like(self.wet_area).index_add_(0, self.outlets, ordered)
        return total / self.wet_area


class ShelfNeighbors:
    """Defer both endpoints of active velocity faces touching a failed column."""
    def __init__(self, active_faces, owners, rank, pipe):
        self.rank, self.pipe = rank, pipe
        owned = owners == rank
        index = owned.long().cumsum(0) - 1
        left, right = active_faces.T
        internal = owned[left] & owned[right]
        self.left, self.right = index[left[internal]], index[right[internal]]
        crossing = owned[left] != owned[right]
        l, r = left[crossing], right[crossing]
        self.local = index[torch.where(owned[l], l, r)]
        self.count = int(owned.sum())

    def hold(self, failed):
        if failed.shape != (self.count,) or failed.dtype != torch.bool:
            raise ValueError("expected one failure flag per owned column")
        remote = _exchange(self.rank, self.pipe, failed[self.local], len(self.local))
        hold = failed.clone()
        touching = failed[self.left] | failed[self.right]
        hold[self.left[touching]] = True
        hold[self.right[touching]] = True
        hold[self.local[remote]] = True
        return hold

    def remap(self, attempt, current, target, requested):
        """Retry from the same committed state on both ranks after infeasibility."""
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
            other = _exchange(self.rank, self.pipe, status, 1)
            if not (status | other).item():
                return result, deferred
            additional = self.hold(failed) & requested & ~deferred
            progress = torch.tensor([bool(additional.any())])
            other = _exchange(self.rank, self.pipe, progress, 1)
            if not (progress | other).item():
                raise ThermalProjectionInfeasible("distributed remap cannot defer more columns", failed) from error
            deferred |= additional
