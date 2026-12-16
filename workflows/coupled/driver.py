"""Atomic atmosphere--ocean--ice exchange with explicit surface temperatures."""

import math
from workflows.exchange import Exchange, OverlapTiles
from workflows.coupled.overlap import exchange_budget, prepare_exchange
from workflows.pyam21.surface import prepare_surface


def exchange_step(
    adapter, atmosphere, receiver, surface, dt, *, ice_temperature=None, omega=None
):
    if (
        isinstance(dt, bool)
        or not isinstance(dt, (int, float))
        or not math.isfinite(dt)
        or dt <= 0
        or not float(dt).is_integer()
    ):
        raise ValueError("positive integer exchange interval required")
    dt = int(dt)
    if adapter.energy_mode != "conservative":
        raise ValueError("shared exchange requires conservative atmosphere")
    adapter.check(atmosphere)
    partition = getattr(adapter, "partition", None)
    grid = getattr(receiver, "exchange_grid", None)
    ocean = surface.coupled.ocean.ocean if grid is not None else None
    if grid is None:
        receiver.check_geometry(adapter, atmosphere, surface)
    elif (partition or grid.air is not adapter.model.mesh or grid.surface is not ocean.mesh
          or surface.land is not None or atmosphere.surface["land"].any()
          or ocean.column.gravity != adapter.model.dynamics.kernel.gravity):
        raise ValueError("exchange grid requires matching serial aquaplanet components and gravity")
    native = receiver.tiles(surface, ice_temperature)
    tiles = OverlapTiles.gather(grid, native) if grid is not None else native
    if partition:
        partition.sync("cell", tiles.velocity)
    start = prepare_surface(atmosphere, tiles)
    columns, geometry = adapter.mapping.columns(
        start.atmosphere, start.cloud_fraction, omega
    )
    if partition:
        # The outer ghost ring has an incomplete horizontal wind stencil.
        for value in (columns["u"], columns["v"], geometry["omega"]):
            partition.sync("cell", value)
    out, surf, mem, rad = adapter.column_call(
        start, dt, columns, geometry, surface_tiles=tiles
    )
    exchange = Exchange.from_am2(adapter, start, dt, columns, out, tiles)
    if grid is None or grid.identity:
        candidate, exchange, impulses = receiver.prepare(surface, exchange, native)
        surface_exchange = exchange
    else:
        candidate, exchange, surface_exchange, impulses = prepare_exchange(
            receiver, surface, native, tiles, exchange, out)
    out["exchange"] = exchange
    if grid is not None:
        out["exchange_budget"] = exchange_budget(adapter, grid, exchange, surface_exchange, impulses)
    air, report = adapter.apply_result(
        start, dt, columns, geometry, out, surf, mem, rad
    )
    water, surface_report = receiver.finish(surface, candidate, surface_exchange, impulses)
    return air, water, exchange, report, surface_report
