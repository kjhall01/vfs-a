"""Spatial reductions on the native Voronoi mesh. Model time is handled by the caller."""

import numpy as np

from ..climate import _at_pressure, _wind_weights, _zonal

LAT = np.arange(-87.5, 90, 5.0)
LON = np.arange(135.0, 280, 10.0)
PRESSURE = np.geomspace(1.0, 1000.0, 40)
DEPTH = np.arange(0.0, 251.0, 10.0)


def mean(values, weights):
    valid = np.isfinite(values) & (weights > 0)
    return np.average(values[valid], weights=weights[valid]) if valid.any() else np.nan


def div(total, weight):
    return np.divide(total, weight, out=np.full_like(total, np.nan, dtype=float), where=weight > 0)


def layer_overlap(h, depth):
    """Thickness of each cell layer within the upper depth meters, including partial layers."""
    return np.minimum(h, np.maximum(0.0, depth - (h.cumsum(axis=1) - h)))


def isotherm_depth(temp, h, depth, target=20.0):
    if h.shape[1] < 2:
        return np.full(len(h), np.nan)
    hits = (temp[:, :-1] >= target) & (temp[:, 1:] < target) & (h[:, 1:] > 0)
    i = np.arange(len(h))
    k = hits.argmax(axis=1)
    frac = div(temp[i, k] - target, temp[i, k] - temp[i, k + 1])
    return np.where(hits.any(axis=1), depth[i, k] + frac * (depth[i, k + 1] - depth[i, k]), np.nan)


class Grid:
    def __init__(self, state):
        self.names = (
            "cell_xyz",
            "latitude",
            "longitude",
            "cell_area",
            "land_mask",
            "cells_on_edge",
            "edge_latitude",
            "edge_longitude",
        )
        self.coords = {k: state[k].variable.load() for k in self.names}
        self.area = state.cell_area.values
        self.lat = state.latitude.values
        self.lon = state.longitude.values % 360
        self.wet = state.land_mask.values == 0
        self.pairs = state.cells_on_edge.values.astype(int)
        self.weights = _wind_weights(state)
        self.partial = state.attrs.get("ocean_vertical_coordinate") == "partial cells"
        if self.partial:
            self.bed = state.ocean_depth_m.values
            lon = np.deg2rad(state.vertex_longitude.values)
            lat = np.deg2rad(state.vertex_latitude.values)
            vertices = np.column_stack(
                (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
            )
            v0, v1 = vertices[state.vertices_on_edge.values.astype(int)].transpose(1, 0, 2)
            centers = state.cell_xyz.values[self.pairs]
            # Spherical areas of the two cell-center/edge-vertex triangles. Only the ratio
            # enters VFS cell_to_edge; using a common sphere radius cancels exactly.
            triple = abs(np.einsum("eij,ej->ei", centers, np.cross(v0, v1)))
            denom = 1 + (v0 * v1).sum(1)[:, None] + np.einsum("eij,ej->ei", centers, v0 + v1)
            area = np.arctan2(triple, denom)
            self.side = area / area.sum(1)[:, None]
        self.bands = np.clip(np.floor((self.lat + 90) / 5).astype(int), 0, len(LAT) - 1)
        self.equator = (abs(self.lat) <= 5) & self.wet

    def open_faces(self, h):
        left, right = self.pairs.T
        active = (h[left] > 0) & (h[right] > 0) & (self.wet[left] & self.wet[right])[:, None]
        if not self.partial:
            return active
        # Mirror shelf_momentum.shelf_geometry on the stored native grid. Two wet
        # layers can have a closed velocity slot against the shallower bottom.
        cumulative = np.pad(h.cumsum(1), ((0, 0), (1, 0)))
        surface = self.bed - cumulative[:, -1]
        tol = 8 * np.finfo(h.dtype).eps * np.maximum(self.bed, cumulative[:, -1])
        surface[np.abs(surface) <= tol] = 0
        z = surface[:, None] + cumulative
        z = np.where(np.arange(z.shape[1]) >= (h > 0).sum(1)[:, None], self.bed[:, None], z)
        top = np.maximum(z[left, 0], z[right, 0])[:, None]
        bed = np.minimum(self.bed[left], self.bed[right])[:, None]
        middle = self.side[:, :1] * z[left, 1:-1] + self.side[:, 1:] * z[right, 1:-1]
        inner = np.where(active[:, 1:], np.clip(middle, top, bed), bed)
        bounds = np.concatenate((top, inner, bed), axis=1)
        return active & (np.diff(bounds, axis=1) > 0)

    def section(self, x):
        return _zonal(x, self.bands, self.area, len(LAT))

    def snapshot(self, state):
        def get(k):
            return state[k].values

        h = get("ocean_thickness")
        temp = get("ocean_temperature")
        sst = np.where(self.wet & (h[:, 0] > 0), temp[:, 0], np.nan)
        depth = h.cumsum(1) - h / 2
        d20 = isotherm_depth(temp, h, depth)
        above = sst + 0.054 * get("ocean_salinity")[:, 0]  # VFS idealized liquidus in °C
        ice = get("ice_area").sum(1)
        vol = get("ice_volume").sum(1)
        air = get("air_normal_wind")
        p = get("air_pressure") / 100
        if not (np.diff(p, axis=1) > 0).all():
            raise ValueError("air pressure must increase from the lid")
        mid = (p[:, 1:] + p[:, :-1]) / 2
        east, north = self.weights
        u = east @ air
        air_temp = get("air_temperature")
        T = self.section(_at_pressure(air_temp, p, PRESSURE))
        U = self.section(_at_pressure(u, mid, PRESSURE))
        ie, k = np.unravel_index(np.abs(air).argmax(), air.shape)
        neighbors = np.isin(self.pairs, self.pairs[ie]).any(1)
        neighbors[ie] = False
        shear = abs(np.diff(air, axis=1))
        reverse = (air[:, :-1] * air[:, 1:]) < 0
        strong = abs(air) > 20
        triples = reverse[:, :-1] & reverse[:, 1:] & strong[:, :-2] & strong[:, 1:-1] & strong[:, 2:]
        series = {
            "air_peak_m_s": float(abs(air[ie, k])),
            "air_peak_edge": int(ie),
            "air_peak_level": int(k),
            "air_peak_pressure_hpa": mid[self.pairs[ie], k].mean(),
            "air_peak_lat": self.coords["edge_latitude"].values[ie],
            "air_peak_lon": self.coords["edge_longitude"].values[ie],
            "air_neighbor_peak_m_s": abs(air[neighbors, k]).max(),
            "max_adjacent_wind_jump_m_s": shear.max(initial=0.0),
            "p999_wind_jump_m_s": np.quantile(shear, 0.999) if shear.size else 0.0,
            "max_reversing_jump_m_s": np.max(shear, where=reverse, initial=0.0),
            "alternating_triples_over_20_m_s": int(triples.sum()),
        }
        top100 = layer_overlap(h, 100)
        upper = np.where(self.wet, top100.sum(1), 0.0)
        ocean = get("ocean_normal_wind")
        # Closed faces carry zero normal flow. Reconstruct a vector at each level before
        # averaging the two components over each cell's actual wet thickness.
        opened = self.open_faces(h)
        current = np.where(opened, ocean, 0.0)
        maps = {
            "upper100_u": div(((east @ current) * top100).sum(1), upper),
            "upper100_v": div(((north @ current) * top100).sum(1), upper),
            "snapshot_sst": sst,
            "ice_concentration": ice,
            "ice_volume_per_area": vol,
            "sst_above_freezing": above,
        }
        maps["snapshot_sst_departure"] = sst - mean(sst, self.area)
        ocean_edge, ocean_level = np.unravel_index(
            np.where(opened, abs(current), -1.0).argmax(), current.shape
        )
        ice_speed = get("ice_normal_wind").ravel()
        ice_edge = int(np.abs(ice_speed).argmax())
        pair = self.pairs[ice_edge]
        series.update(
            ocean_peak_m_s=abs(current[ocean_edge, ocean_level]),
            ocean_peak_edge=int(ocean_edge),
            ocean_peak_level=int(ocean_level),
            ocean_peak_depth_m=depth[self.pairs[ocean_edge], ocean_level].mean(),
            ice_peak_m_s=abs(ice_speed[ice_edge]),
            ice_peak_edge=ice_edge,
            ice_peak_slip_m_s=abs(ice_speed[ice_edge] - current[ice_edge, 0]),
            ice_peak_adjacent_concentration=ice[pair].mean(),
            ice_peak_adjacent_thickness_m=div(vol[pair].sum(), ice[pair].sum()),
        )
        for hemi, sign in [("south", -1), ("north", 1)]:
            mask = (sign * self.lat > 0) & self.wet
            cap = mask & (sign * self.lat >= 60)
            areas = self.area[mask]
            series[hemi + "_ice_extent_km2"] = self.area[mask & (ice >= 0.15)].sum() / 1e6
            series[hemi + "_ice_area_km2"] = areas @ ice[mask] / 1e6
            series[hemi + "_ice_volume_km3"] = areas @ vol[mask] / 1e9
            series[hemi + "_60_sst_C"] = mean(sst[cap], self.area[cap])
            series[hemi + "_60_above_freezing_C"] = mean(above[cap], self.area[cap])
            series[hemi + "_60_near_freezing_fraction"] = mean(
                (above[cap] <= 0.25).astype(float), self.area[cap]
            )
            for limit in (50, 200):
                thickness = layer_overlap(h[cap], limit)
                weights = thickness * self.area[cap, None]
                series[f"{hemi}_60_upper{limit}_CT_C"] = mean(temp[cap], weights)
                heat = np.sum(np.where(weights > 0, temp[cap] * weights, 0.0)) * 1025 * 3990
                series[f"{hemi}_60_upper{limit}_heat_J_m2"] = div(heat, self.area[cap].sum())
            aircap = sign * self.lat >= 70
            series[hemi + "_70_lid_temperature_K"] = mean(air_temp[aircap, 0], self.area[aircap])
        for name, lo, hi in [("west", 140, 170), ("east", 240, 270)]:
            mask = self.equator & (self.lon >= lo) & (self.lon < hi)
            for var, value in [("sst_C", sst), ("d20_m", d20), ("lowlevel_u_m_s", u[:, -1])]:
                series[f"pacific_{name}_{var}"] = mean(value[mask], self.area[mask])
        section = np.full((len(LON), len(DEPTH)), np.nan)
        for j, center in enumerate(LON):
            ids = np.flatnonzero(self.equator & (self.lon >= center - 5) & (self.lon < center + 5))
            if not len(ids):
                continue
            columns = []
            for ci in ids:
                active = h[ci] > 0
                columns.append(np.interp(DEPTH, depth[ci, active], temp[ci, active], right=np.nan))
            section[j] = _zonal(np.asarray(columns), np.zeros(len(ids), int), self.area[ids], 1)[0]
        if "land_cell_index" in state:
            land = get("land_cell_index").astype(int)
            for field, name in [
                ("land_skin", "land_skin_K"),
                ("land_soil_water", "soil_water_kg_m2"),
                ("land_snow", "land_snow_kg_m2"),
            ]:
                if field in state:
                    x = get(field)
                    x = x.sum(1) if x.ndim == 2 else x
                    series[name] = mean(x, self.area[land])
                    full = np.full(len(sst), np.nan)
                    full[land] = x
                    maps[name] = full
        sections = {
            "air_temperature": T,
            "eastward_wind": U,
            "pacific_temperature": section,
            "peak_wind_profile": air[ie],
            "peak_pressure_profile": mid[self.pairs[ie]].mean(0),
        }
        return series, maps, sections
