"""Sparse surface exchange on two closed, spherical Voronoi meshes.

Intersections are fixed CPU float64 geometry. Field operations stay in torch.
Each link has one physical area and two owners, one cell on each grid.
"""
import numpy as np
import torch
from scipy.spatial import cKDTree


def _dot(a, b):
    return np.sum(a * b, axis=-1)


def _unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def _angle(a, b):
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), _dot(a, b))


def _area(o, a, b):
    # Solid angle. Subtractions protect tiny triangles far from the Cartesian axes.
    return 2 * np.arctan2(
        _dot(o, np.cross(a - o, b - o)), 1 + _dot(o, a) + _dot(a, b) + _dot(b, o)
    )


class _Rings:
    def __init__(self, mesh):
        def array(t):
            return t.detach().cpu().numpy()

        centers = array(mesh.cell_xyz)
        self.center = _unit(centers.astype(np.float64))
        self.vertex = _unit(array(mesh.vertex_xyz).astype(np.float64))
        self.count = array(mesh.nEdgesOnCell)
        self.slot = np.arange(mesh.maxEdges)
        self.valid = self.slot < self.count[:, None]
        # The mesh stores the EXIT vertex of each CCW edge. Repeat the last
        # vertex in padding so padded arcs have zero length and zero area.
        ids = array(mesh.verticesOnCell)
        row = np.arange(mesh.nCells)[:, None]
        self.end = self.vertex[ids[row, np.minimum(self.slot, self.count[:, None] - 1)]]
        self.start = np.roll(self.end, 1, axis=1)
        normal = np.cross(self.start, self.end - self.start)
        self.normal = (
            normal / np.where(self.valid, np.linalg.norm(normal, axis=-1), 1)[..., None]
        )
        self.wedge = _area(self.center[:, None], self.start, self.end)
        self.area = self.wedge.sum(axis=1)
        if np.any(self.wedge[self.valid] <= 0):
            raise ValueError("expected convex counterclockwise Voronoi rings")
        self.radius = _angle(self.center[:, None], self.end).max(axis=1)
        self.tree = cKDTree(self.center)
        self.native_area = array(mesh.cell_area) / mesh.radius**2
        if np.any(abs(self.area - self.native_area) > 2e-10 * self.native_area):
            raise ValueError("cell polygon area disagrees with the native metric")

    def candidates(self, centers, radii):
        # A cap enclosing both arc endpoints (or all polygon vertices)
        # encloses the entire convex minor-arc object for radii < pi/2.
        bounds = np.minimum(np.pi, radii + self.radius.max() + 2e-13)
        hits = self.tree.query_ball_point(centers, 2 * np.sin(bounds / 2))
        return np.repeat(
            np.arange(len(centers)), [len(x) for x in hits]
        ), np.concatenate(hits).astype(int)


def _intersection_areas(fine, coarse, f, c):
    """Spherical Sutherland-Hodgman clipping of a batch of fine polygons."""
    count = fine.count[f].copy()
    capacity = len(fine.slot) + len(coarse.slot) + 2
    points = np.zeros((len(f), capacity, 3))
    points[:, : fine.end.shape[1]] = fine.end[f]
    row = np.arange(len(f))[:, None]
    slot = np.arange(capacity)
    for k in range(len(coarse.slot)):
        normal = coarse.normal[c, k]
        d = _dot(points, normal[:, None])
        # Snap only near-plane dot products, so shared vertices have one classification.
        d[np.abs(d) < 8 * np.finfo(float).eps] = 0
        prev = (slot - 1) % np.maximum(count[:, None], 1)
        old_d = d[row, prev]
        valid = slot < count[:, None]
        cross = (((old_d < 0) & (d > 0)) | ((old_d > 0) & (d < 0))) & valid
        keep = (d >= 0) & valid
        end = np.cumsum(cross.astype(int) + keep, axis=1)
        new = np.zeros_like(points)
        i, j = np.where(cross)
        t = old_d[i, j] / (old_d[i, j] - d[i, j])
        a = points[i, prev[i, j]]
        new[i, end[i, j] - 1 - keep[i, j]] = _unit(a + t[:, None] * (points[i, j] - a))
        i, j = np.where(keep)
        new[i, end[i, j] - 1] = points[i, j]
        points, count = new, end[:, -1]
    prev = (slot - 1) % np.maximum(count[:, None], 1)
    area = _area(fine.center[f, None], points[row, prev], points)
    return np.where((slot < count[:, None]) & (count[:, None] >= 3), area, 0).sum(
        axis=1
    )


def _links(air, surface):
    """Construct the intersections once, independent of ice coverage."""
    fine, coarse = _Rings(surface), _Rings(air)
    i, j = fine.candidates(coarse.center, coarse.radius)
    area = np.concatenate([
        _intersection_areas(fine, coarse, j[k:k+2048], i[k:k+2048])
        for k in range(0, len(i), 2048)
    ])
    if not np.isfinite(area).all() or (area < -1.e-15).any():
        raise ValueError("invalid spherical overlap area")
    keep = area > 0
    i, j, area = i[keep], j[keep], area[keep]
    for owner, expected in ((i, coarse.native_area), (j, fine.native_area)):
        total = np.bincount(owner, weights=area, minlength=len(expected))
        if not np.allclose(total, expected, rtol=2.e-10, atol=0.):
            raise ValueError("incomplete spherical polygon coverage")
    return i, j, area * air.radius**2


def _expand(x, field):
    return x.reshape(len(x), *([1] * (field.ndim - 1)))


class ExchangeGrid:
    """One sparse area table, with tangent vectors compared in the air frame.

    The two indices refer to native cells. Amounts per unit link area are
    reduced with the SAME physical areas on both sides. The reverse vector
    rotation is the transpose of forward parallel transport on the sphere.
    """
    def __init__(self, air, surface):
        if air.radius != surface.radius:
            raise ValueError("exchange requires the same sphere radius")
        if (air.cell_area.dtype != torch.float64 or surface.cell_area.dtype != torch.float64
                or air.cell_area.device.type != "cpu" or surface.cell_area.device.type != "cpu"):
            raise ValueError("two-grid exchange requires CPU float64 meshes")
        self.air, self.surface = air, surface
        self.identity = torch.equal(air.cell_xyz, surface.cell_xyz)
        if self.identity:
            self.i = self.j = torch.arange(air.nCells)
            self.area = air.cell_area
        else:
            i, j, area = _links(air, surface)
            self.i, self.j = torch.from_numpy(i), torch.from_numpy(j)
            self.area = torch.from_numpy(area)
            # Close the atmospheric quadrature to native area before either
            # component consumes it. Coverage on both grids was checked above.
            ratio = air.cell_area / torch.zeros_like(air.cell_area).index_add(0, self.i, self.area)
            self.area = self.area * ratio[self.i]
        self.air_weight = self.area / air.cell_area[self.i]
        self.surface_weight = self.area / surface.cell_area[self.j]
        self._x, self._y = air.cell_xyz[self.i], surface.cell_xyz[self.j]
        self._axis = (self._x + self._y) / (1 + (self._x * self._y).sum(-1, keepdim=True))
        if not torch.isfinite(self._axis).all():
            raise ValueError("antipodal exchange centers")

    def _reduce(self, values, index, weight, count):
        if values.ndim == 0 or len(values) != len(self.area):
            raise ValueError("one value per intersection required")
        if self.identity:
            return values
        out = values.new_zeros((count, *values.shape[1:]))
        return out.index_add(0, index, values * _expand(weight, values))

    def air_mean(self, values):
        return self._reduce(values, self.i, self.air_weight, self.air.nCells)

    def surface_mean(self, values):
        return self._reduce(values, self.j, self.surface_weight, self.surface.nCells)

    def _transport(self, vector, target):
        if vector.ndim < 2 or len(vector) != len(self.area) or vector.shape[-1] != 3:
            raise ValueError("expected Cartesian vectors on intersections")
        if self.identity:
            return vector
        shape = (len(vector),) + (1,) * (vector.ndim - 2) + (3,)
        # v at x maps to v - (v.y)(x+y)/(1+x.y) at y for tangent v.
        return vector - (vector * target.view(shape)).sum(-1, keepdim=True) * self._axis.view(shape)

    def to_air(self, vector):
        return self._transport(vector, self._x)

    def to_surface(self, vector):
        return self._transport(vector, self._y)
