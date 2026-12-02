"""Standalone editor tests, run from the checkout with the plotting extra."""
import json

import numpy as np
import pytest

from editor import Geography, map_paths
from workflows.coupled.grid_io import read_geography, read_mesh, write_geography


@pytest.fixture(params=[".npz", ".nc"])
def geography(tmp_path, request):
    mesh = tmp_path / "mesh.npy"
    indices = np.arange(40) + 0.5
    z = 1 - 2 * indices / len(indices)
    lon = indices * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1-z*z)
    xyz = np.column_stack((r*np.cos(lon), r*np.sin(lon), z))
    np.save(mesh, xyz)
    _, ident = read_mesh(mesh)
    land = z > 0
    fields = dict(land=land, height_m=np.where(land, 10., 0.),
                  depth_m=np.where(land, 0., 40.), raw_depth_m=np.where(land, 0., 25.),
                  land_fraction=indices/len(indices), metadata=json.dumps({"min_wet_depth_m": 40}))
    source = tmp_path / ("original" + request.param)
    write_geography(source, fields, xyz, ident)
    return Geography(mesh, source, tmp_path)


def test_save_reopen_and_edits(geography):
    g = geography
    filename = "modified" + g.source.suffix
    version = g.save(filename, {"0": -8, "39": 0}, None)
    out = read_geography(g.output_dir / filename, xyz=g.xyz, mesh_sha256=g.identity)
    assert (out["land"][0], out["height_m"][0], out["raw_depth_m"][0], out["depth_m"][0]) == (False, 0, 8, 40)
    assert (out["land"][39], out["height_m"][39], out["raw_depth_m"][39], out["depth_m"][39]) == (True, 0, 0, 0)
    for k in ("land", "height_m", "depth_m", "raw_depth_m"):
        np.testing.assert_array_equal(out[k][1:39], g.fields[k][1:39])
    np.testing.assert_array_equal(out["land_fraction"], g.fields["land_fraction"])
    assert json.loads(str(out["metadata"]))["mesh_sha256"] == g.identity
    g.save(filename, {"0": -280}, version)
    reopened = Geography(g.source.parent/"mesh.npy", g.output_dir/filename, g.output_dir)
    assert reopened.elevation[0] == -280
    np.testing.assert_array_equal(reopened.fields["land"][1:], g.fields["land"][1:])
    with pytest.raises(FileExistsError):
        g.save(filename, {}, version)


def test_file_and_cell_validation(geography):
    g = geography
    suffix = g.source.suffix
    for name in (g.source.name, "../outside"+suffix, "", "wrong.zip"):
        with pytest.raises(ValueError):
            g.save(name, {}, None)
    name = "taken" + suffix
    target = g.output_dir / name
    target.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        g.save(name, {}, None)
    assert target.read_bytes() == b"existing"
    for edits in ({"40": 0}, {"-1": 5}, {"1": float("nan")}, {"1": True}):
        with pytest.raises(ValueError):
            g.edited_fields(edits)


def test_seam_preserves_cell_ownership(geography):
    paths, height = map_paths(geography.xyz)
    assert len(paths) == len(geography.xyz)
    assert all(p.startswith("M") and p.endswith("Z") for p in paths)
    assert any(p.count("M") > 1 for p in paths)
    assert 400 < height < 600
