"""Local browser editor for the coupled campaign's native-cell geography."""
import argparse
from functools import partial
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock
import webbrowser

import cartopy.crs as ccrs
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from vfs_plotting._geometry import Geometry, robinson_polygons
from workflows.coupled.grid_io import read_geography, read_mesh, write_geography


def map_paths(xyz):
    rings, owners = Geometry.read(xyz).rings("cell")
    projection = ccrs.Robinson()
    polygons, owners = robinson_polygons(rings, owners, projection)
    scale = 1000 / (2 * projection.x_limits[1])
    half_height = projection.y_limits[1] * scale
    paths = [""] * len(xyz)
    for polygon, cell in zip(polygons, owners):
        # Both pieces at the antimeridian share one SVG path and one cell ID.
        points = (f"{500 + x * scale:.3f},{half_height - y * scale:.3f}" for x, y in polygon)
        paths[cell] += "M" + "L".join(points) + "Z"
    if not all(paths):
        raise ValueError("Projection left a native cell without a polygon")
    return paths, 2 * half_height


class Geography:
    def __init__(self, mesh, source, output_dir):
        self.source = source.resolve(strict=True)
        self.output_dir = output_dir.resolve(strict=True)
        if not self.output_dir.is_dir():
            raise ValueError("Output directory must be a directory")
        self.xyz, self.identity = read_mesh(mesh)
        self.fields = read_geography(self.source, mesh_sha256=self.identity, xyz=self.xyz)
        self.parent_hash = hashlib.sha256(self.source.read_bytes()).hexdigest()
        metadata = json.loads(str(self.fields.get("metadata", "{}")))
        self.floor = float(metadata.get("min_wet_depth_m", 0))
        if not math.isfinite(self.floor) or self.floor < 0:
            raise ValueError("Invalid minimum wet depth")
        land = self.fields["land"]
        height, depth = (self.fields[name] for name in ("height_m", "depth_m"))
        raw = self.fields.get("raw_depth_m", depth)
        for values in (land, height, depth, raw):
            if values.shape != (len(self.xyz),) or not np.isfinite(values).all():
                raise ValueError("Geography fields must be finite arrays matching the mesh")
        if not np.isin(land, [0, 1]).all():
            raise ValueError("Invalid land mask")
        land = land.astype(bool)
        if (height[land] < 0).any() or (depth[~land] <= 0).any() or (raw[~land] < 0).any():
            raise ValueError("Expected nonnegative land heights and positive wet depths")
        # A legacy wet cell can have zero raw relief and a positive model floor.
        # Start it at its effective depth so setting zero explicitly creates land.
        self.elevation = np.where(land, height, -np.where(raw > 0, raw, depth)).astype(float)
        self.written = {}
        self.lock = Lock()

    def browser_data(self, mesh_name):
        paths, height = map_paths(self.xyz)
        x, y, z = self.xyz.T
        return dict(paths=paths, mapHeight=height, elevation=self.elevation.tolist(),
                    land=self.fields["land"].astype(bool).tolist(), depth=self.fields["depth_m"].tolist(),
                    lat=np.rad2deg(np.arctan2(z, np.hypot(x, y))).tolist(),
                    lon=np.rad2deg(np.arctan2(y, x)).tolist(), floor=self.floor,
                    source=self.source.name, outputDir=str(self.output_dir), mesh=mesh_name,
                    filename=self.source.stem + "-edited" + self.source.suffix)

    def edited_fields(self, edits):
        if not isinstance(edits, dict) or len(edits) > len(self.xyz):
            raise ValueError("Expected one elevation per changed cell")
        result = self.fields.copy()
        result["land"] = self.fields["land"].astype(bool, copy=True)
        for key in ("height_m", "depth_m", "raw_depth_m"):
            result[key] = self.fields.get(key, self.fields["depth_m"]).astype(np.float64, copy=True)
        for cell, value in edits.items():
            if not cell.isascii() or not cell.isdecimal() or str(int(cell)) != cell or int(cell) >= len(self.xyz):
                raise ValueError("Invalid cell ID")
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Edits must be finite elevations in metres")
            i = int(cell)
            if value == self.elevation[i]:
                continue
            result["land"][i] = value >= 0
            result["height_m"][i] = max(0, value)
            result["raw_depth_m"][i] = max(0, -value)
            result["depth_m"][i] = max(self.floor, -value) if value < 0 else 0
        metadata = json.loads(str(self.fields.get("metadata", "{}")))
        metadata["editor_parent_sha256"] = self.parent_hash
        metadata["editor_parent_filename"] = self.source.name
        result["metadata"] = json.dumps(metadata)
        return result

    def save(self, filename, edits, previous):
        if (not isinstance(filename, str) or filename != filename.strip() or not filename
                or filename.startswith(".") or any(ch in filename for ch in ("/", "\\", "\0"))
                or Path(filename).suffix != self.source.suffix):
            raise ValueError(f"Enter a filename ending in {self.source.suffix} with no directory")
        target = self.output_dir / filename
        if target.resolve() == self.source:
            raise ValueError("Choose a new name to keep the input geography")
        fields = self.edited_fields(edits)
        with self.lock, TemporaryDirectory(dir=self.output_dir) as tmp:
            if target.is_symlink():
                raise ValueError("Choose a name without a symbolic link")
            new = Path(tmp) / filename
            write_geography(new, fields, self.xyz, self.identity)
            digest = hashlib.sha256(new.read_bytes()).hexdigest()
            if previous is None:
                os.link(new, target)  # Creates exclusively, including across editor sessions.
            else:
                if (not isinstance(previous, str) or previous != self.written.get(filename)
                        or not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != previous):
                    raise FileExistsError("The output changed. Choose another name or reopen it.")
                os.replace(new, target)
            self.written[filename] = digest
            return digest


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, editor, assets, **kwargs):
        self.editor, self.assets = editor, assets
        super().__init__(*args, **kwargs)

    def respond(self, status, kind, content):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def local_request(self):
        host, port = self.server.server_address
        return self.headers.get("Host") == f"{host}:{port}"

    def do_GET(self):
        if not self.local_request() or self.path not in self.assets:
            self.send_error(404)
            return
        self.respond(200, *self.assets[self.path])

    def do_POST(self):
        if (not self.local_request() or self.path != "/save"
                or self.headers.get("Origin") != "http://" + self.headers.get("Host", "")
                or self.headers.get_content_type() != "application/json"):
            self.send_error(403)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 + 80 * len(self.editor.xyz):
                raise ValueError("Invalid save request size")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("Expected a save request")
            digest = self.editor.save(body["filename"], body["edits"], body.get("previous"))
            status, result = HTTPStatus.OK, {"version": digest}
        except FileExistsError:
            status, result = HTTPStatus.CONFLICT, {"error": "File already exists or changed. Choose another name."}
        except (KeyError, ValueError, OverflowError, OSError) as error:
            status, result = HTTPStatus.BAD_REQUEST, {"error": str(error)}
        self.respond(status, "application/json", json.dumps(result).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", required=True, type=Path)
    parser.add_argument("--geography", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="existing directory, defaults to the geography's folder")
    parser.add_argument("--port", type=int, default=0, help="default: choose an available port")
    parser.add_argument("--no-browser", action="store_true", help="print the local URL without opening it")
    args = parser.parse_args()
    editor = Geography(args.mesh, args.geography, args.output_dir or args.geography.parent)
    data = json.dumps(editor.browser_data(args.mesh.name), separators=(",", ":"), allow_nan=False)
    assets = {"/": ("text/html; charset=utf-8", (HERE / "editor.html").read_bytes()),
              "/editor.css": ("text/css", (HERE / "editor.css").read_bytes()),
              "/editor.js": ("text/javascript", (HERE / "editor.js").read_bytes()),
              "/geography": ("application/json", data.encode())}
    handler = partial(Handler, editor=editor, assets=assets)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Geography editor: {url}\nSaving to {editor.output_dir}\nCtrl-C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
