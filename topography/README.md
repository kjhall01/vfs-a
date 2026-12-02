# Native geography editor

From a VFS checkout with its plotting dependencies installed, start a local browser editor:

```bash
DATA="$HOME/Desktop/vfs-input-data"
python topography/editor.py \
  --mesh "$DATA/mesh_4096_exact_3000.npy" \
  --geography "$DATA/earth_4096_geography_40m.npz"
```

The terminal prints the local address and opens your default browser. Keep that terminal running while editing. If Cartopy is missing, run `python -m pip install -e '.[plotting]'` from the repository root. The editor uses no online map service. Use an NPY or NetCDF generator mesh with an NPZ or NetCDF campaign geography.

- Choose **Relief**, **Bathymetry** (land in gray), or **Topography** (ocean in blue). All three views use the same native cell IDs and polygon outlines as the VFS Robinson plots.
- Choose **Raise** or **Lower**, enter a positive increment in metres, and click a cell. Holding the pointer repeats the increment on that cell until release. One **Undo** reverses the entire hold. **Redo** reapplies it.
- **Set** assigns an exact signed elevation. For example, enter `-280` for a 280 m sill or `0` for sea-level land. You can also type a zero-based cell ID and click **Apply brush**. Point at a polygon to inspect its location, mask, and height or depth.
- The brush edits the terrain before the wet-depth floor is applied. Below zero the cell is wet; zero and above are land. For example, on a 40 m-floor grid a cell at −10 m has 10 m raw depth and 40 m campaign depth. The inspector shows both. Source land fractions retain their surveyed values.
- Scroll or use **+** and **−** to zoom. Activate **Pan** to drag the map. **Fit** restores the full globe.
- Enter an output filename with the input geography's extension and click **Save file**. The editor writes beside the input geography, or in an existing directory supplied with `--output-dir`. Subsequent saves in the same tab update its own copy. Choose a new name for other existing files. Relaunch with the saved file as `--geography` to continue a later session.

Use `--no-browser` to print the URL without opening it, and `--port` to select a local port. The tool lives in the checkout, outside the installed VFS package. To run its file and geometry tests, use `python -m pytest topography/test_editor.py`.

When edits change the mask or ocean depth, generate your initial conditions against the saved geography before starting a fresh coupled campaign.
