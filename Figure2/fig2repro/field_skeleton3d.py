"""Per-field 3D CT-FIRE skeleton (used for the ROI crops of Fig. 2e and 2f and for the 3D nucleus-fiber distance).

The kept CT-FIRE fibers of every plane tile of one field are drawn at the depth of their plane into a (planes, 6384, 6384) stack with one
empty plane above and below, dilated 3 x 3 x 3 and thinned in 3D (fiber_graph.thin_stack_3d). Only the skeleton voxels are stored:
    <field>_skeleton3d.npz : z (absolute FL plane index), y, x (0.313 um px of the field)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BIN_PX
from .ctfire import ctfire_output_file, read_tile_fibers
from .fiber_graph import draw_polylines, thin_stack_3d


def build_field_skeleton3d(field: str, plane_tiles: pd.DataFrame, plane_tile_root: Path, out_file: Path, log=print) -> dict:
    tiles = plane_tiles[plane_tiles.field == field]
    z_first, z_last = int(tiles.z.min()), int(tiles.z.max())
    stack = np.zeros((z_last - z_first + 3, BIN_PX, BIN_PX), bool)            # +1 empty plane above and below
    n_fibers = 0
    for t in tiles.itertuples():
        fibers = read_tile_fibers(ctfire_output_file(plane_tile_root, t), t)
        n_fibers += len(fibers)
        draw_polylines(stack[t.z - z_first + 1], [poly for poly, _ in fibers])
    log(f"{field}: planes {z_first}-{z_last}, {n_fibers} plane fibers, {int(stack.sum())} stack voxels")
    thinned = thin_stack_3d(stack); del stack
    z, y, x = np.nonzero(thinned)
    np.savez_compressed(out_file, z=(z + z_first - 1).astype(np.int16), y=y.astype(np.int16), x=x.astype(np.int16))
    info = dict(field=field, first_plane=z_first, last_plane=z_last, plane_fibers=n_fibers, skeleton_voxels=int(len(z)))
    log(f"{field}: 3D skeleton {len(z)} voxels")
    return info


def load_field_skeleton3d(skeleton_dir: Path, field: str):
    """(z, y, x) integer arrays of the 3D skeleton voxels of one field."""
    d = np.load(Path(skeleton_dir) / f"{field}_skeleton3d.npz")
    return d["z"].astype(int), d["y"].astype(int), d["x"].astype(int)


def crop_skeleton3d(skeleton_dir: Path, field: str, row0: int, col0: int, size: int, first_plane: int, last_plane: int) -> np.ndarray:
    """Boolean (planes first..last, size, size) 3D skeleton of a square crop with origin (row0, col0) on the field grid."""
    z, y, x = load_field_skeleton3d(skeleton_dir, field)
    keep = (y >= row0) & (y < row0 + size) & (x >= col0) & (x < col0 + size) & (z >= first_plane) & (z <= last_plane)
    out = np.zeros((last_plane - first_plane + 1, size, size), bool)
    out[z[keep] - first_plane, y[keep] - row0, x[keep] - col0] = True
    return out
