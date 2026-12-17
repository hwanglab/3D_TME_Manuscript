"""One whole-tissue CT-FIRE branch graph, 2D and 3D, on the stitched canvas (0.313 um px, ~5.8 x 5.8 mm).

Fibers are the same kept CT-FIRE fibers as in the per-field analysis. Where fields overlap (~115 um), each fiber is drawn only by the field
whose centre is nearest to the fiber's half-arc point, so every fiber is drawn once, in full, and fibers crossing a field edge are continued
by the neighbouring field's fibers.
2D: fibers drawn as 1 px lines -> skeletonize -> skan.
3D: fibers drawn at their plane's global depth (plane x 1.1875 um + field z offset from the HT registration, rounded to the plane grid)
    -> 3 x 3 x 3 dilation + 3D thinning in 1024 px blocks (48 px overlap) -> skan (depth smoothed along branches, as per field).
Outputs: branches_2d.parquet, branches_3d.parquet (one row per branch, midpoint in global um), summary.json.
Run time ~70 min and ~120 GB RAM peak (the 3D canvas is 39 x 18630 x 18627 voxels) with 18 worker processes.
"""
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.draw import line
from skimage.morphology import skeletonize

from .config import BIN_PIXEL_UM, BIN_PX, FIELDS, FL_PLANE_UM
from .ctfire import read_tile_fibers
from .fiber_graph import branch_table

# globals shared with forked worker processes (set by build_stitched_graphs)
_G = {}


def _canvas_geometry(layout: dict) -> dict:
    pos = np.array(layout["pos_um"]); fov_um = BIN_PX * BIN_PIXEL_UM
    origin = pos.min(0)
    shape = (np.ceil((pos.max(0) - origin + fov_um) / BIN_PIXEL_UM) + 2).astype(int)
    return dict(pos=pos, z_offset=np.array(layout["z_um"]), centres=pos + fov_um / 2, origin=origin, shape=shape,
                offset_px=(pos - origin) / BIN_PIXEL_UM)


def _owned_fiber_pixels(job):
    """Canvas pixels (rows, cols) of the fibers of one CT-FIRE output file that its field owns (half-arc point nearest to this field's centre)."""
    mat_file, tile, field_index = job
    g = _G["geom"]; H, W = g["shape"]
    rows, cols, n_kept = [], [], 0
    for poly, half_arc in read_tile_fibers(Path(mat_file), tile):
        half_arc_um = g["pos"][field_index] + half_arc * BIN_PIXEL_UM
        if np.argmin(((g["centres"] - half_arc_um) ** 2).sum(1)) != field_index:
            continue                                                              # the neighbouring field draws this fiber
        q = np.clip(np.rint(np.clip(poly, 0, BIN_PX - 1) + g["offset_px"][field_index]).astype(int), 0, [H - 1, W - 1]); n_kept += 1
        for (r0, c0), (r1, c1) in zip(q[:-1], q[1:]):
            rr, cc = line(r0, c0, r1, c1); rows.append(rr); cols.append(cc)
    if not rows:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), n_kept
    return np.concatenate(rows), np.concatenate(cols), n_kept


def _thin_block(corner):
    y, x = corner; blk_size, ov = 1024, 48; stack = _G["stack"]; H, W = stack.shape[1:]
    ys, xs, ye, xe = max(y - ov, 0), max(x - ov, 0), min(y + blk_size + ov, H), min(x + blk_size + ov, W)
    blk = stack[:, ys:ye, xs:xe]
    if not blk.any():
        return None
    thin = skeletonize(ndi.binary_dilation(blk, structure=np.ones((3, 3, 3), bool)))[:, y - ys:y - ys + min(blk_size, H - y), x - xs:x - xs + min(blk_size, W - x)]
    z, r, c = np.nonzero(thin)
    return z.astype(np.int16), (r + y).astype(np.int32), (c + x).astype(np.int32)


class _Tile:
    """Row of a tile table with attribute access (picklable for the worker processes)."""
    def __init__(self, d): self.__dict__.update(d)


def _to_global_um(table: pd.DataFrame, origin) -> pd.DataFrame:
    table = table.copy()
    table["y_um"] = origin[0] + table.pop("mid_row") * BIN_PIXEL_UM
    table["x_um"] = origin[1] + table.pop("mid_col") * BIN_PIXEL_UM
    return table


def build_stitched_graphs(layout: dict, mip_tiles: pd.DataFrame, mip_root: Path, plane_tiles: pd.DataFrame, plane_root: Path,
                          out_dir: Path, n_workers: int = 18, log=print) -> dict:
    t0 = time.time(); geom = _canvas_geometry(layout); _G["geom"] = geom; H, W = geom["shape"]
    log(f"canvas {H} x {W} px = {H * BIN_PIXEL_UM / 1000:.2f} x {W * BIN_PIXEL_UM / 1000:.2f} mm")
    mat = lambda root, t: str(Path(root) / f"batch{t['batch']}" / "ctFIREout" / f"ctFIREout_{t['name']}.mat")
    # ---- 2D
    jobs = [(mat(mip_root, t), _Tile(t), FIELDS.index(t["field"])) for t in mip_tiles.to_dict("records")]
    canvas = np.zeros((H, W), bool); n2 = 0
    with Pool(n_workers) as pool:
        for rr, cc, nf in pool.imap_unordered(_owned_fiber_pixels, jobs, chunksize=4):
            canvas[rr, cc] = True; n2 += nf
    log(f"2D: {n2} fibers drawn ({(time.time() - t0) / 60:.1f} min)")
    b2, _ = branch_table(skeletonize(canvas), False); del canvas
    b2 = _to_global_um(b2, geom["origin"]); b2.to_parquet(Path(out_dir) / "branches_2d.parquet")
    log(f"2D: {len(b2)} branches, {b2.skeleton_id.nunique()} networks ({(time.time() - t0) / 60:.1f} min)")
    # ---- 3D: global plane of every plane tile = rint((plane * dz + field z offset) / dz)
    pt = plane_tiles.copy(); pt["field_index"] = pt.field.map(FIELDS.index)
    pt["global_plane"] = np.rint((pt.z * FL_PLANE_UM + geom["z_offset"][pt.field_index]) / FL_PLANE_UM).astype(int)
    g0 = int(pt.global_plane.min()); nz = int(pt.global_plane.max()) - g0 + 1
    stack = np.zeros((nz + 2, H, W), bool); n3 = 0
    jobs = [(mat(plane_root, t), _Tile(t), int(t["field_index"])) for t in pt.to_dict("records")]
    with Pool(n_workers) as pool:
        for (rr, cc, nf), gz in zip(pool.imap(_owned_fiber_pixels, jobs, chunksize=8), pt.global_plane.values):
            stack[gz - g0 + 1, rr, cc] = True; n3 += nf
    log(f"3D: {n3} plane fibers drawn, global planes {g0}-{g0 + nz - 1} ({(time.time() - t0) / 60:.1f} min)")
    _G["stack"] = stack
    corners = [(y, x) for y in range(0, H, 1024) for x in range(0, W, 1024)]
    with Pool(n_workers) as pool:
        parts = [p for p in pool.map(_thin_block, corners, chunksize=1) if p is not None]
    _G.pop("stack"); del stack
    z = np.concatenate([p[0] for p in parts]); r = np.concatenate([p[1] for p in parts]); c = np.concatenate([p[2] for p in parts])
    np.savez_compressed(Path(out_dir) / "skeleton3d_stitched.npz", z=z, y=r, x=c, first_global_plane=g0)
    thinned = np.zeros((nz + 2, H, W), bool); thinned[z, r, c] = True
    b3, _ = branch_table(thinned, True); del thinned
    b3 = _to_global_um(b3, geom["origin"]); b3["z_um"] = (g0 - 1 + b3.pop("mid_plane")) * FL_PLANE_UM
    b3.to_parquet(Path(out_dir) / "branches_3d.parquet")
    log(f"3D: {len(b3)} branches, {b3.skeleton_id.nunique()} networks ({(time.time() - t0) / 60:.1f} min)")
    summary = dict(canvas_px=[int(H), int(W)], fibers2d=n2, fibers3d=n3, branches2d=len(b2), branches3d=len(b3),
                   networks2d=int(b2.skeleton_id.nunique()), networks3d=int(b3.skeleton_id.nunique()), planes=[g0, g0 + nz - 1],
                   minutes=(time.time() - t0) / 60)
    (Path(out_dir) / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary
