"""One worked example of the chain behind Fig. 2g: CT-FIRE fiber tracing -> branch graph -> long straight fiber fraction (fLS).

The 150 um crop of the Fig. 2 tumor example ROI 4 (TP01) is cut from its production CT-FIRE input tile (same 8-bit scaling, same Otsu
background set to 0, plus the same 128 px tile margin) and run once more through CT-FIRE with the default parameters of
data/ctfire/CTFP_cluster.txt. Only the last line, cP.plotflag, is changed from 0 to 1, so that CT-FIRE also writes its curvelet
reconstruction (CTRimg_<name>.tif). Everything shown is read from that run's output .mat file:
    data.X / data.F   FIRE fiber pieces before linking and post-processing
    data.xlink        nucleation / cross-link points (local maxima of the distance map)
    data.Xa / data.Fa final fibers; data.M.L their lengths (only fibers > LL1 = 30 px are kept by the pipeline)
Because the crop and its margin are smaller than the production tile, fibers near the crop edge can differ slightly from the
production run; the branch graph of panel (5) of the method figure comes from the PRODUCTION fibers (contact.projection_skeleton).
The fLS value of the example is read from the Fig. 2g unit table (long_straight.block_units) for the 500 um block x region holding ROI 4.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
import tifffile

from .config import (BIN_PIXEL_UM as RES, BRANCH_MIN_LENGTH_UM, CTFIRE_MIN_FIBER_PX, CTFIRE_TILE_MARGIN_PX as MARGIN, CTFIRE_XA_ROW_COL,
                     ROI_CROP_PX as N, WINDOW_PX)
from .contact import projection_skeleton, roi_geometry
from .fiber_graph import branch_table
from .long_straight import LONG_BRANCH_MIN_UM, STRAIGHT_MIN_S

EXAMPLE_ROI = 4                      # Fig. 2 tumor example (TP01), also shown in panels e and f
BRANCH_MARGIN_PX = 64                # skeleton built on crop + 20 um so branches are not cut at the crop edge


def _tile_of_crop(mip_tiles: pd.DataFrame, field: str, r0: int, c0: int) -> pd.Series:
    """Production projection tile whose padded box holds the whole 150 um crop."""
    t = mip_tiles[(mip_tiles.field == field) & (mip_tiles.off_y <= r0) & (mip_tiles.off_x <= c0)
                  & (mip_tiles.core_y1 + MARGIN >= r0 + N) & (mip_tiles.core_x1 + MARGIN >= c0 + N)]
    assert len(t), "no single tile holds the crop"
    return t.iloc[0]


def run_example(paths, roi: pd.Series, mip_tiles: pd.DataFrame, force: bool = False) -> dict:
    """Cut the crop (+ tile margin) from the production CT-FIRE input tile and run CT-FIRE on it with plotflag = 1 (~20 s)."""
    out = paths.work_dir / "ctfire_explain"; out.mkdir(parents=True, exist_ok=True)
    g = roi_geometry(roi.window_row, roi.window_col); r0, c0 = g["row0"], g["col0"]
    t = _tile_of_crop(mip_tiles, roi.field, r0, c0)
    tile = tifffile.imread(paths.ctfire_mip_dir / f"batch{t['batch']}" / f"{t['name']}.tif")
    ys, xs = max(r0 - MARGIN, t.off_y), max(c0 - MARGIN, t.off_x)                       # crop + margin, inside the tile
    ye, xe = min(r0 + N + MARGIN, t.off_y + tile.shape[0]), min(c0 + N + MARGIN, t.off_x + tile.shape[1])
    name = f"roi{int(roi.roi)}_{roi.field}"
    mat = out / "ctFIREout" / f"ctFIREout_{name}.mat"
    if force or not mat.exists():
        tifffile.imwrite(out / f"{name}.tif", tile[ys - t.off_y:ye - t.off_y, xs - t.off_x:xe - t.off_x])
        params = (paths.data_dir / "ctfire" / "CTFP_cluster.txt").read_text().splitlines()
        assert params[-1].strip() == "0", "last line of CTFP_cluster.txt should be cP.plotflag = 0"
        params[-1] = "1"                                                                     # cP.plotflag = 1: also write CTRimg
        (out / "CTFP_cluster.txt").write_text("\n".join(params) + "\n")
        with open(out / "ctfire_run.log", "w") as lf:
            subprocess.run([str(paths.curvealign_dir / "run_CurveAlign_CommandLine.sh"), str(paths.matlab_runtime_dir), str(out) + "/", ".tif", "1", "all"],
                           cwd=paths.curvealign_dir, stdout=lf, stderr=subprocess.STDOUT, check=True)
    return dict(dir=out, name=name, tile=t["name"], crop_in_input=(r0 - ys, c0 - xs), row0=r0, col0=c0)


def _figure_image_area(fig_rgb: np.ndarray, shape) -> np.ndarray:
    """CTRimg is a saved MATLAB figure (white frame + axis ticks around the image): cut out the image area (rows / columns that are
    mostly non-white) and resize it to the input image size."""
    from PIL import Image
    non_white = (fig_rgb != 255).any(2) if fig_rgb.ndim == 3 else fig_rgb != 255
    ry, rx = np.where(non_white.mean(1) > 0.6)[0], np.where(non_white.mean(0) > 0.6)[0]
    area = fig_rgb[ry[0] + 2:ry[-1] - 1, rx[0] + 2:rx[-1] - 1]
    area = area[..., 0] if area.ndim == 3 else area
    return np.asarray(Image.fromarray(area).resize(shape[::-1], Image.BILINEAR)).astype(float)


def load_example(run: dict) -> dict:
    """Images and fibers of the example run, all in (row, col) px of the 150 um crop."""
    out, name = run["dir"], run["name"]; oy, ox = run["crop_in_input"]
    img = tifffile.imread(out / f"{name}.tif")
    rec = tifffile.imread(out / "ctFIREout" / f"CTRimg_{name}.tif")
    rec = _figure_image_area(rec, img.shape)
    d = sio.loadmat(out / "ctFIREout" / f"ctFIREout_{name}.mat", squeeze_me=True, struct_as_record=False)["data"]
    shift = np.array([oy, ox])
    to_crop = lambda X, f: X[np.atleast_1d(f.v).astype(int) - 1][:, CTFIRE_XA_ROW_COL] - 1 - shift
    X, Xa = np.atleast_2d(d.X).astype(float), np.atleast_2d(d.Xa).astype(float)
    pieces = [to_crop(X, f) for f in np.atleast_1d(d.F) if np.atleast_1d(f.v).size > 1]
    lengths = np.atleast_1d(d.M.L).astype(float)
    fibers = [to_crop(Xa, f) for k, f in enumerate(np.atleast_1d(d.Fa)) if lengths[k] > CTFIRE_MIN_FIBER_PX]
    L_px = lengths[lengths > CTFIRE_MIN_FIBER_PX]
    s = np.array([np.linalg.norm(p[-1] - p[0]) for p in fibers]) / L_px                     # s = chord / CT-FIRE fiber length
    xlink = np.atleast_2d(d.xlink).astype(float)[:, CTFIRE_XA_ROW_COL] - 1 - shift
    crop = lambda a: a[oy:oy + N, ox:ox + N]
    inside = lambda p: ((p[:, 0] >= 0) & (p[:, 0] < N) & (p[:, 1] >= 0) & (p[:, 1] < N)).any()
    keep = [inside(p) for p in fibers]
    return dict(image=crop(img), recon=crop(rec), pieces=[p for p in pieces if inside(p)],
                xlink=xlink[(xlink[:, 0] >= 0) & (xlink[:, 0] < N) & (xlink[:, 1] >= 0) & (xlink[:, 1] < N)],
                fibers=[p for p, k in zip(fibers, keep) if k], s=s[keep], L_um=L_px[keep] * RES)


def crop_branches(paths, roi: pd.Series, mip_tiles: pd.DataFrame) -> pd.DataFrame:
    """Branches (>= 3 um) of the PRODUCTION 2D fibers around the crop, as in the stitched graph: kept fibers drawn as 1 px lines,
    skeletonized (crossings become junctions), skan branches. One row per branch touching the crop: path (crop px), L, S,
    end-node midpoint (crop px), long_straight (L >= 20 um and S >= 0.90) and in_window (midpoint in the central 50 um window)."""
    from skan import Skeleton
    g = roi_geometry(roi.window_row, roi.window_col); r0, c0 = g["row0"], g["col0"]; ys, xs = r0 - BRANCH_MARGIN_PX, c0 - BRANCH_MARGIN_PX
    skel = projection_skeleton(mip_tiles, paths.ctfire_mip_dir, roi.field, ys, xs, N + 2 * BRANCH_MARGIN_PX)
    table, _ = branch_table(skel, False); sk = Skeleton(skel, spacing=(RES, RES))
    rows = []
    for k, b in table.iterrows():
        p = sk.path_coordinates(k) - BRANCH_MARGIN_PX
        if b.L < BRANCH_MIN_LENGTH_UM or not ((p[:, 0] >= 0) & (p[:, 0] < N) & (p[:, 1] >= 0) & (p[:, 1] < N)).any():
            continue
        mid = np.array([b.mid_row, b.mid_col]) - BRANCH_MARGIN_PX
        w0, w1 = N // 2 - WINDOW_PX // 2, N // 2 + WINDOW_PX // 2
        rows.append(dict(path=p, L=b.L, S=b.S, mid_row=mid[0], mid_col=mid[1], long_straight=bool(b.L >= LONG_BRANCH_MIN_UM and b.S >= STRAIGHT_MIN_S),
                         in_window=bool(w0 <= mid[0] < w1 and w0 <= mid[1] < w1)))
    return pd.DataFrame(rows)


def example_unit(windows: pd.DataFrame, roi: pd.Series, units: dict) -> dict:
    """The Fig. 2g unit (500 um block x region) that holds the ROI window, in 2D and 3D, from long_straight.block_units."""
    w = windows[(windows.field == roi.field) & (windows.window_row == roi.window_row) & (windows.window_col == roi.window_col)].iloc[0]
    blk = f"{int(w.y_um // 500)}_{int(w.x_um // 500)}"; out = dict(blk=blk, region=roi.region)
    for dim, u in units.items():
        r = u[(u.blk == blk) & (u.region == roi.region)]
        out[dim] = None if r.empty else dict(n=int(r.n.iat[0]), L_total_um=float(r.L.iat[0]), L_long_straight_um=float(r.long_straight_len.iat[0]),
                                             fLS=float(r.fLS.iat[0]), rank_in_region=int((u[u.region == roi.region].fLS < r.fLS.iat[0]).sum()) + 1,
                                             n_units_region=int((u.region == roi.region).sum()))
    return out


def summary(ex: dict, br: pd.DataFrame, unit: dict, run: dict) -> dict:
    """Numbers quoted in the notebook text and the figure (saved as JSON)."""
    win = br[br.in_window]
    return dict(example=run["name"], production_tile=run["tile"], n_pieces_before_linking=len(ex["pieces"]), n_xlink=len(ex["xlink"]),
                n_final_fibers=len(ex["fibers"]), fiber_s_median=float(np.median(ex["s"])), n_branches_crop=len(br),
                n_branches_window=int(len(win)), n_long_straight_window=int(win.long_straight.sum()),
                window_fLS=float(win.L[win.long_straight].sum() / win.L.sum()) if len(win) else None, unit=unit)


def save_summary(d: dict, path: Path):
    Path(path).write_text(json.dumps(d, indent=1))
