"""CT-FIRE fiber tracing (Bredfeldt et al. 2014, J Biomed Opt 19:016007), run with the CurveAlign 6.0 Beta2 command-line build.

Input images
------------
FITC (collagen-binding peptide) of one field, divided by the tile flat field, clipped to the field's FITC display range
(data/display_ranges/FITC_threshold.txt), scaled to 0-1, 2 x 2 binned (0.313 um) and scaled to 8 bit. The field is cut into tiles of
1024 px (core) plus a 128 px margin on every side; tiles whose core is < 5 % tissue are skipped.
Background: CT-FIRE's fixed threshold (5 grey levels) assumes the black background of second-harmonic images, while widefield
fluorescence has haze. In every tile, grey levels at or below the Otsu threshold of the tile's tissue pixels are set to 0.
    * projection (MIP) tiles: Otsu of each MIP tile;
    * z-plane tiles: the SAME threshold as the MIP tile at that position, so out-of-focus haze of a plane is not traced; plane tiles with
      < 0.2 % non-zero tissue pixels are skipped (nothing to trace).
Kept fibers
-----------
Only fibers longer than 30 px (CT-FIRE LL1 = 9.4 um) whose half-arc-length point lies in the tile core are kept, so every fiber is counted
once although tiles overlap by 2 x 128 px.
"""
import shutil
import subprocess
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.io as sio
import tifffile
from skimage.filters import threshold_otsu
from skimage.transform import downscale_local_mean

from .config import (BIN_PX, CTFIRE_MIN_FIBER_PX, CTFIRE_TILE_CORE_PX as CORE, CTFIRE_TILE_MARGIN_PX as MARGIN,
                     CTFIRE_XA_ROW_COL, FL_FULL_PX)
from .flatfield import gain_row


def read_display_ranges(txt_file: Path) -> dict:
    """'T01:100~3500' lines -> {'TP01': (100.0, 3500.0), ...}"""
    import re
    return {f"TP{m.group(1)}": (float(m.group(2)), float(m.group(3)))
            for m in re.finditer(r"T(\d+)\s*:\s*(\d+)\s*~\s*(\d+)", Path(txt_file).read_text())}


def to_8bit(fitc_full: np.ndarray, gain: np.ndarray, lo: float, hi: float, gain_as_float32: bool = False) -> np.ndarray:
    """Full-resolution FITC image -> flat-field corrected, clipped to [lo, hi], 0-1, 2 x 2 binned, 8 bit.
    The arithmetic stays in float32 like the original analysis. The original divided the projection by the float64 gain row and the
    z planes by the gain row cast to float32 (gain_as_float32=True); both are kept so that the CT-FIRE input tiles are bit-identical
    (a different rounding changes a few 8-bit values per tile)."""
    row = gain_row(gain, FL_FULL_PX, 1)
    corrected = np.array(fitc_full[:FL_FULL_PX, :FL_FULL_PX], np.float32)
    corrected /= row.astype(np.float32) if gain_as_float32 else row               # in place: the result stays float32
    return np.round(downscale_local_mean((np.clip(corrected, lo, hi) - lo) / (hi - lo), (2, 2)) * 255).astype(np.uint8)


def tile_box(core_y0: int, core_x0: int):
    """Core end and padded tile box (all on the 0.313 um grid of the field)."""
    core_y1, core_x1 = min(core_y0 + CORE, BIN_PX), min(core_x0 + CORE, BIN_PX)
    return core_y1, core_x1, max(core_y0 - MARGIN, 0), max(core_x0 - MARGIN, 0), min(core_y1 + MARGIN, BIN_PX), min(core_x1 + MARGIN, BIN_PX)


def make_mip_tiles(field: str, fitc_mip: np.ndarray, gain: np.ndarray, display_range, tissue_bin: np.ndarray,
                   out_root: Path, n_batches: int, first_index: int = 0) -> list:
    """Write the CT-FIRE input tiles of one field's FITC projection into out_root/batch<k>/ (tiles spread over n_batches folders
    so that n_batches CurveAlign processes can run in parallel). Returns one row per tile (geometry + background threshold)."""
    lo, hi = display_range
    img8 = to_8bit(fitc_mip, gain, lo, hi)
    rows = []
    for core_y0 in range(0, BIN_PX, CORE):
        for core_x0 in range(0, BIN_PX, CORE):
            core_y1, core_x1, ys, xs, ye, xe = tile_box(core_y0, core_x0)
            if tissue_bin[core_y0:core_y1, core_x0:core_x1].mean() < 0.05:
                continue                                                           # tile core is (almost) glass
            tile = img8[ys:ye, xs:xe].copy(); is_tissue = tissue_bin[ys:ye, xs:xe]
            values = tile[is_tissue] if is_tissue.sum() > 1000 else tile.ravel()
            otsu = float(threshold_otsu(values)) if np.ptp(values) > 0 else 0.0
            background = tile <= otsu; tile[background] = 0
            batch = (first_index + len(rows)) % n_batches
            name = f"{field}_{core_y0:04d}_{core_x0:04d}"
            (out_root / f"batch{batch}").mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(out_root / f"batch{batch}" / f"{name}.tif", tile)
            rows.append(dict(name=name, batch=batch, field=field, core_y0=core_y0, core_x0=core_x0, core_y1=core_y1, core_x1=core_x1,
                             off_y=ys, off_x=xs, lo=lo, hi=hi, otsu=otsu,
                             frac_zeroed_tissue=float(background[is_tissue].mean()) if is_tissue.any() else np.nan))
    return rows


def make_plane_tiles(field: str, tcf_path: str, gain: np.ndarray, display_range, tissue_bin: np.ndarray, mip_tiles: pd.DataFrame,
                     first_plane: int, last_plane: int, out_root: Path, n_batches: int, min_nonzero_fraction: float = 0.002) -> list:
    """CT-FIRE input tiles of every FITC plane first_plane..last_plane (the fiber depth range of the field), on the same tile grid
    as the projection tiles and with the projection tile's background threshold. Tile name <field>_z<plane>_<y0>_<x0>;
    the batch folder is chosen from a hash of the name. Returns one row per written tile."""
    lo, hi = display_range
    tiles = mip_tiles[mip_tiles.field == field]
    rows = []
    with h5py.File(tcf_path, "r") as h:
        stack = h["Data/3DFL/CH1/000000"]
        for z in range(first_plane, last_plane + 1):
            img8 = to_8bit(stack[z, :FL_FULL_PX, :FL_FULL_PX], gain, lo, hi, gain_as_float32=True)
            for t in tiles.itertuples():
                ye, xe = min(t.core_y1 + MARGIN, BIN_PX), min(t.core_x1 + MARGIN, BIN_PX)
                tile = img8[t.off_y:ye, t.off_x:xe].copy(); tile[tile <= t.otsu] = 0
                is_tissue = tissue_bin[t.off_y:ye, t.off_x:xe]
                nonzero = float((tile[is_tissue] > 0).mean()) if is_tissue.any() else 0.0
                if nonzero < min_nonzero_fraction:
                    continue
                name = f"{field}_z{z:02d}_{t.core_y0:04d}_{t.core_x0:04d}"
                batch = zlib.crc32(name.encode()) % n_batches
                (out_root / f"batch{batch}").mkdir(parents=True, exist_ok=True)
                tifffile.imwrite(out_root / f"batch{batch}" / f"{name}.tif", tile, compression="lzw")
                rows.append(dict(name=name, batch=batch, field=field, z=z, mip_tile=t.name, core_y0=t.core_y0, core_x0=t.core_x0,
                                 core_y1=t.core_y1, core_x1=t.core_x1, off_y=t.off_y, off_x=t.off_x, otsu=t.otsu, nonzero_tissue_frac=nonzero))
    return rows


def run_ctfire(tile_root: Path, curvealign_dir: Path, matlab_runtime_dir: Path, param_file: Path, log=print):
    """Run CT-FIRE (default parameters, file `CTFP_cluster.txt`) on every batch folder in parallel, one CurveAlign process per folder.
    CurveAlign writes ctFIREout/ctFIREout_<tile>.mat into each folder. Takes ~50 min for the projection tiles and ~4 h for the plane
    tiles with 8 / 18 batches on 20 cores."""
    batches = sorted(p for p in Path(tile_root).glob("batch*") if p.is_dir())
    for b in batches:
        shutil.copy(param_file, b / "CTFP_cluster.txt")

    def one(batch_dir: Path):
        with open(batch_dir / "ctfire_run.log", "w") as lf:
            subprocess.run([str(Path(curvealign_dir) / "run_CurveAlign_CommandLine.sh"), str(matlab_runtime_dir), str(batch_dir) + "/", ".tif", "1", "all"],
                           cwd=curvealign_dir, stdout=lf, stderr=subprocess.STDOUT, check=False)
        n_tif, n_mat = len(list(batch_dir.glob("*.tif"))), len(list((batch_dir / "ctFIREout").glob("ctFIREout_*.mat")))
        log(f"  {batch_dir.name}: {n_mat} / {n_tif} tiles traced")
        return n_tif, n_mat

    with ThreadPoolExecutor(len(batches)) as pool:
        counts = list(pool.map(one, batches))
    return sum(c[0] for c in counts), sum(c[1] for c in counts)


def ctfire_output_file(tile_root: Path, tile) -> Path:
    return Path(tile_root) / f"batch{tile.batch}" / "ctFIREout" / f"ctFIREout_{tile.name}.mat"


def read_tile_fibers(mat_file: Path, tile) -> list:
    """Kept fibers of one CT-FIRE output file as (polyline, half_arc_point), both in (row, col) px of the FIELD's 0.313 um grid.
    Kept = longer than 30 px and half-arc-length point inside the tile core. Missing output (CT-FIRE found nothing) -> []."""
    mat_file = Path(mat_file)
    if not mat_file.exists():
        return []
    data = sio.loadmat(mat_file, squeeze_me=True, struct_as_record=False)["data"]
    vertices = np.atleast_2d(data.Xa).astype(float)                 # final fiber vertices (x, y, ...)
    fiber_lengths = np.atleast_1d(data.M.L).astype(float)           # CT-FIRE fiber length (px)
    fibers = []
    for k, fiber in enumerate(np.atleast_1d(data.Fa)):
        if fiber_lengths[k] <= CTFIRE_MIN_FIBER_PX:
            continue
        pts = vertices[np.atleast_1d(fiber.v).astype(int) - 1][:, CTFIRE_XA_ROW_COL] - 1       # MATLAB 1-based -> 0-based (row, col)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        half_arc_point = pts[min(np.searchsorted(arc, arc[-1] / 2), len(pts) - 1)]
        in_core = (tile.core_y0 - tile.off_y <= half_arc_point[0] < tile.core_y1 - tile.off_y and
                   tile.core_x0 - tile.off_x <= half_arc_point[1] < tile.core_x1 - tile.off_x)
        if in_core:
            offset = np.array([tile.off_y, tile.off_x])
            fibers.append((pts + offset, half_arc_point + offset))
    return fibers
