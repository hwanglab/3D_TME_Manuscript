"""Tumor / non-tumor cores from Xenium, as 50 um windows of every field, placed in the stitched frame.

data/region_windows_50um.csv holds, for every 50 um window (field, window_row, window_col) of the original analysis:
    n_xenium_cells        typed Xenium cells within 100 um of the window centre (adjacent section, cell typing of 2026-08-13)
    epithelial_fraction   fraction of those cells typed epithelial
    region                'tumor' (epithelial fraction >= 0.5), 'non-tumor' (<= 0.1) or 'other'; both cores eroded by 150 um
How it was made (original analysis scripts 05-07, not repeated here because the Xenium data are not part of this repository): the Xenium
cell map was registered to the HT tissue map by a similarity transform (flip, 199 deg rotation, scale 1.02, NCC of tissue/density
maps at 20 um/px), refined by per-field local shifts (HT DAPI vs Xenium cell density), and the epithelial fraction was counted per window.
A window's centre in the stitched frame is the field corner (step 6) + (window index x 160 + 80) x 0.313 um.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .config import BIN_PIXEL_UM, FIELDS, WINDOW_PX


def load_region_windows(data_dir: Path, layout: dict, tissue_fraction: dict | None = None) -> pd.DataFrame:
    """Region windows with their centre (y_um, x_um) in the stitched frame. If `tissue_fraction` (field -> (39, 39) array of the tissue
    fraction of each window) is given, it replaces the stored tissue fraction."""
    win = pd.read_csv(Path(data_dir) / "region_windows_50um.csv")
    pos = np.array(layout["pos_um"]); fi = win.field.map(FIELDS.index).values
    win["y_um"] = pos[fi, 0] + (win.window_row * WINDOW_PX + WINDOW_PX / 2) * BIN_PIXEL_UM
    win["x_um"] = pos[fi, 1] + (win.window_col * WINDOW_PX + WINDOW_PX / 2) * BIN_PIXEL_UM
    if tissue_fraction is not None:
        win["tissue_fraction"] = [float(tissue_fraction[f][i, j]) for f, i, j in zip(win.field, win.window_row, win.window_col)]
    else:
        win["tissue_fraction"] = win.tissue_fraction_original
    return win


def window_tissue_fraction(tissue_bin: np.ndarray) -> np.ndarray:
    """Tissue fraction of every 50 um window of a field (tissue mask on the 0.313 um grid)."""
    n = tissue_bin.shape[0] // WINDOW_PX
    return tissue_bin[:n * WINDOW_PX, :n * WINDOW_PX].reshape(n, WINDOW_PX, n, WINDOW_PX).mean((1, 3))


def label_branches(branches: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Give every branch the region and field of the 50 um window (tissue >= 0.5) that contains its end-node midpoint
    ('none' if no such window; in field overlaps the nearest window centre wins). Adds the 500 um bootstrap block id `blk`."""
    w = windows[windows.tissue_fraction >= 0.5]
    tree = cKDTree(np.c_[w.y_um, w.x_um])
    dist, idx = tree.query(np.c_[branches.y_um, branches.x_um], p=np.inf)       # Chebyshev distance: inside the square window
    inside = dist <= WINDOW_PX * BIN_PIXEL_UM / 2
    out = branches.assign(region=np.where(inside, w.region.values[idx], "none"), field=np.where(inside, w.field.values[idx], "none"))
    out["blk"] = (out.y_um // 500).astype(int).astype(str) + "_" + (out.x_um // 500).astype(int).astype(str)
    return out
