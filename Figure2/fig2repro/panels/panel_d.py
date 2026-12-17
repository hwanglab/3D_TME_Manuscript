"""Panel d: the stitched section coloured by Xenium epithelial fraction, with tumor / non-tumor core outlines and the eight ROIs.

Display raster of 2.5 um. Every display pixel belongs to the field whose centre is nearest (the ownership rule of the stitched graph);
its grey value is that field's HT projection (bright = high refractive index; glass outside the tissue mask is black), and its colour is the
epithelial fraction of the 50 um window of that field containing it (Reds, alpha 0.55). Cyan / green lines outline the tumor
(epithelial fraction >= 0.5) and non-tumor (<= 0.1) cores; yellow boxes mark the 150 um ROI crops; numbered circles label the ROIs.
"""
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import ndimage as ndi

from ..config import BIN_PIXEL_UM, BIN_PX, FIELDS, WINDOW_PX, ROI_CROP_PX
from .style import NONTUMOR, NONTUMOR_CORE_LINE, TUMOR, TUMOR_CORE_LINE

DISPLAY_UM = 2.5


def stitched_display_rasters(layout: dict, ht_mips: dict, tissue16: dict, region_windows: pd.DataFrame, ht_pixel_um: float):
    """HT grey map, epithelial fraction map and region map (1 tumor / 2 non-tumor / 0 other) on a 2.5 um raster of the stitched frame.
    Ownership: a display pixel takes its values from the nearest field (by field centre) whose 50 um window grid covers it
    (39 x 160 px = 1,954 um of the 2,000 um field); pixels outside every window grid fall back to the nearest field containing them."""
    pos = np.array(layout["pos_um"]); fov = BIN_PX * BIN_PIXEL_UM; centres = pos + fov / 2; win_um = WINDOW_PX * BIN_PIXEL_UM
    n_win = BIN_PX // WINDOW_PX
    origin = pos.min(0); shape = np.ceil((pos.max(0) - origin + fov) / DISPLAY_UM).astype(int)
    yy, xx = np.meshgrid(origin[0] + (np.arange(shape[0]) + 0.5) * DISPLAY_UM, origin[1] + (np.arange(shape[1]) + 0.5) * DISPLAY_UM, indexing="ij")
    ht = np.full(shape, np.nan, np.float32); epi = np.full(shape, np.nan, np.float32); reg = np.zeros(shape, np.int8)
    best = np.full(shape, np.inf)                                                     # ownership rank of the current owner
    win = region_windows.set_index(["field", "window_row", "window_col"])
    for fi, field in enumerate(FIELDS):
        uy, ux = yy - pos[fi, 0], xx - pos[fi, 1]                                      # field-local um
        inside = (uy >= 0) & (ux >= 0) & (uy < fov) & (ux < fov)
        covered = inside & (uy < n_win * win_um) & (ux < n_win * win_um)
        rank = np.hypot(yy - centres[fi, 0], xx - centres[fi, 1]) + np.where(covered, 0, 1e6)   # covered pixels always win
        take = inside & (rank < best)
        if not take.any():
            continue
        best[take] = rank[take]; ty, tx = uy[take], ux[take]
        h16, t16 = ht_mips[field], tissue16[field]; k16 = 16 * ht_pixel_um; k8 = 8 * BIN_PIXEL_UM
        hi_, hj_ = np.clip((ty / k16).astype(int), 0, h16.shape[0] - 1), np.clip((tx / k16).astype(int), 0, h16.shape[1] - 1)
        ti_, tj_ = np.clip((ty / k8).astype(int), 0, t16.shape[0] - 1), np.clip((tx / k8).astype(int), 0, t16.shape[1] - 1)
        ht[take] = np.where(t16[ti_, tj_], h16[hi_, hj_], np.nan)
        key = pd.MultiIndex.from_arrays([(ty / win_um).astype(int), (tx / win_um).astype(int)])
        rows = win.loc[field].reindex(key); ok = (rows.tissue_fraction.values >= 0.5)
        e = np.where(ok, rows.epithelial_fraction.values, np.nan)
        r = np.where(ok, rows.region.map({"tumor": 1, "non-tumor": 2, "other": 0}).fillna(0).values, 0).astype(np.int8)
        epi[take], reg[take] = e, r
    # field edges leave seams of a few display pixels without value (dark FOV border, no window); fill seams <= 3 px (7.5 um) wide
    # from the nearest valid pixel so that the core outlines do not follow the field borders
    for valid, arrays in ((~np.isnan(epi), (epi, reg)), (~np.isnan(ht), (ht,))):
        dist, (iy, ix) = ndi.distance_transform_edt(~valid, return_indices=True)
        seam = (~valid) & (dist <= 3) & (ndi.distance_transform_edt(~ndi.binary_closing(valid, iterations=3)) == 0)
        for a in arrays:
            a[seam] = a[iy[seam], ix[seam]]
    extent_mm = [0, shape[1] * DISPLAY_UM / 1000, shape[0] * DISPLAY_UM / 1000, 0]
    return dict(ht=ht, epi=epi, region=reg, origin=origin, extent_mm=extent_mm)


def binned_ht_mip(ht_mip: np.ndarray) -> np.ndarray:
    """HT projection binned 16 x 16 (~2.5 um) for the display map."""
    n = ht_mip.shape[0] // 16 * 16
    return np.asarray(ht_mip[:n, :n], np.float32).reshape(n // 16, 16, n // 16, 16).mean((1, 3))


def draw_panel_d(ax, rasters: dict, rois: pd.DataFrame, layout: dict):
    ht = rasters["ht"]; lo, hi = np.nanpercentile(ht, [2, 99.5]); ext = rasters["extent_mm"]; origin = rasters["origin"]
    ax.set_facecolor("black")
    ax.imshow(np.ma.masked_invalid(ht), cmap="gray", vmin=lo, vmax=hi, extent=ext, interpolation="nearest")
    im = ax.imshow(np.ma.masked_invalid(rasters["epi"]), cmap="Reds", vmin=0, vmax=1, alpha=0.55, extent=ext, interpolation="nearest")
    yc = (np.arange(ht.shape[0]) + 0.5) * DISPLAY_UM / 1000; xc = (np.arange(ht.shape[1]) + 0.5) * DISPLAY_UM / 1000
    ax.contour(xc, yc, rasters["region"] == 1, [0.5], colors=[TUMOR_CORE_LINE], linewidths=1.0)
    ax.contour(xc, yc, rasters["region"] == 2, [0.5], colors=[NONTUMOR_CORE_LINE], linewidths=1.0)
    pos = np.array(layout["pos_um"]); crop_mm = ROI_CROP_PX * BIN_PIXEL_UM / 1000
    for q in rois.itertuples():
        fi = FIELDS.index(q.field)
        cy = (pos[fi, 0] + (q.window_row * WINDOW_PX + WINDOW_PX / 2) * BIN_PIXEL_UM - origin[0]) / 1000
        cx = (pos[fi, 1] + (q.window_col * WINDOW_PX + WINDOW_PX / 2) * BIN_PIXEL_UM - origin[1]) / 1000
        ax.add_patch(plt.Rectangle((cx - crop_mm / 2, cy - crop_mm / 2), crop_mm, crop_mm, fill=False, ec="yellow", lw=1.0))
        ax.annotate(str(q.roi), (cx, cy - crop_mm / 2), xytext=(cx + 0.25, cy - 0.35), fontsize=9, weight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.25", fc=TUMOR if q.region == "tumor" else NONTUMOR, ec="yellow", lw=1.0),
                    arrowprops=dict(arrowstyle="-", color="yellow", lw=0.8))
    ax.plot([ext[1] - 1.25, ext[1] - 0.25], [ext[2] - 0.2] * 2, color="w", lw=3, solid_capstyle="butt")
    ax.text(ext[1] - 0.75, ext[2] - 0.27, "1 mm", color="w", ha="center", va="bottom", fontsize=8)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_xticks([]); ax.set_yticks([])
    ax.legend(handles=[plt.Line2D([], [], color=TUMOR_CORE_LINE, lw=1.5), plt.Line2D([], [], color=NONTUMOR_CORE_LINE, lw=1.5)],
              labels=["tumor core", "non-tumor core"], loc="lower left", fontsize=7, framealpha=0.9)
    cax = ax.inset_axes([0.06, 0.93, 0.2, 0.015]); cb = plt.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cax.set_title("Xenium epithelial fraction (100 µm)", fontsize=7, color="w", loc="left"); cax.tick_params(colors="w", labelsize=7)
    return ax
