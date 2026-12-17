"""Extended Data Fig. 2-b (layout of Extended_Fig2.b.png, 2026-12-16).

    a  stitched HT section with the tumor / non-tumor cores and the eight ROIs (as Fig. 2d without the Xenium overlay), and the H&E
       image of the same section (data/he/HE_section_ed2b.png: not computed from the TCF files; it is the H&E panel of the author's
       Extended_Fig2.b.png, cropped at rows 3772-6353, columns 693-3175 of that image, transparent background)
    b  per ROI: FITC projection of the 150 um crop with its 2D CT-FIRE branches (top) and the 3D CT-FIRE network (bottom, as Fig. 2f);
       branches coloured by the longest path of their connected network, measured in the crop + 100 um margin (turbo, log 5-2,000 um)
    The eight ROIs of panels a and b are the 'stiffness ROIs' of the original script 25d (data/rois_ed2b.csv), not the Fig. 2 ROIs.
    c  mean length of 3D branches >= 7 um at every depth plane, tumor vs non-tumor (depth_length.mean_length_by_depth)
    d  % tumor branches >= c minus % non-tumor branches >= c, for cutoffs c = 3-20 um (depth_length.length_cutoff_gap)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from ..config import BIN_PIXEL_UM, BIN_PX, FIELDS, ROI_CROP_PX, WINDOW_PX
from ..contact import projection_skeleton, roi_geometry
from ..fiber_graph import branch_table
from ..depth_length import DEPTH_SHOWN_UM
from .panel_d import DISPLAY_UM
from .panel_f import NETWORK_MARGIN_PX, PATH_NORM
from .style import (NONTUMOR, NONTUMOR_CORE_LINE, NONTUMOR_LIGHT, TUMOR, TUMOR_CORE_LINE, TUMOR_LIGHT, roi_badge)

RES, S = BIN_PIXEL_UM, ROI_CROP_PX      # 0.313 um analysis pixel, 480 px (150 um) ROI crop
SCALE_BAR_UM = 25


# ---- a: section map and H&E --------------------------------------------------------------------------------------------
def draw_section_map(ax, rasters: dict, rois, layout: dict):
    """HT section map with tumor / non-tumor core outlines, ROI boxes and numbered badges (no Xenium overlay)."""
    ht = rasters["ht"]; lo, hi = np.nanpercentile(ht, [2, 99.5]); ext = rasters["extent_mm"]; origin = rasters["origin"]
    ax.set_facecolor("black")
    ax.imshow(np.ma.masked_invalid(ht), cmap="gray", vmin=lo, vmax=hi, extent=ext, interpolation="nearest")
    yc = (np.arange(ht.shape[0]) + 0.5) * DISPLAY_UM / 1000; xc = (np.arange(ht.shape[1]) + 0.5) * DISPLAY_UM / 1000
    ax.contour(xc, yc, rasters["region"] == 1, [0.5], colors=[TUMOR_CORE_LINE], linewidths=0.8)
    ax.contour(xc, yc, rasters["region"] == 2, [0.5], colors=[NONTUMOR_CORE_LINE], linewidths=0.8)
    pos = np.array(layout["pos_um"]); crop_mm = ROI_CROP_PX * BIN_PIXEL_UM / 1000
    for q in rois.itertuples():
        fi = FIELDS.index(q.field)
        cy = (pos[fi, 0] + (q.window_row * WINDOW_PX + WINDOW_PX / 2) * BIN_PIXEL_UM - origin[0]) / 1000
        cx = (pos[fi, 1] + (q.window_col * WINDOW_PX + WINDOW_PX / 2) * BIN_PIXEL_UM - origin[1]) / 1000
        ax.add_patch(plt.Rectangle((cx - crop_mm / 2, cy - crop_mm / 2), crop_mm, crop_mm, fill=False, ec="yellow", lw=0.6))
        ax.annotate(str(q.roi), (cx, cy - crop_mm / 2), xytext=(cx + 0.25, cy - 0.35), fontsize=9, weight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.25", fc=TUMOR if q.region == "tumor" else NONTUMOR, ec="yellow", lw=1.0),
                    arrowprops=dict(arrowstyle="-", color="yellow", lw=0.6))
    x0, y0 = ext[0] + 0.25, ext[3] + 0.35                                  # 1 mm scale bar, top left
    ax.plot([x0, x0 + 1], [y0, y0], color="w", lw=1.2, solid_capstyle="butt")
    ax.text(x0 + 0.5, y0 + 0.05, "1 mm", color="w", ha="center", va="top", fontsize=8)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_xticks([]); ax.set_yticks([])
    ax.legend(handles=[plt.Line2D([], [], color=TUMOR_CORE_LINE, lw=1.2), plt.Line2D([], [], color=NONTUMOR_CORE_LINE, lw=1.2),
                       plt.Rectangle((0, 0), 1, 1, fill=False, ec="yellow", lw=1)],
              labels=["tumor core (epithelial ≥ 0.5)", "non-tumor core (epithelial ≤ 0.1)", "ROI (150 µm crop)"],
              loc="lower left", fontsize=8, framealpha=0.6, handlelength=1.2, borderpad=0.3)
    return ax


def draw_he(ax, he_png):
    """H&E image of the section (white background), no axes."""
    ax.imshow(plt.imread(he_png)); ax.set_axis_off()
    return ax


# ---- b: 2D CT-FIRE branches on the FITC projection of each ROI ---------------------------------------------------------
def roi_mip_branches(roi, mip_tiles, mip_root, fitc_mip) -> dict:
    """FITC projection of the 150 um crop and its 2D CT-FIRE branches coloured by network longest path.

    The projection skeleton is built for the crop + 100 um margin (fibers of every tile touching that box, drawn as 1 px lines,
    skeletonized), converted to skan branches, and the branches touching the crop are returned as polylines (x, y in crop px) with the
    longest path of their network (um), as for the 3D networks of panel f."""
    from skan import Skeleton
    g = roi_geometry(roi.window_row, roi.window_col); r0, c0 = g["row0"], g["col0"]
    ys, xs = max(r0 - NETWORK_MARGIN_PX, 0), max(c0 - NETWORK_MARGIN_PX, 0)
    ye, xe = min(r0 + S + NETWORK_MARGIN_PX, BIN_PX), min(c0 + S + NETWORK_MARGIN_PX, BIN_PX)
    size = max(ye - ys, xe - xs)
    skel = projection_skeleton(mip_tiles, mip_root, roi.field, ys, xs, size)[:ye - ys, :xe - xs]
    table, _ = branch_table(skel, False); sk = Skeleton(skel, spacing=(RES, RES)); oy, ox = r0 - ys, c0 - xs
    segments, values = [], []
    for k in range(len(table)):
        c = sk.path_coordinates(k)
        if ((c[:, 0] >= oy) & (c[:, 0] < oy + S) & (c[:, 1] >= ox) & (c[:, 1] < ox + S)).any():
            segments.append(np.c_[c[:, 1] - ox, c[:, 0] - oy]); values.append(float(table.net_path_um.iloc[k]))
    fitc = np.asarray(fitc_mip[2 * r0:2 * (r0 + S), 2 * c0:2 * (c0 + S)], np.float32).reshape(S, 2, S, 2).mean((1, 3))   # binned 2 x 2
    return dict(fitc=fitc, segments=segments, values=np.array(values), branches=len(segments))


def draw_roi_mip(ax, data: dict, roi):
    """FITC projection (1-99.7th percentile, upper bound x 1.6) + coloured 2D branches, ROI badge, 25 um scale bar, frame in region colour."""
    lo, hi = np.percentile(data["fitc"], [1, 99.7])
    ax.imshow(data["fitc"], cmap="gray", vmin=lo, vmax=hi * 1.6)
    lc = LineCollection(data["segments"], cmap="turbo", norm=PATH_NORM, linewidths=0.6)
    lc.set_array(np.clip(data["values"], 5, 2000)); ax.add_collection(lc)
    bar_px = SCALE_BAR_UM / RES
    ax.plot([20, 20 + bar_px], [462, 462], color="w", lw=1.0, solid_capstyle="butt")
    ax.text(20, 455, f"{SCALE_BAR_UM} µm", color="w", fontsize=8, va="bottom")
    ax.set_xlim(0, S); ax.set_ylim(S, 0); ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(TUMOR if roi.region == "tumor" else NONTUMOR); spine.set_linewidth(0.8)
    roi_badge(ax, 0.02, 0.98, roi.roi, roi.region, fontsize=8)
    return ax


def colorbar_b(fig, cax):
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=PATH_NORM, cmap="turbo"), cax=cax, orientation="horizontal")
    cb.set_label("longest path of the connected network (µm, log)", fontsize=8); cb.ax.tick_params(labelsize=8)
    return cb


# ---- c: mean 3D branch length by depth ---------------------------------------------------------------------------------
def draw_depth_mean_length(ax, depth_table):
    """Grouped bars per depth plane (tumor red, non-tumor blue) with 95% block-bootstrap CIs; depths 35-60 um."""
    d = depth_table[(depth_table.depth_um >= DEPTH_SHOWN_UM[0]) & (depth_table.depth_um <= DEPTH_SHOWN_UM[1])]
    depths = np.sort(d.depth_um.unique()); x = np.arange(len(depths)); w = 0.4
    for j, (region, colour) in enumerate((("tumor", TUMOR_LIGHT), ("non-tumor", NONTUMOR_LIGHT))):
        r = d[d.region == region].set_index("depth_um").loc[depths]
        ax.bar(x + (j - 0.5) * w, r.mean_L_um, w, color=colour, label=region,
               yerr=[r.mean_L_um - r.ci_lo, r.ci_hi - r.mean_L_um], error_kw=dict(lw=0.5, ecolor="0.3", capsize=1.5, capthick=0.5))
    ax.set_xticks(x); ax.set_xticklabels([f"{z:.1f}" for z in depths], rotation=60, fontsize=8)
    ax.set_xlim(-0.6, len(depths) - 0.4); ax.set_ylim(0, 14); ax.set_yticks(range(0, 15, 2)); ax.tick_params(axis="y", labelsize=6)
    ax.set_xlabel("Depth in stitched volume (µm)", fontsize=9); ax.set_ylabel("Mean 3D branch length (µm)", fontsize=9)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9, handlelength=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


# ---- d: cumulative branch-fraction difference by length cutoff ---------------------------------------------------------
def draw_cutoff_gap(ax, gap_table, cmax: float = 20):
    """Difference in % of branches >= c (tumor minus non-tumor) with 95% CIs, c = 3 to `cmax` um."""
    g = gap_table[gap_table.cutoff_um <= cmax]
    ax.errorbar(g.cutoff_um, g.gap_pct, yerr=[g.gap_pct - g.gap_lo, g.gap_hi - g.gap_pct], color="#1f4e79", marker="D", ms=2.5, lw=1.2,
                elinewidth=0.4, ecolor="0.35", capsize=1.5, capthick=0.4, label="% tumor branches ≥ c  −  % non-tumor branches ≥ c")
    ax.set_xticks(np.arange(3, cmax + 0.1, 1)); ax.set_xticklabels([f"{int(c)}" for c in np.arange(3, cmax + 0.1, 1)], rotation=90, fontsize=8)
    ax.set_xlim(2.7, cmax + 0.3); ax.set_ylim(0, 16); ax.set_yticks(range(0, 17, 2)); ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("Branch length cutoff c (µm)", fontsize=9); ax.set_ylabel("Difference in % of branches\n(points)", fontsize=9)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=9, handlelength=1.5)
    ax.spines[["top", "right"]].set_visible(False)
    return ax
