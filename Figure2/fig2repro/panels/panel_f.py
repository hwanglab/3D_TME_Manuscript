"""Panel f: 3D CT-FIRE collagen networks of the 150 um crops of tumor ROI 4 and non-tumor ROI 7.

The field's 3D skeleton (plane fibers stacked at their depth, dilated 3 x 3 x 3, thinned in 3D) is cut to the crop plus a 100 um margin
(networks are measured in this larger box so that networks leaving the crop keep their length), converted to skan branches, and every
branch touching the 150 um crop is drawn as a 3D polyline (depth smoothed along the branch, sigma 3 um), coloured by the longest path of
its connected network (turbo, log scale 5-2,000 um). Depth increases downwards.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.ndimage import gaussian_filter1d

from ..config import BIN_PIXEL_UM as RES, BIN_PX, DEPTH_SMOOTHING_UM, FL_PLANE_UM as DZ, ROI_CROP_PX as S
from ..contact import roi_geometry
from ..fiber_graph import branch_table
from ..field_skeleton3d import load_field_skeleton3d
from .style import roi_badge

NETWORK_MARGIN_PX = 320                      # 100 um
PATH_NORM = LogNorm(5, 2000)


def roi_network_polylines(skeleton_dir, roi) -> tuple[list, dict]:
    """[(polyline (x, y, z) in um relative to the crop corner, network longest path um)] for branches touching the crop; summary numbers."""
    from skan import Skeleton
    g = roi_geometry(roi.window_row, roi.window_col); r0, c0 = g["row0"], g["col0"]
    ys, xs = max(r0 - NETWORK_MARGIN_PX, 0), max(c0 - NETWORK_MARGIN_PX, 0)
    ye, xe = min(r0 + S + NETWORK_MARGIN_PX, BIN_PX), min(c0 + S + NETWORK_MARGIN_PX, BIN_PX)
    z, y, x = load_field_skeleton3d(skeleton_dir, roi.field)
    m = (y >= ys) & (y < ye) & (x >= xs) & (x < xe); z, y, x = z[m], y[m], x[m]; z0 = int(z.min()) - 1
    vol = np.zeros((int(z.max()) - z0 + 2, ye - ys, xe - xs), bool); vol[z - z0, y - ys, x - xs] = True
    oy, ox = r0 - ys, c0 - xs
    table, _ = branch_table(vol, True); sk = Skeleton(vol, spacing=(DZ, RES, RES)); out = []
    for k in range(len(table)):
        c = sk.path_coordinates(k)
        if not ((c[:, 1] >= oy) & (c[:, 1] < oy + S) & (c[:, 2] >= ox) & (c[:, 2] < ox + S)).any():
            continue
        p = np.c_[(c[:, 2] - ox) * RES, (c[:, 1] - oy) * RES, (c[:, 0] + z0) * DZ]
        if len(p) > 2:
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
            p[:, 2] = gaussian_filter1d(p[:, 2], DEPTH_SMOOTHING_UM / max(arc[-1] / (len(p) - 1), 1e-6), mode="nearest")
        out.append((p, float(table.net_path_um.iloc[k]), int(table.skeleton_id.iloc[k])))
    nets = {n for _, _, n in out}
    info = dict(roi=int(roi.roi), field=roi.field, branches=len(out), networks=len(nets), max_network_path_um=max(v for _, v, _ in out))
    return out, info


def draw_panel_f(ax, polylines, roi, elev: float = 62, azim: float = -90, label_roi: bool = True):
    """Draw one ROI network in a 3D axes. label_roi=False omits the ROI badge and the region caption (Extended Data Fig. 2-b)."""
    cmap = plt.get_cmap("turbo")
    zs = np.concatenate([p[:, 2] for p, _, _ in polylines]); zl = (zs.min() - 1, zs.max() + 1)
    for p, v, _ in sorted(polylines, key=lambda t: t[1]):            # long networks drawn last (on top)
        ax.plot(p[:, 0], p[:, 1], p[:, 2], color=cmap(PATH_NORM(np.clip(v, 5, 2000))), lw=0.7)
    ax.set_xlim(0, S * RES); ax.set_ylim(S * RES, 0); ax.set_zlim(zl[1], zl[0]); ax.view_init(elev, azim)
    ax.set_box_aspect((1, 1, max((zl[1] - zl[0]) / (S * RES), 0.3)), zoom=1.1); ax.tick_params(labelsize=6, pad=-2)
    ax.zaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_xlabel("x (µm)", fontsize=7, labelpad=-4); ax.set_ylabel("y (µm)", fontsize=7, labelpad=-4); ax.set_zlabel("z (µm)", fontsize=7, labelpad=-4)
    if not label_roi:
        return ax
    roi_badge(ax, 0.02, 0.98, roi.roi, roi.region, transform=ax.transAxes, fontsize=9)
    ax.text2D(0.5, -0.04, roi.region, transform=ax.transAxes, ha="center", va="top", fontsize=8)   # "tumor" / "non-tumor" under the cube
    return ax


def colorbar_f(fig, cax):
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=PATH_NORM, cmap="turbo"), cax=cax)
    cb.set_label("longest path of the connected network (µm, log)", fontsize=7); cb.ax.tick_params(labelsize=6)
    return cb
