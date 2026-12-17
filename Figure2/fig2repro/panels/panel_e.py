"""Panel e: contact between CD45+ nuclei and collagen in 2D and in 3D, tumor ROI 4 (left) and non-tumor ROI 7 (right).

For each ROI:
  2D (MIP)   150 um crop of the FITC projection, 2D CT-FIRE skeleton (green) and the outlines of the CD45+ nuclei (xy projection of the 3D
             labels): magenta = contact in 3D, yellow = contact in 2D only (false 2D contact), grey = no contact. White box = zoomed nucleus.
  Z planes   2 x 2 grid of four FL planes (10/37/63/90th percentile depth of the CD45+ nuclei that touch in 2D) with vCollagen as background, the 3D
             skeleton within +-1 plane and the nucleus outlines in that plane.
  zoom       one example nucleus (36 um box): 2D MIP zoom (vDAPI projection + 2D skeleton + nucleus outline, upper left) drawn over the 3D
             view (nucleus as stacked outline rings, 3D skeleton branches in the box, line = shortest 3D nucleus-fiber distance; depth up).
             ROI 4 ('over2d'): a CD45+ nucleus crossed by a projected fiber (d2 = 0) that is > 2 um from every 3D fiber (fiber above / below).
             ROI 7 ('hidden3d'): a CD45+ nucleus with no 2D contact (2 < d2 <= 15 um) but a 3D contact (d3 <= 2 um) along a real fiber.
"""
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.measure import find_contours
from skimage.morphology import skeletonize

from ..config import BIN_PIXEL_UM as RES, CONTACT_DISTANCE_UM, FL_PLANE_UM as DZ, ROI_CROP_PX as S, ROI_MARGIN_PX as M
from ..contact import PADDED_PX as N, projection_skeleton, roi_geometry
from ..fiber_graph import skeleton_paths
from ..field_skeleton3d import crop_skeleton3d
from .style import CONTACT_2D_ONLY, CONTACT_3D, FIBER, NO_CONTACT, NONTUMOR, TUMOR, roi_badge

COLOR_OF_CLASS = {3: CONTACT_3D, 2: CONTACT_2D_ONLY, 0: NO_CONTACT}
ZOOM_BOX_UM = 36.0
HALF_BOX = int(round(ZOOM_BOX_UM / 2 / RES))


def contact_class(d2, d3):
    """3 = contact in 3D, 2 = contact in 2D only (false), 0 = none."""
    return np.where(d3 <= CONTACT_DISTANCE_UM, 3, np.where(d2 <= CONTACT_DISTANCE_UM, 2, 0))


def example_roi_data(roi: pd.Series, nuclei: pd.DataFrame, orthoviews: dict, labels: np.ndarray, skeleton_dir, mip_tiles, mip_root, fitc_mip) -> dict:
    """Everything panel e needs for one ROI. `orthoviews`: the saved npz of the nucleus step (za, zb, zc0, zc1, vdapi_fl, dapi_iso);
    `labels`: isotropic label volume of the padded crop; `fitc_mip`: full-resolution FITC projection of the field (memory-mapped is fine)."""
    g = roi_geometry(roi.window_row, roi.window_col); za, zb, zc0, zc1 = (int(orthoviews[k]) for k in ("za", "zb", "zc0", "zc1"))
    sk3_pad = crop_skeleton3d(skeleton_dir, roi.field, g["row_pad"], g["col_pad"], N, za, zb)
    ref = nuclei[nuclei.roi == roi.roi]; keep = np.zeros(labels.max() + 1, bool); keep[ref.nuc.values] = True; labels = np.where(keep[labels], labels, 0)
    plane_to_iso = np.clip(np.rint(np.arange(zb - za + 1) * DZ / RES).astype(int), 0, len(labels) - 1)   # iso slice nearest each FL plane
    r0, c0 = g["row0"], g["col0"]
    fitc = np.asarray(fitc_mip[2 * r0:2 * (r0 + S), 2 * c0:2 * (c0 + S)], np.float32).reshape(S, 2, S, 2).mean((1, 3))
    skel2d_pad = projection_skeleton(mip_tiles, mip_root, roi.field, g["row_pad"], g["col_pad"], N)
    table = pd.DataFrame(dict(nuc=ref.nuc.values, z=ref.z.values, y=ref.y.values, x=ref.x.values, cd45=ref.cd45.values, d3=ref.d3_um.values,
                              d2=ref.d2_um.values, vol=ref.vol_um3.values, zmin_um=ref.zmin_um.values, zmax_um=ref.zmax_um.values))
    return dict(roi=roi, za=za, zb=zb, zc0=zc0, zc1=zc1, row_pad=g["row_pad"], col_pad=g["col_pad"], fitc=fitc,
                skel3d_pad=sk3_pad, skel2d_pad=skel2d_pad, labels_pad=labels, labels_plane=labels[plane_to_iso][:, M:M + S, M:M + S],
                labels_proj=labels.max(0)[M:M + S, M:M + S], vdapi_iso_mip=orthoviews["dapi_iso"].astype(np.float32).max(0), nuclei=table)


def _nearest_surface_fiber_pair(D, mask):
    """Closest (nucleus surface point, 3D skeleton point) pair in um (z, y, x) and the distance."""
    surf = mask & ~ndi.binary_erosion(mask); su = np.argwhere(surf)
    sp = np.c_[D["za"] * DZ + su[:, 0] * RES, su[:, 1] * RES, su[:, 2] * RES]
    fz, fy, fx = np.nonzero(D["skel3d_pad"]); fp = np.c_[(fz + D["za"]) * DZ, fy * RES, fx * RES]
    dd, ii = cKDTree(fp).query(sp); j = int(np.argmin(dd))
    return sp[j], fp[ii[j]], float(dd[j]), fp


def select_zoom_nucleus(D, mode: str) -> pd.Series:
    """Best example nucleus of a ROI. Only compact objects (z extent <= 14 um, volume <= 800 um3) are considered (merged objects out).
    over2d:   CD45+, d2 = 0, d3 > 2 um, >= 3 3D skeleton voxels over the (1 px dilated) footprint; score = voxels over the footprint
              x 1 (2.5 <= d3 <= 8 um), 0.5 (<= 10 um) or 0.15 (> 10 um); 'above' / 'below' = median fiber depth vs the nucleus depth range.
    hidden3d: CD45+, 2 < d2 <= 15 um, d3 <= 2 um, >= 20 3D skeleton voxels within 5 um of the contact point; score = min(d2, 12) x (2.5 - d3)."""
    T = D["nuclei"]; T = T[T.cd45 & (T.zmax_um - T.zmin_um <= 14) & (T.vol <= 800)]; rows = []
    for r in T.itertuples():
        mask = D["labels_pad"] == r.nuc
        if mode == "over2d":
            if not (r.d2 <= 1e-6 and r.d3 > 2):
                continue
            foot = ndi.binary_dilation(mask.any(0), iterations=1); zz = np.nonzero(D["skel3d_pad"][:, foot])[0]
            if len(zz) < 3:
                continue
            med = float(np.median((zz + D["za"]) * DZ)); cls = "above" if med > r.zmax_um else "below" if med < r.zmin_um else "mixed"
            score = len(zz) * (1.0 if 2.5 <= r.d3 <= 8 else 0.5 if r.d3 <= 10 else 0.15)
            rows.append(dict(nuc=r.nuc, cls=cls, score=score, d2=r.d2, d3=r.d3, y=r.y, x=r.x, zmin_um=r.zmin_um, zmax_um=r.zmax_um, fiber_z_um=med))
        else:
            if not (2 < r.d2 <= 15 and r.d3 <= 2):
                continue
            a, b, _, fp = _nearest_surface_fiber_pair(D, mask)
            if (np.linalg.norm(fp - b, axis=1) <= 5.0).sum() < 20:
                continue
            rows.append(dict(nuc=r.nuc, cls="contact", score=min(r.d2, 12) * (2.5 - r.d3), d2=r.d2, d3=r.d3, y=r.y, x=r.x,
                             zmin_um=r.zmin_um, zmax_um=r.zmax_um, fiber_z_um=float(b[0])))
    C = pd.DataFrame(rows)
    if mode == "over2d" and len(C) and (C.cls != "mixed").any():
        C = C[C.cls != "mixed"]
    return C.sort_values("score", ascending=False).iloc[0]


def _outlines(ax, lab2d, ids, color, lw):
    segs, sl = [], ndi.find_objects(lab2d)
    for i in ids:
        if i > len(sl) or sl[i - 1] is None:
            continue
        s = sl[i - 1]; m = np.pad(lab2d[s] == i, 1).astype(float)
        segs += [np.c_[c[:, 1] + s[1].start - 1, c[:, 0] + s[0].start - 1] for c in find_contours(m, 0.5)]
    ax.add_collection(LineCollection(segs, colors=color, linewidths=lw))


def _fibers_2d(ax, skel, lw):
    ax.add_collection(LineCollection([np.c_[c[:, 1], c[:, 0]] for c in skeleton_paths(skel)], colors=FIBER, linewidths=lw, capstyle="round"))


def draw_panel_e(fig, cell, D, zoom: pd.Series, mode: str):
    """Layout of one ROI (as in Figure2-3): 2D MIP | 2 x 2 Z planes | zoom area = 2D MIP zoom (top left) over the 3D view of the same nucleus."""
    roi = D["roi"]; col = TUMOR if roi.region == "tumor" else NONTUMOR
    P = D["nuclei"][D["nuclei"].cd45].copy(); P["k"] = contact_class(P.d2.values, P.d3.values)
    sub = cell.subgridspec(2, 4, width_ratios=[2, 1, 1, 2.3], wspace=0.04, hspace=0.04)
    # ---- 2D view: FITC projection, 2D skeleton, CD45+ outlines coloured by contact class, white box = zoomed nucleus
    A = fig.add_subplot(sub[:, 0]); I = D["fitc"]; lo, hi = np.percentile(I, [1, 99.7]); A.imshow(I, cmap="gray", vmin=lo, vmax=hi * 1.6)
    _fibers_2d(A, D["skel2d_pad"][M:M + S, M:M + S], 0.5)
    for k in (0, 2, 3):
        _outlines(A, D["labels_proj"], P[P.k == k].nuc.values, COLOR_OF_CLASS[k], 0.8)
    cy, cx = zoom.y - D["row_pad"] - M, zoom.x - D["col_pad"] - M
    A.add_patch(Rectangle((cx - HALF_BOX, cy - HALF_BOX), 2 * HALF_BOX, 2 * HALF_BOX, fill=False, ec="white", lw=1.0))
    A.plot([20, 20 + 25 / RES], [455, 455], color="w", lw=2); A.text(20, 445, "25 µm", color="w", fontsize=6)
    roi_badge(A, 0.04, 0.96, roi.roi, roi.region)
    A.set_xlim(0, S); A.set_ylim(S, 0); A.set_xticks([]); A.set_yticks([]); A.set_title("2D (MIP)", fontsize=7, pad=2, color=col)
    # ---- four planes (2 x 2): vCollagen background, 3D skeleton within +-1 plane, nucleus outlines of that plane
    zs = P[P.k >= 2].z.values if (P.k >= 2).sum() >= 4 else P.z.values
    zp = np.unique(np.rint(np.percentile(zs, [10, 37, 63, 90])).astype(int))
    while len(zp) < 4:
        zp = np.unique(np.r_[zp, zp.max() + 2])
    sk3 = D["skel3d_pad"][:, M:M + S, M:M + S]
    for t, z in enumerate(zp[:4]):
        B = fig.add_subplot(sub[t // 2, 1 + t % 2]); iz = z - D["za"]; im = D["vcol"][iz]
        B.imshow(im, cmap="gray", vmin=np.percentile(im, 1), vmax=max(np.percentile(im, 99.8), 1e-3))
        _fibers_2d(B, skeletonize(sk3[max(iz - 1, 0):iz + 2].any(0)), 0.35)
        for k in (0, 2, 3):
            _outlines(B, D["labels_plane"][iz], P[P.k == k].nuc.values, COLOR_OF_CLASS[k], 0.6)
        B.text(0.04, 0.96, f"z {z * DZ:.1f} µm", transform=B.transAxes, fontsize=5.5, color=col, weight="bold", va="top",
               bbox=dict(fc="white", ec="none", pad=0.8))
        B.plot([20, 20 + 25 / RES], [455, 455], color="w", lw=1.5); B.set_xlim(0, S); B.set_ylim(S, 0); B.set_xticks([]); B.set_yticks([])
        for s_ in B.spines.values():
            s_.set_color(col); s_.set_linewidth(1.2)
        if t == 0:
            B.text(1.02, 1.03, "Z planes", transform=B.transAxes, fontsize=7, color=col, ha="center", va="bottom")
    # ---- zoom area: the 3D view fills the cell, the 2D MIP zoom sits on top of its upper-left corner
    box = sub[:, 3].get_position(fig)
    A3 = fig.add_axes([box.x0 + 0.22 * box.width, box.y0, 0.85 * box.width, 0.98 * box.height], projection="3d")
    Z2 = fig.add_axes([box.x0, box.y0 + 0.47 * box.height, 0.40 * box.width, 0.50 * box.height]); Z2.set_zorder(A3.get_zorder() + 1)
    mask = D["labels_pad"] == zoom.nuc; foot = mask.any(0)
    zy, zx = int(round(zoom.y - D["row_pad"])), int(round(zoom.x - D["col_pad"])); ys, xs = slice(zy - HALF_BOX, zy + HALF_BOX), slice(zx - HALF_BOX, zx + HALF_BOX)
    # 2D zoom: vDAPI projection + 2D skeleton + nucleus outline
    V = D["vdapi_iso_mip"][ys, xs]
    Z2.imshow(V, cmap="gray", vmin=np.percentile(V, 1), vmax=np.percentile(V, 99.8), extent=(-0.5, 2 * HALF_BOX - 0.5, 2 * HALF_BOX - 0.5, -0.5))
    _fibers_2d(Z2, D["skel2d_pad"][ys, xs], 1.0)
    outline = [np.c_[c[:, 1] - 1, c[:, 0] - 1] for c in find_contours(np.pad(foot[ys, xs], 1).astype(float), 0.5)]   # -1: undo the padding
    Z2.add_collection(LineCollection(outline, colors=CONTACT_3D, linewidths=1.0))
    Z2.plot([6, 6 + 10 / RES], [2 * HALF_BOX - 8] * 2, color="w", lw=1.5)
    Z2.set_xlim(-0.5, 2 * HALF_BOX - 0.5); Z2.set_ylim(2 * HALF_BOX - 0.5, -0.5); Z2.set_xticks([]); Z2.set_yticks([])
    for s_ in Z2.spines.values():
        s_.set_visible(False)
    Z2.text(0.5, -0.04, "2D MIP", transform=Z2.transAxes, ha="center", va="top", fontsize=7, weight="bold")
    fy, fx = np.argwhere(foot[ys, xs]).mean(0)
    Z2.annotate("contact" if mode == "over2d" else "No contact", xy=(fx + 4, fy - 2), xytext=(1.12, 1.0), textcoords="axes fraction",
                fontsize=7, weight="bold", va="center", annotation_clip=False, arrowprops=dict(arrowstyle="->", lw=0.8, color="k"))
    # 3D zoom: nucleus as stacked outline rings, 3D skeleton branches in the box, line = shortest nucleus-fiber distance
    margin = 10; vb = D["skel3d_pad"][:, zy - HALF_BOX - margin:zy + HALF_BOX + margin, zx - HALF_BOX - margin:zx + HALF_BOX + margin]
    segs = []
    for c in skeleton_paths(vb):
        p = np.c_[(c[:, 2] - margin) * RES, (c[:, 1] - margin) * RES, (c[:, 0] + D["za"]) * DZ]
        if len(p) > 1:
            segs.append(np.stack([p[:-1], p[1:]], 1))
    segs = np.concatenate(segs) if segs else np.zeros((0, 2, 3))
    segs = segs[((segs[:, :, 0] >= 0) & (segs[:, :, 0] <= ZOOM_BOX_UM) & (segs[:, :, 1] >= 0) & (segs[:, :, 1] <= ZOOM_BOX_UM)).all(1)]
    rings = []
    for u in np.nonzero(mask.any((1, 2)))[0][::2]:
        for c in find_contours(np.pad(mask[u][ys, xs], 1).astype(float), 0.5):
            rings.append(np.c_[(c[:, 1] - 1) * RES, (c[:, 0] - 1) * RES, np.full(len(c), D["za"] * DZ + u * RES)])
    A3.add_collection3d(Line3DCollection(rings, colors=CONTACT_3D, linewidths=0.6, alpha=0.9))
    A3.add_collection3d(Line3DCollection(segs, colors=FIBER, linewidths=0.9))
    a_, b_, gap, _ = _nearest_surface_fiber_pair(D, mask); ox, oy = (zx - HALF_BOX) * RES, (zy - HALF_BOX) * RES
    A3.plot([a_[2] - ox, b_[2] - ox], [a_[1] - oy, b_[1] - oy], [a_[0], b_[0]], color="k", lw=1.0)
    zl = (min(zoom.zmin_um, zoom.fiber_z_um) - 7, max(zoom.zmax_um, zoom.fiber_z_um) + 7)
    A3.set_xlim(0, ZOOM_BOX_UM); A3.set_ylim(ZOOM_BOX_UM, 0); A3.set_zlim(*zl); A3.view_init(18, -55)       # depth increases upwards
    A3.set_box_aspect((1, 1, (zl[1] - zl[0]) / ZOOM_BOX_UM)); A3.tick_params(labelsize=6, pad=-2)
    A3.set_xticks([0, 15, 30]); A3.set_yticks([0, 15, 30]); A3.zaxis.set_major_locator(plt.MaxNLocator(3))
    A3.set_xlabel("x (µm)", fontsize=7, labelpad=-6); A3.set_ylabel("y (µm)", fontsize=7, labelpad=-6)
    if mode == "over2d":
        mid = (a_ + b_) / 2
        A3.text(mid[2] - ox - 6, mid[1] - oy, mid[0], "d>2µm", fontsize=6.5, zdir=None, ha="right")
        A3.text2D(0.55, 0.16, "No contact\n3D", transform=A3.transAxes, ha="center", fontsize=7, weight="bold")
    else:
        A3.text2D(0.72, 0.80, "3D", transform=A3.transAxes, ha="center", fontsize=7, weight="bold")
        A3.text2D(0.30, 0.40, "contact\n3D", transform=A3.transAxes, ha="center", fontsize=7, weight="bold")
    return dict(roi=int(roi.roi), nucleus=int(zoom.nuc), mode=mode, cls=zoom.cls, d2_um=float(zoom.d2), d3_um=float(zoom.d3), gap_drawn_um=gap,
                planes=[int(z) for z in zp[:4]], cd45_touching_2d=int((P.d2 <= CONTACT_DISTANCE_UM).sum()),
                cd45_touching_3d=int((P.d3 <= CONTACT_DISTANCE_UM).sum()), cd45_total=len(P))


def legend_handles():
    from matplotlib.patches import Patch
    return ([Patch(facecolor="none", edgecolor=c, lw=1.2) for c in (CONTACT_3D, CONTACT_2D_ONLY, NO_CONTACT)] + [plt.Line2D([], [], color=FIBER, lw=1.2)],
            ["contact in 3D", "contact in 2D only (false)", "no contact", "collagen (CT-FIRE skeleton)"])
