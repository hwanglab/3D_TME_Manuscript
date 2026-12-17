"""CD45+ nucleus - collagen contact in 2D and 3D for the eight ROIs (Fig. 2e and Fig. 2g, right).

ROI geometry (0.313 um grid of the field): the ROI window (window_row, window_col) is the centre of a 150 um crop (480 px); nuclei are
segmented in the crop plus a 20 um margin (608 px), over the FL planes za..zb = collagen depth range of the field (z extent of the field's
3D CT-FIRE skeleton, zc0..zc1) +- 4 planes.

Per nucleus (u-Segment3D labels on the isotropic 0.313 um grid):
  kept       volume 30-1,500 um3, centroid inside the 150 um crop and within zc0..zc1;
  CD45+      90th percentile of the TRITC projection (planes za..zb, Gaussian sigma 1 px) in a 1.6 um ring around the nucleus' xy footprint
             >= the lower bound of the field's TRITC display range (data/display_ranges/TRITC_threshold.txt). CD45 is a punctate membrane
             signal around the nucleus, so a high percentile of the ring is used;
  d3         shortest 3D distance (um) from the nucleus surface voxels to the 3D CT-FIRE skeleton (voxel centres at plane x 1.1875 um);
  d2         shortest xy distance from the nucleus footprint to the 2D (projection) CT-FIRE skeleton;
  d2p        the same to the xy projection of the 3D skeleton (control: separates the projection effect from the different CT-FIRE input).
Contact = distance <= 2 um (the skeleton is the fiber centre line); a false 2D contact is a 2D contact without a 3D contact.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .config import (BIN_PIXEL_UM, CD45_RING_UM, CTFIRE_TILE_MARGIN_PX, CONTACT_DISTANCE_UM, FL_PLANE_UM, ROI_CROP_PX, ROI_MARGIN_PX, WINDOW_PX)
from .ctfire import ctfire_output_file, read_tile_fibers
from .fiber_graph import draw_polylines_cropped
from .field_skeleton3d import load_field_skeleton3d
from .tcf_io import read_fl_planes

PADDED_PX = ROI_CROP_PX + 2 * ROI_MARGIN_PX          # 608 px


def roi_geometry(window_row: int, window_col: int) -> dict:
    """Crop origin (row0, col0) of the 150 um crop and origin (row_pad, col_pad) of the crop + 20 um margin, on the field's grid."""
    row0 = int(window_row) * WINDOW_PX + WINDOW_PX // 2 - ROI_CROP_PX // 2
    col0 = int(window_col) * WINDOW_PX + WINDOW_PX // 2 - ROI_CROP_PX // 2
    return dict(row0=row0, col0=col0, row_pad=row0 - ROI_MARGIN_PX, col_pad=col0 - ROI_MARGIN_PX)


def collagen_depth_range(skeleton_dir: Path, field: str) -> dict:
    """zc0..zc1 = depth range of the field's 3D skeleton; za..zb = that range +- 4 planes (clipped to the 77 FL planes)."""
    z, _, _ = load_field_skeleton3d(skeleton_dir, field)
    zc0, zc1 = int(z.min()), int(z.max())
    return dict(zc0=zc0, zc1=zc1, za=max(zc0 - 4, 0), zb=min(zc1 + 4, 76))


def projection_skeleton(mip_tiles: pd.DataFrame, mip_root: Path, field: str, row0: int, col0: int, size: int) -> np.ndarray:
    """2D CT-FIRE skeleton of a crop: kept projection fibers of every tile touching the crop, drawn as 1 px lines, skeletonized."""
    t = mip_tiles[(mip_tiles.field == field) & (mip_tiles.off_y < row0 + size) & (mip_tiles.core_y1 + CTFIRE_TILE_MARGIN_PX > row0)
                  & (mip_tiles.off_x < col0 + size) & (mip_tiles.core_x1 + CTFIRE_TILE_MARGIN_PX > col0)]
    canvas = np.zeros((size, size), bool)
    for tile in t.itertuples():
        draw_polylines_cropped(canvas, [p for p, _ in read_tile_fibers(ctfire_output_file(mip_root, tile), tile)], row0, col0)
    return skeletonize(canvas)


def measure_roi(roi: pd.Series, labels: np.ndarray, za: int, zb: int, zc0: int, zc1: int, tcf_path: str, tritc_threshold: float,
                skeleton_dir: Path, mip_tiles: pd.DataFrame, mip_root: Path) -> pd.DataFrame:
    """One row per kept nucleus of the ROI (labels: isotropic label volume of the padded crop, z from FL plane za)."""
    g = roi_geometry(roi.window_row, roi.window_col); rp, cp, N, M, S = g["row_pad"], g["col_pad"], PADDED_PX, ROI_MARGIN_PX, ROI_CROP_PX
    iso = BIN_PIXEL_UM; voxel_um3 = iso ** 3
    # 3D skeleton points of the padded crop (all depths), in um
    z, y, x = load_field_skeleton3d(skeleton_dir, roi.field)
    m = (y >= rp) & (y < rp + N) & (x >= cp) & (x < cp + N); z, y, x = z[m], y[m], x[m]
    tree = cKDTree(np.c_[z * FL_PLANE_UM, y * BIN_PIXEL_UM, x * BIN_PIXEL_UM])
    # 2D skeletons: projection CT-FIRE, and the xy projection of the 3D skeleton; distance maps in um
    skel2d = projection_skeleton(mip_tiles, mip_root, roi.field, rp, cp, N)
    skel2d_proj = np.zeros((N, N), bool); skel2d_proj[y - rp, x - cp] = True
    dist2d = ndi.distance_transform_edt(~skel2d, sampling=BIN_PIXEL_UM); dist2d_proj = ndi.distance_transform_edt(~skel2d_proj, sampling=BIN_PIXEL_UM)
    tritc_mip = ndi.gaussian_filter(read_fl_planes(tcf_path, "tritc", za, zb, rp, cp, N).max(0), 1)
    ring_disk = np.hypot(*np.mgrid[-5:6, -5:6]) * BIN_PIXEL_UM <= CD45_RING_UM
    centroids = ndi.center_of_mass(labels > 0, labels, range(1, labels.max() + 1)); rows = []
    for k, sl in enumerate(ndi.find_objects(labels), 1):
        if sl is None:
            continue
        volume = (labels[sl] == k).sum() * voxel_um3
        if not 30 <= volume <= 1500:
            continue
        cz, cy, cx = centroids[k - 1]; z_fl = za + cz * iso / FL_PLANE_UM
        if not (M <= cy < M + S and M <= cx < M + S and zc0 <= z_fl <= zc1):
            continue
        box = (sl[0], slice(max(sl[1].start - 8, 0), sl[1].stop + 8), slice(max(sl[2].start - 8, 0), sl[2].stop + 8))
        mask = labels[box] == k; footprint = mask.any(0)
        ring = ndi.binary_dilation(footprint, ring_disk) & ~footprint
        ring_p90 = float(np.percentile(tritc_mip[box[1:]][ring], 90)) if ring.any() else 0.0
        surface = mask & ~ndi.binary_erosion(mask); uu, vv, ww = np.nonzero(surface)
        pts = np.c_[za * FL_PLANE_UM + (uu + box[0].start) * iso, (vv + box[1].start + rp) * BIN_PIXEL_UM, (ww + box[2].start + cp) * BIN_PIXEL_UM]
        d3 = float(tree.query(pts)[0].min()) if len(z) else np.inf
        z_um = za * FL_PLANE_UM + (np.nonzero(mask.any((1, 2)))[0] + box[0].start) * iso
        rows.append(dict(roi=roi.roi, region=roi.region, field=roi.field, nuc=k, z=z_fl, y=cy + rp, x=cx + cp, vol_um3=float(volume),
                         zmin_um=float(z_um.min()), zmax_um=float(z_um.max()), ring_tritc_p90=ring_p90, cd45=ring_p90 >= tritc_threshold,
                         d3_um=d3, d2_um=float(dist2d[box[1:]][footprint].min()), d2p_um=float(dist2d_proj[box[1:]][footprint].min())))
    return pd.DataFrame(rows)


def contact_table(nuclei: pd.DataFrame) -> pd.DataFrame:
    """Per ROI (Fig. 2g right): number of CD45+ nuclei and the % of them within 2 um of the 2D and of the 3D skeleton."""
    def one(g):
        pos = g[g.cd45]
        return pd.Series(dict(n_cd45=int(len(pos)),
                              contact2d=100 * (pos.d2_um <= CONTACT_DISTANCE_UM).mean() if len(pos) else np.nan,
                              contact3d=100 * (pos.d3_um <= CONTACT_DISTANCE_UM).mean() if len(pos) else np.nan))
    return nuclei.groupby(["roi", "region", "field"]).apply(one).reset_index()


def summary_2um(nuclei: pd.DataFrame) -> pd.DataFrame:
    """Pooled contact numbers quoted in the Results (all nuclei and CD45+ nuclei)."""
    out = []
    for name, g in (("all nuclei", nuclei), ("CD45+", nuclei[nuclei.cd45])):
        c2, c2p, c3 = g.d2_um <= 2, g.d2p_um <= 2, g.d3_um <= 2
        out.append(dict(cells=name, n=len(g), contact2D=100 * c2.mean(), contact2Dp=100 * c2p.mean(), contact3D=100 * c3.mean(),
                        n_contact2D=int(c2.sum()), n_false2D=int((c2 & ~c3).sum()), false2D=100 * (c2 & ~c3).sum() / max(c2.sum(), 1),
                        false2Dp=100 * (c2p & ~c3).sum() / max(c2p.sum(), 1), d3_of_false2D_median=float(g[c2 & ~c3].d3_um.median())))
    return pd.DataFrame(out)
