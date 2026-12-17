"""From traced fibers to branch graphs.

2D graph: kept CT-FIRE fibers are drawn as 1 px polylines and skeletonized, so crossing fibers become junctions.
3D graph: the fibers of every plane are drawn at the plane's depth; a 3 x 3 x 3 dilation joins copies of one fiber in neighbouring planes
          (1 plane / 1 px apart), then the stack is thinned in 3D (skimage `skeletonize`, Lee et al. 1994) in 1024 px blocks.
Both skeletons are converted to branch tables with skan: a branch runs between two junctions or end points.

Per branch:  L  = length along the skeleton (um); in 3D the depth is first smoothed along the branch (Gaussian, sigma 3 um of xy arc length)
                  because depth is quantised to 1.19 um planes while xy steps are 0.31 um (the unsmoothed staircase length is L_raw);
             S  = straightness = end-to-end distance / L (<= 1);
             net_path_um = longest path of the connected network the branch belongs to (double-sweep Dijkstra on branch lengths).
"""
import networkx as nx
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter1d
from skan import Skeleton, summarize
from skimage.draw import line
from skimage.morphology import skeletonize

from .config import BIN_PIXEL_UM, FL_PLANE_UM, DEPTH_SMOOTHING_UM


def draw_polylines(canvas: np.ndarray, polylines) -> None:
    """Draw polylines ((n, 2) arrays of row, col) as 1 px lines into a 2D boolean canvas (points clipped to the canvas)."""
    h, w = canvas.shape
    for p in polylines:
        q = np.clip(np.rint(p).astype(int), 0, [h - 1, w - 1])
        for (r0, c0), (r1, c1) in zip(q[:-1], q[1:]):
            rr, cc = line(r0, c0, r1, c1); canvas[rr, cc] = True


def draw_polylines_cropped(canvas: np.ndarray, polylines, row0: int, col0: int) -> None:
    """Draw polylines given in field px into a crop whose origin is (row0, col0); segments outside the crop are dropped pixel-wise."""
    h, w = canvas.shape
    for p in polylines:
        q = np.rint(p).astype(int) - [row0, col0]
        for (r0, c0), (r1, c1) in zip(q[:-1], q[1:]):
            rr, cc = line(r0, c0, r1, c1); ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w); canvas[rr[ok], cc[ok]] = True


def longest_network_path(src, dst, weights) -> float:
    """Longest shortest-path of a tree-like network: Dijkstra from any node to the farthest node u, then from u (double sweep)."""
    g = nx.Graph(); g.add_weighted_edges_from(zip(src, dst, weights))
    if g.number_of_nodes() <= 2:
        return float(np.sum(weights))
    start = next(iter(g.nodes))
    d1 = nx.single_source_dijkstra_path_length(g, start); far = max(d1, key=d1.get)
    return max(nx.single_source_dijkstra_path_length(g, far).values())


def branch_table(skeleton: np.ndarray, is_3d: bool) -> tuple[pd.DataFrame, Skeleton]:
    """skan branch table of a 2D (rows, cols) or 3D (planes, rows, cols) skeleton with length L, L_raw, straightness S,
    end-to-end distance `euclid`, end-node midpoint (pixel units: mid_row, mid_col and, in 3D, mid_plane) and the network longest path.
    Also returns the skan Skeleton (for drawing the branch paths)."""
    spacing = np.array([FL_PLANE_UM, BIN_PIXEL_UM, BIN_PIXEL_UM]) if is_3d else np.array([BIN_PIXEL_UM, BIN_PIXEL_UM])
    sk = Skeleton(skeleton, spacing=tuple(spacing))
    summary = summarize(sk, separator="_")
    n = len(summary); L, L_raw, S = np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        path_um = sk.path_coordinates(i) * spacing
        L_raw[i] = np.linalg.norm(np.diff(path_um, axis=0), axis=1).sum()
        if is_3d and len(path_um) > 2:                     # smooth depth along the branch: sigma = 3 um of xy arc length
            xy_arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path_um[:, 1:], axis=0), axis=1))]
            step = max(xy_arc[-1] / (len(path_um) - 1), 1e-6)
            path_um = path_um.copy(); path_um[:, 0] = gaussian_filter1d(path_um[:, 0], DEPTH_SMOOTHING_UM / step, mode="nearest")
        L[i] = max(np.linalg.norm(np.diff(path_um, axis=0), axis=1).sum(), 1e-6)
        S[i] = min(np.linalg.norm(path_um[-1] - path_um[0]) / L[i], 1.0)
    k = 1 if is_3d else 0                                  # index of the row axis in skan's coordinate columns
    table = pd.DataFrame(dict(skeleton_id=summary.skeleton_id.values, node_src=summary.node_id_src.values, node_dst=summary.node_id_dst.values,
                              branch_type=summary.branch_type.values, L=L, L_raw=L_raw, S=S, euclid=S * L,
                              mid_row=(summary[f"image_coord_src_{k}"].values + summary[f"image_coord_dst_{k}"].values) / 2,
                              mid_col=(summary[f"image_coord_src_{k + 1}"].values + summary[f"image_coord_dst_{k + 1}"].values) / 2))
    if is_3d:
        table["mid_plane"] = (summary.image_coord_src_0.values + summary.image_coord_dst_0.values) / 2
    network_path = {sid: longest_network_path(g.node_src.values, g.node_dst.values, g.L.values) for sid, g in table.groupby("skeleton_id")}
    table["net_path_um"] = table.skeleton_id.map(network_path)
    return table, sk


def thin_stack_3d(stack: np.ndarray, block: int = 1024, overlap: int = 48) -> np.ndarray:
    """3 x 3 x 3 dilation of a (planes, rows, cols) fiber stack followed by 3D thinning, done in xy blocks with an overlap
    (only the block core is kept) to bound memory. Returns the thinned boolean stack."""
    dilated = ndi.binary_dilation(stack, structure=np.ones((3, 3, 3), bool))
    thinned = np.zeros_like(dilated)
    h, w = stack.shape[1:]
    for y in range(0, h, block):
        for x in range(0, w, block):
            ys, xs, ye, xe = max(y - overlap, 0), max(x - overlap, 0), min(y + block + overlap, h), min(x + block + overlap, w)
            blk = dilated[:, ys:ye, xs:xe]
            if blk.any():
                thinned[:, y:min(y + block, h), x:min(x + block, w)] = skeletonize(blk)[:, y - ys:y - ys + min(block, h - y), x - xs:x - xs + min(block, w - x)]
    return thinned


def skeleton_paths(skeleton: np.ndarray) -> list:
    """Pixel paths of every skan branch of a skeleton (for drawing fibers as lines)."""
    if skeleton.sum() < 2:
        return []
    sk = Skeleton(skeleton)
    return [sk.path_coordinates(k) for k in range(sk.n_paths)]
