"""3D branch length by depth and by length cutoff, tumor vs non-tumor cores (Extended Data Fig. 2-b, panels c and d).

Branches = the stitched 3D graph (stitched_graph.py), L >= 3 um, labelled tumor / non-tumor by the 50 um region window that holds the
end-node midpoint (the same labelled branches as Fig. 2g). The whole tissue is used; there is no split by field or ROI.

Panel c, mean branch length by depth.
    Branches are NOT cut at plane boundaries. A 3D branch is counted at every global depth plane that its skeleton path touches
    (from the shallowest to the deepest voxel of the path), always with its full length L. Bar = mean L of the branches with
    L >= 7 um that are present at that depth. Error bars: 95% CI from a 500 um block bootstrap (300 draws, seed 0): blocks are drawn
    with replacement, and a branch gets the number of times its block was drawn as its weight.
Panel d, where do the two length distributions separate?
    gap(c) = % of tumor branches with L >= c  minus  % of non-tumor branches with L >= c, for c = 3, 3.5, ..., 30 um (each branch counted
    once). The maximum of gap(c) is the Kolmogorov-Smirnov distance between the two length distributions, and its location is the length
    that separates them best (7 um; this is why panel c uses L >= 7 um). 95% CI from a 500 um block bootstrap (200 draws, seed 0, the same
    draws for every cutoff).

Depth = global plane of the stitched volume (field z offsets and the 13 um tilt are part of it), not depth below the tissue surface.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BIN_PIXEL_UM as RES, FL_PLANE_UM as DZ

DEPTH_MIN_LENGTH_UM = 7.0            # panel c: branches >= this length (the best-separating cutoff of panel d)
DEPTH_BOOTSTRAP = 300
DEPTH_SHOWN_UM = (35.0, 60.0)        # depth range drawn in panel c (planes with many branches in both regions)
CUTOFFS_UM = np.arange(3, 30.01, 0.5)
CUTOFF_BOOTSTRAP = 200


def branch_depth_ranges(stitched_dir: Path) -> pd.DataFrame:
    """Shallowest and deepest depth (um) of every branch of branches_3d.parquet (same row order), from the skeleton voxels of its path.

    The stitched 3D skeleton is rebuilt from skeleton3d_stitched.npz exactly as in stitched_graph.py, so skan gives the same branches in the
    same order; the order is checked through the unsmoothed length L_raw. Cached as branch_zrange.parquet (~10 min, ~15 GB RAM once).
    """
    from skan import Skeleton
    stitched_dir = Path(stitched_dir); cache = stitched_dir / "branch_zrange.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    v = np.load(stitched_dir / "skeleton3d_stitched.npz"); g0 = int(v["first_global_plane"])
    summary = json.loads((stitched_dir / "summary.json").read_text()); H, W = summary["canvas_px"]
    nz = summary["planes"][1] - summary["planes"][0] + 1
    volume = np.zeros((nz + 2, H, W), bool); volume[v["z"], v["y"], v["x"]] = True; del v      # same volume as stitched_graph.py
    sk = Skeleton(volume, spacing=(DZ, RES, RES)); del volume
    paths = sk.paths.tocsr(); starts, ends = paths.indptr[:-1], paths.indptr[1:]
    plane = sk.coordinates[paths.indices, 0]
    zmin, zmax = np.minimum.reduceat(plane, starts), np.maximum.reduceat(plane, starts)
    xyz_um = sk.coordinates[paths.indices] * [DZ, RES, RES]
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xyz_um, axis=0), axis=1))]
    L_raw = cum[ends - 1] - cum[starts]                                                            # path length inside each branch
    z0 = g0 - 1                                                                                    # volume plane 0 = global plane g0 - 1
    out = pd.DataFrame(dict(zmin_um=(z0 + zmin) * DZ, zmax_um=(z0 + zmax) * DZ, L_raw_check=L_raw))
    ref = pd.read_parquet(stitched_dir / "branches_3d.parquet", columns=["L_raw"])
    assert len(ref) == len(out) and np.abs(ref.L_raw.values - L_raw).max() < 1e-4, "branch order differs from branches_3d.parquet"
    out.to_parquet(cache)
    return out


def _regions_and_blocks(b: pd.DataFrame):
    """Lengths, tumor mask, block index (0..n-1, in order of first appearance) and number of blocks."""
    blk = pd.factorize(b.blk)[0]
    return b.L.values, (b.region == "tumor").values, blk, int(blk.max()) + 1


def mean_length_by_depth(labelled_3d: pd.DataFrame, depth_ranges: pd.DataFrame, lmin: float = DEPTH_MIN_LENGTH_UM,
                         n_boot: int = DEPTH_BOOTSTRAP, seed: int = 0) -> pd.DataFrame:
    """Panel c table: per region and depth plane, number of branches present, mean L and its 95% block-bootstrap CI.
    `labelled_3d`: labelled 3D branches (index = row of branches_3d.parquet); `depth_ranges`: branch_depth_ranges()."""
    b = labelled_3d.join(depth_ranges[["zmin_um", "zmax_um"]])
    b = b[(b.L >= lmin) & b.region.isin(["tumor", "non-tumor"])].reset_index(drop=True)
    depths = np.round(np.arange(b.zmin_um.min(), b.zmax_um.max() + DZ / 2, DZ), 4)
    first = np.rint((b.zmin_um.values - depths[0]) / DZ).astype(int); last = np.rint((b.zmax_um.values - depths[0]) / DZ).astype(int)
    branch_of_pair = np.repeat(np.arange(len(b)), last - first + 1)                       # one (branch, depth) pair per plane it touches
    depth_of_pair = np.concatenate([np.arange(a, e + 1) for a, e in zip(first, last)])
    L, tumor, blk, n_blk = _regions_and_blocks(b); n_depth = len(depths)

    def per_depth(weight):
        out = {}
        for region, mask in (("tumor", tumor), ("non-tumor", ~tumor)):
            w = (weight * mask)[branch_of_pair]
            n = np.bincount(depth_of_pair, w, n_depth); s = np.bincount(depth_of_pair, w * L[branch_of_pair], n_depth)
            out[region] = (n, np.divide(s, n, out=np.full(n_depth, np.nan), where=n > 0))
        return out

    observed = per_depth(np.ones(len(b))); rng = np.random.default_rng(seed); boot = {r: [] for r in observed}
    for _ in range(n_boot):
        times_drawn = np.bincount(rng.integers(0, n_blk, n_blk), minlength=n_blk)   # block multiplicity of this bootstrap draw
        o = per_depth(times_drawn[blk].astype(float))
        for r in boot:
            boot[r].append(o[r][1])
    rows = []
    for r in observed:
        lo, hi = np.nanpercentile(np.array(boot[r]), [2.5, 97.5], axis=0)
        for k in range(n_depth):
            rows.append(dict(region=r, depth_um=depths[k], n_branches=int(observed[r][0][k]), mean_L_um=observed[r][1][k], ci_lo=lo[k], ci_hi=hi[k]))
    return pd.DataFrame(rows)


def length_cutoff_gap(labelled_3d: pd.DataFrame, cutoffs=CUTOFFS_UM, n_boot: int = CUTOFF_BOOTSTRAP, seed: int = 0):
    """Panel d table: gap(c) in percentage points with its 95% block-bootstrap CI, and a summary of the best cutoff (argmax of gap)."""
    b = labelled_3d[(labelled_3d.L >= 3) & labelled_3d.region.isin(["tumor", "non-tumor"])].reset_index(drop=True)
    L, tumor, blk, n_blk = _regions_and_blocks(b)
    rows_of_block = [np.flatnonzero(blk == k) for k in range(n_blk)]; rng = np.random.default_rng(seed)
    draws = [np.concatenate([rows_of_block[k] for k in rng.integers(0, n_blk, n_blk)]) for _ in range(n_boot)]   # same draws for every c
    gap = lambda ii, c: 100 * ((L[ii][tumor[ii]] >= c).mean() - (L[ii][~tumor[ii]] >= c).mean())
    rows, boot = [], []
    everything = np.arange(len(b))
    for c in cutoffs:
        g = [gap(ii, c) for ii in draws]; boot.append(g); lo, hi = np.percentile(g, [2.5, 97.5])
        rows.append(dict(cutoff_um=float(c), gap_pct=gap(everything, c), gap_lo=lo, gap_hi=hi,
                         pct_tumor=100 * (L[tumor] >= c).mean(), pct_nontumor=100 * (L[~tumor] >= c).mean(),
                         n_tumor=int((L[tumor] >= c).sum()), n_nontumor=int((L[~tumor] >= c).sum())))
    table = pd.DataFrame(rows); best = table.loc[table.gap_pct.idxmax()]
    argmax_boot = np.asarray(cutoffs)[np.argmax(np.array(boot), axis=0)]
    summary = dict(best_cutoff_um=float(best.cutoff_um), gap_pct=float(best.gap_pct), gap_ci=[float(best.gap_lo), float(best.gap_hi)],
                   pct_tumor=float(best.pct_tumor), pct_nontumor=float(best.pct_nontumor),
                   argmax_bootstrap_95=[float(x) for x in np.percentile(argmax_boot, [2.5, 97.5])],
                   n_tumor=int(tumor.sum()), n_nontumor=int((~tumor).sum()))
    return table, summary
