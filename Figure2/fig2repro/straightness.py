"""Window-free branch straightness, tumor vs non-tumor cores (Fig. 2g, left).

Unit = branch of the stitched graph with L >= 3 um, labelled by the 50 um region window holding its end-node midpoint.
Per dimension (2D, 3D): medians, length-weighted pooled straightness (sum d / sum L), Cliff's delta with a 500 um block bootstrap
(500 draws, one generator seeded 0 for the whole analysis, used in the order 2D branch, 2D network, 3D branch, 3D network).
Second unit: connected network = sum d / sum L over its labelled branches, assigned to the region holding most of its length.
Per-field medians are the dots of the figure (fields with >= 20 branches).
"""
import numpy as np
import pandas as pd

from .config import BRANCH_MIN_LENGTH_UM
from .regions import label_branches
from .statistics import block_bootstrap_ci, cliffs_delta


def straightness_statistics(branches: dict, windows: pd.DataFrame, seed: int = 0):
    """branches: {'2d': DataFrame, '3d': DataFrame} from stitched_graph. Returns (stats table, per-field medians, labelled branches by dim)."""
    rng = np.random.default_rng(seed); rows, per_field, labelled = [], [], {}
    for dim in ("2d", "3d"):
        b = label_branches(branches[dim], windows); b = b[b.L >= BRANCH_MIN_LENGTH_UM]
        s = b[b.region.isin(["tumor", "non-tumor"])].copy(); labelled[dim] = s
        a_, b_ = s[s.region == "tumor"].S.values, s[s.region == "non-tumor"].S.values
        delta = cliffs_delta(a_, b_); ci = block_bootstrap_ci(s, "S", rng)
        pooled = s.groupby("region").apply(lambda g: g.euclid.sum() / g.L.sum())
        # network level: one value per connected network, region = the region holding most of its branch length
        net = s.groupby(["skeleton_id", "region"]).agg(e=("euclid", "sum"), L=("L", "sum"), y=("y_um", "mean"), x=("x_um", "mean")).reset_index()
        net = net.sort_values("L").drop_duplicates("skeleton_id", keep="last"); net["S"] = net.e / net.L
        net["blk"] = (net.y // 500).astype(int).astype(str) + "_" + (net.x // 500).astype(int).astype(str)
        na, nb = net[net.region == "tumor"].S.values, net[net.region == "non-tumor"].S.values
        delta_n = cliffs_delta(na, nb); ci_n = block_bootstrap_ci(net, "S", rng)
        rows.append(dict(dim=dim, unit="branch", n_tumor=len(a_), n_nontumor=len(b_), med_tumor=np.median(a_), med_nontumor=np.median(b_),
                         pooled_tumor=pooled["tumor"], pooled_nontumor=pooled["non-tumor"], delta=delta, ci_lo=ci[0], ci_hi=ci[1], blocks=s.blk.nunique()))
        rows.append(dict(dim=dim, unit="network", n_tumor=len(na), n_nontumor=len(nb), med_tumor=np.median(na), med_nontumor=np.median(nb),
                         delta=delta_n, ci_lo=ci_n[0], ci_hi=ci_n[1], blocks=net.blk.nunique()))
        for (field, region), q in s.groupby(["field", "region"]):
            per_field.append(dict(dim=dim, field=field, region=region, n=len(q), median=q.S.median(), pooled=q.euclid.sum() / q.L.sum()))
    return pd.DataFrame(rows), pd.DataFrame(per_field), labelled
