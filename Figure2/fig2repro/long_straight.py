"""Long straight fiber fraction (fLS) per 500 um block x region, tumor vs non-tumor cores (Fig. 2g).

Why this readout: the straightness S = d / L of single branches piles up near 0.9 in both regions, because most branches are short
and nearly straight; tumor and non-tumor differ in how much of the fiber length sits in LONG, STRAIGHT branches.

Definition (same labelled branches as straightness.py: stitched graph, L >= 3 um, region from the 50 um window of the end-node midpoint):
    unit  = one 500 um bootstrap block x one region (a block can hold a tumor part and a non-tumor part); units with < 30 branches dropped
    fLS   = (total length of branches with L >= 20 um and S >= 0.90) / (total length of all branches >= 3 um) in the unit
    Sw    = sum(d) / sum(L) in the unit (length-weighted straightness, reported as a secondary readout)
Tumor vs non-tumor: Cliff's delta between the units; 95% CI from a block bootstrap (blocks resampled with replacement, both region
parts of a block kept together, 2,000 draws, a draw is used only if it holds >= 5 tumor and >= 5 non-tumor units). The random generator
is reset to seed 0 for each dimension and used first for fLS, then for Sw.
"""
import numpy as np
import pandas as pd

from .statistics import cliffs_delta

LONG_BRANCH_MIN_UM = 20.0        # a "long" branch
STRAIGHT_MIN_S = 0.90            # a "straight" branch
MIN_BRANCHES_PER_UNIT = 30       # block x region units with fewer branches are dropped
N_BOOTSTRAP = 2000
MIN_UNITS_PER_REGION = 5         # bootstrap draws with fewer units in a region are skipped


def block_units(s: pd.DataFrame, lmin: float = LONG_BRANCH_MIN_UM, smin: float = STRAIGHT_MIN_S) -> pd.DataFrame:
    """One row per (500 um block, region) with n branches, total length, fLS and Sw. `s`: labelled branches (L, S, blk, region, field)."""
    s = s.assign(long_straight_len=np.where((s.L >= lmin) & (s.S >= smin), s.L, 0.0), d=s.S * s.L)
    u = (s.groupby(["blk", "region"])
          .agg(n=("L", "size"), L=("L", "sum"), d=("d", "sum"), long_straight_len=("long_straight_len", "sum"),
               y_um=("y_um", "mean"), x_um=("x_um", "mean"), field=("field", lambda v: v.mode().iat[0]))
          .reset_index())
    u = u[u.n >= MIN_BRANCHES_PER_UNIT].reset_index(drop=True)
    u["fLS"] = u.long_straight_len / u.L
    u["Sw"] = u.d / u.L
    return u


def _delta(u: pd.DataFrame, col: str) -> float:
    return cliffs_delta(u[u.region == "tumor"][col].values, u[u.region == "non-tumor"][col].values)


def unit_bootstrap(u: pd.DataFrame, col: str, rng: np.random.Generator, n_draws: int = N_BOOTSTRAP) -> np.ndarray:
    """Cliff's delta of `col` for each bootstrap draw of whole 500 um blocks (both region parts of a block travel together)."""
    blocks = u.blk.unique(); rows_of = {b: u.index[u.blk == b].values for b in blocks}; out = []
    for _ in range(n_draws):
        uu = u.loc[np.concatenate([rows_of[b] for b in rng.choice(blocks, len(blocks))])]
        if (uu.region == "tumor").sum() >= MIN_UNITS_PER_REGION and (uu.region == "non-tumor").sum() >= MIN_UNITS_PER_REGION:
            out.append(_delta(uu, col))
    return np.array(out)


def long_straight_statistics(labelled: dict, seed: int = 0):
    """labelled: {'2d': DataFrame, '3d': DataFrame} from straightness_statistics. Returns (stats table, {dim: unit table})."""
    rows, units = [], {}
    for dim in ("2d", "3d"):
        u = block_units(labelled[dim]); units[dim] = u
        rng = np.random.default_rng(seed)
        for col in ("fLS", "Sw"):
            boot = unit_bootstrap(u, col, rng); lo, hi = np.percentile(boot, [2.5, 97.5])
            t, n = u[u.region == "tumor"][col].values, u[u.region == "non-tumor"][col].values
            rows.append(dict(dim=dim, metric=col, Lmin_um=LONG_BRANCH_MIN_UM, Smin=STRAIGHT_MIN_S, n_tumor_units=len(t), n_nontumor_units=len(n),
                             median_tumor=float(np.median(t)), median_nontumor=float(np.median(n)), delta=_delta(u, col), ci_lo=lo, ci_hi=hi,
                             n_boot_used=len(boot)))
    return pd.DataFrame(rows), units
