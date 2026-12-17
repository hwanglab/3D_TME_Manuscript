"""Effect size and confidence interval used for every tumor vs non-tumor comparison.

Cliff's delta = P(a > b) - P(a < b) for a random tumor value a and non-tumor value b (ties count one half), computed from ranks.
Spatial block bootstrap (Kunsch 1989): neighbouring branches are not independent, so the tissue is cut into 500 um x 500 um blocks and
whole blocks are resampled with replacement (500 draws); the 2.5 and 97.5 percentiles of delta form the 95% CI.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def cliffs_delta(a, b) -> float:
    r = rankdata(np.r_[a, b])
    u = r[:len(a)].sum() - len(a) * (len(a) + 1) / 2                          # Mann-Whitney U of a
    return 2 * u / (len(a) * len(b)) - 1


def block_bootstrap_ci(table: pd.DataFrame, value_col: str, rng: np.random.Generator, n_draws: int = 500) -> np.ndarray:
    """95% CI of Cliff's delta (tumor vs non-tumor) by resampling the 500 um blocks of table['blk']; table['region'] in {'tumor', 'non-tumor'}."""
    blocks = table.blk.unique()
    rows_of = {q: np.flatnonzero(table.blk.values == q) for q in blocks}
    values, is_tumor = table[value_col].values, (table.region == "tumor").values
    deltas = []
    for _ in range(n_draws):
        idx = np.concatenate([rows_of[q] for q in rng.choice(blocks, len(blocks))])
        a, b = values[idx][is_tumor[idx]], values[idx][~is_tumor[idx]]
        if len(a) > 20 and len(b) > 20:
            deltas.append(cliffs_delta(a, b))
    return np.percentile(deltas, [2.5, 97.5])
