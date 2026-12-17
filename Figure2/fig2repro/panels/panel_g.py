"""Panel g: long straight fiber fraction (fLS), tumor vs non-tumor cores, 2D and 3D CT-FIRE graphs of the stitched tissue.

One dot = one 500 um block x region unit (>= 30 branches); violin = distribution of the units, tumor red / non-tumor blue, 2D filled /
3D hatched; box = interquartile range and median. fLS = length in branches with L >= 20 um and S >= 0.90 / total length of branches
>= 3 um (long_straight.py). Text = Cliff's delta [95% CI, 500 um block bootstrap, 2,000 draws] and units (tumor / non-tumor).
(The per-branch straightness violins of the earlier Fig. 2g are kept as draw_branch_straightness, for the supplement.)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

from ..long_straight import LONG_BRANCH_MIN_UM, STRAIGHT_MIN_S
from .style import NONTUMOR_LIGHT, TUMOR_LIGHT

X_POSITION = {("2d", "tumor"): 0.8, ("2d", "non-tumor"): 1.2, ("3d", "tumor"): 2.0, ("3d", "non-tumor"): 2.4}


def draw_long_straight_fraction(ax, units: dict, stats):
    """units: {dim: unit table} and stats from long_straight_statistics."""
    jitter = np.random.default_rng(1)                                    # fixed jitter of the dots
    for (dim, region), x in X_POSITION.items():
        v = units[dim][units[dim].region == region].fLS.values; col = TUMOR_LIGHT if region == "tumor" else NONTUMOR_LIGHT
        vp = ax.violinplot(v, [x], widths=0.36, showextrema=False, points=300, bw_method=0.35)
        for b in vp["bodies"]:
            b.set_facecolor(col); b.set_alpha(0.35 if dim == "2d" else 0.15); b.set_edgecolor(col)
            b.set_hatch(None if dim == "2d" else "////"); b.set_linewidth(0.6)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.add_patch(Rectangle((x - 0.05, q1), 0.1, q3 - q1, fc="white", ec="k", lw=0.8, zorder=4))
        ax.plot([x - 0.05, x + 0.05], [med, med], "k", lw=1.2, zorder=5)
        ax.scatter(x + jitter.uniform(-0.09, 0.09, len(v)), v, s=7, fc="white", ec="k", lw=0.5, zorder=6)
    top = max(units["2d"].fLS.max(), units["3d"].fLS.max())
    for k, dim in enumerate(("2d", "3d")):
        r = stats[(stats.dim == dim) & (stats.metric == "fLS")].iloc[0]
        ax.text(1.0 + 1.2 * k, top * 1.06, f"δ {r.delta:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]\nblocks {r.n_tumor_units} / {r.n_nontumor_units}",
                ha="center", va="bottom", fontsize=7)
    ax.legend(handles=[Patch(fc=TUMOR_LIGHT, alpha=0.5, label="tumor"), Patch(fc=NONTUMOR_LIGHT, alpha=0.5, label="non-tumor")],
              frameon=False, fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.62))
    ax.set_xticks([1.0, 2.2]); ax.set_xticklabels(["2D", "3D"], fontsize=9); ax.set_ylim(-0.02, top * 1.25); ax.set_xlim(0.4, 2.8)
    ax.set_ylabel(f"long straight fiber fraction\n(length in branches ≥ {LONG_BRANCH_MIN_UM:.0f} µm, S ≥ {STRAIGHT_MIN_S:.1f})", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=8)
    ax.set_title("per 500 µm block × region, stitched tissue", fontsize=8, pad=26)
    return ax


def draw_branch_straightness(ax, labelled: dict, stats, per_field):
    """Earlier Fig. 2g left: S = d / L of every branch >= 3 um; dots = per-field medians (fields with >= 20 branches)."""
    for (dim, region), x in X_POSITION.items():
        v = labelled[dim][labelled[dim].region == region].S.values; col = TUMOR_LIGHT if region == "tumor" else NONTUMOR_LIGHT
        vp = ax.violinplot(v, [x], widths=0.36, showextrema=False, points=400, bw_method=0.08)
        for b in vp["bodies"]:
            b.set_facecolor(col); b.set_alpha(0.35 if dim == "2d" else 0.15); b.set_edgecolor(col); b.set_hatch(None if dim == "2d" else "////"); b.set_linewidth(0.6)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.add_patch(plt.Rectangle((x - 0.05, q1), 0.1, q3 - q1, fc="white", ec="k", lw=0.8)); ax.plot([x - 0.05, x + 0.05], [med, med], "k", lw=1.2)
        pm = per_field[(per_field.dim == dim) & (per_field.region == region) & (per_field.n >= 20)]["median"].values
        ax.scatter(np.full(len(pm), x) + np.linspace(-0.03, 0.03, len(pm)), pm, s=9, fc="white", ec="k", lw=0.6, zorder=5)
    for k, dim in enumerate(("2d", "3d")):
        r = stats[(stats.dim == dim) & (stats.unit == "branch")].iloc[0]
        ax.text(1.0 + 1.2 * k, 1.075, f"δ {r.delta:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]\nn = {r.n_tumor:,} / {r.n_nontumor:,}", ha="center", va="bottom", fontsize=7)
    ax.legend(handles=[Patch(fc=TUMOR_LIGHT, alpha=0.5, label="tumor"), Patch(fc=NONTUMOR_LIGHT, alpha=0.5, label="non-tumor")],
              frameon=False, fontsize=7, loc="lower left")
    ax.set_xticks([1.0, 2.2]); ax.set_xticklabels(["2D", "3D"], fontsize=9); ax.set_ylim(0.4, 1.07); ax.set_xlim(0.4, 2.8)
    ax.set_ylabel("branch straightness (per branch)", fontsize=9); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=8)
    ax.set_title("each branch ≥ 3 µm, stitched tissue, no windows", fontsize=8, pad=26)
    return ax
