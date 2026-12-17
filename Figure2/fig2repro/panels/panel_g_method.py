"""Method figure for Fig. 2g: how the long straight fiber fraction is built, on the worked example of ctfire_explain.py (ROI 4).

Top row, real CT-FIRE intermediates of the 150 um crop:
    (1) input (8 bit, Otsu background = 0)   (2) curvelet reconstruction (CTRimg)
    (3) FIRE pieces before linking (cyan) and nucleation / cross-link points (red)   (4) final fibers coloured by s = d / L
Bottom row:
    (5) real branch graph of the production fibers: long straight branches (L >= 20 um, S >= 0.90) red, other branches grey,
        central 50 um window yellow, end-node midpoints of the window's branches as dots
    (6) concept: S = d / L on a wavy and a straight vertex chain (numbers computed from the drawn vertices)
    (7) concept: two crossing fibers become four branches at the junction; each branch goes to the window holding its end-node midpoint
    (8) real Fig. 2g unit of ROI 4 (500 um block x tumor): total branch length vs length in long straight branches = fLS
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from ..config import BIN_PIXEL_UM as RES, ROI_CROP_PX as N, WINDOW_PX
from ..long_straight import LONG_BRANCH_MIN_UM, STRAIGHT_MIN_S
from .style import NONTUMOR, TUMOR

WINDOW_COLOUR = "#ffd400"
S_NORM = plt.Normalize(0.8, 1.0)


def _image_axes(ax, title):
    ax.set_xlim(0, N); ax.set_ylim(N, 0); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=7.5, loc="left")


def _scale_bar(ax, um=25):
    px = um / RES; ax.plot([N - 20 - px, N - 20], [N - 22, N - 22], color="w", lw=2, solid_capstyle="butt")
    ax.text(N - 20 - px / 2, N - 30, f"{um} µm", color="w", fontsize=6.5, ha="center", va="bottom")


def _window(ax):
    w0 = N // 2 - WINDOW_PX // 2
    ax.add_patch(plt.Rectangle((w0, w0), WINDOW_PX, WINDOW_PX, fill=False, ec=WINDOW_COLOUR, lw=1.3))


def draw_ctfire_steps(axs, ex):
    """Top row (1)-(4)."""
    vmax = max(np.percentile(ex["image"], 99.5), 1)
    lo, hi = np.percentile(ex["recon"], [1, 99.5])
    axs[0].imshow(ex["image"], cmap="gray", vmax=vmax); _image_axes(axs[0], "(1) input I (FITC MIP, background = 0)"); _scale_bar(axs[0])
    axs[1].imshow(ex["recon"], cmap="gray", vmin=lo, vmax=hi); _image_axes(axs[1], r"(2) curvelet reconstruction $\tilde{I}$")
    axs[2].imshow(ex["recon"], cmap="gray", vmin=lo, vmax=hi + 1.5 * (hi - lo))
    axs[2].add_collection(LineCollection([p[:, ::-1] for p in ex["pieces"]], colors="#00e5ff", linewidths=0.7))
    axs[2].scatter(ex["xlink"][:, 1], ex["xlink"][:, 0], s=4, c="#ff3b30", zorder=5, lw=0)
    _image_axes(axs[2], f"(3) FIRE: {len(ex['pieces'])} pieces, {len(ex['xlink'])} nucleation pts")
    axs[3].imshow(ex["image"], cmap="gray", vmax=vmax)
    lc = LineCollection([p[:, ::-1] for p in ex["fibers"]], cmap="turbo", norm=S_NORM, linewidths=1.4); lc.set_array(ex["s"]); axs[3].add_collection(lc)
    _window(axs[3]); _image_axes(axs[3], f"(4) {len(ex['fibers'])} fibers > 9.4 µm, colour = s")
    return lc


def draw_branches(ax, ex, br, summary):
    """(5) branch graph with long straight branches highlighted."""
    ax.imshow(ex["image"], cmap="gray", vmax=max(np.percentile(ex["image"], 99.5), 1), alpha=0.55)
    ax.add_collection(LineCollection([p[:, ::-1] for p in br.path[~br.long_straight]], colors="#bdbdbd", linewidths=0.9))
    ax.add_collection(LineCollection([p[:, ::-1] for p in br.path[br.long_straight]], colors=TUMOR, linewidths=1.6))
    w = br[br.in_window]; ax.scatter(w.mid_col, w.mid_row, s=9, fc="white", ec="k", lw=0.5, zorder=5)
    _window(ax)
    ax.text(6, N - 8, f"window: {summary['n_branches_window']} branches, {summary['n_long_straight_window']} long straight\n"
                      f"fLS(window) = {summary['window_fLS']:.2f}", color="w", fontsize=6.3, va="bottom",
            bbox=dict(fc="black", alpha=0.55, lw=0, pad=1.5))
    _image_axes(ax, f"(5) branches ≥ 3 µm; red: L ≥ {LONG_BRANCH_MIN_UM:.0f} µm and S ≥ {STRAIGHT_MIN_S:.2f}")


def _chain(x, y):
    p = np.c_[x, y]; return p, np.linalg.norm(np.diff(p, axis=0), axis=1).sum(), np.linalg.norm(p[-1] - p[0])


def draw_straightness_concept(ax):
    """(6) S = d / L on two vertex chains; values computed from the drawn vertices."""
    t = np.linspace(0, 1, 23)
    wavy = _chain(0.3 + 3.4 * t, 1.45 + 0.3 * np.sin(2 * np.pi * 1.6 * t)); straight = _chain(0.3 + 3.4 * t, 0.35 + 0.28 * np.sin(np.pi * t))
    for (p, L, d), col, yl in ((wavy, NONTUMOR, 1.45), (straight, TUMOR, 0.45)):
        ax.plot(p[:, 0], p[:, 1], "-", color=col, lw=2); ax.plot(p[:, 0], p[:, 1], "o", ms=3, mfc="white", mec=col, mew=0.9)
        ax.plot([p[0, 0], p[-1, 0]], [p[0, 1], p[-1, 1]], "--", color="#555", lw=0.9)
        ax.text(3.9, yl, f"L = {L:.2f}\nd = {d:.2f}\nS = {d / L:.2f}", fontsize=6.5, color=col, va="center")
    ax.text(0.3, 2.15, r"$L = \sum_k \|v_{k+1} - v_k\|$ (along the path)" "\n" r"$d = \|v_n - v_1\|$ (dashed)", fontsize=6.5, color="#333", va="center")
    ax.set_xlim(0, 5); ax.set_ylim(0, 2.5); ax.set_aspect("equal"); ax.axis("off"); ax.set_title("(6) straightness S = d / L", fontsize=7.5, loc="left")
    return dict(wavy=wavy[1:], straight=straight[1:])


def draw_branch_concept(ax):
    """(7) two crossing fibers -> four branches; each branch labelled by the window of its end-node midpoint."""
    for k in range(3):                                                      # 3 x 3 grid of 50 um windows
        ax.plot([k + 0.5, k + 0.5], [0.5, 3.5], color="#d9d9d9", lw=0.6); ax.plot([0.5, 3.5], [k + 0.5, k + 0.5], color="#d9d9d9", lw=0.6)
    ax.plot([3.5, 3.5], [0.5, 3.5], color="#d9d9d9", lw=0.6); ax.plot([0.5, 3.5], [3.5, 3.5], color="#d9d9d9", lw=0.6)
    ax.add_patch(plt.Rectangle((1.5, 1.5), 1, 1, fill=False, ec="#c9a400", lw=1.4))
    J = np.array([1.9, 2.2]); ends = [np.array([0.7, 3.2]), np.array([3.3, 1.0]), np.array([0.8, 0.9]), np.array([2.4, 3.3])]
    cols = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]
    for e, c in zip(ends, cols):
        ax.plot([J[0], e[0]], [J[1], e[1]], color=c, lw=2); m = (J + e) / 2
        ax.plot(*m, "o", ms=4.5, mfc="white", mec=c, mew=1.2, zorder=5)
    ax.plot(*J, "s", ms=4.5, color="k", zorder=6); ax.text(J[0] + 0.08, J[1] + 0.12, "junction", fontsize=6)
    ax.text(2.0, 0.18, "○ end-node midpoint → region of its window", fontsize=6, ha="center", color="#333")
    ax.set_xlim(0.3, 3.7); ax.set_ylim(0, 3.7); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("(7) fibers → skeleton → branches", fontsize=7.5, loc="left")


def draw_unit_bar(ax, unit):
    """(8) the Fig. 2g unit of the example: total length vs long straight length, 2D and 3D."""
    dims = [d for d in ("2d", "3d") if unit.get(d)]
    for k, d in enumerate(dims):
        u = unit[d]; y = len(dims) - 1 - k
        ax.barh(y, u["L_total_um"] / 1000, 0.55, color="#d9d9d9", ec="k", lw=0.4)
        ax.barh(y, u["L_long_straight_um"] / 1000, 0.55, color=TUMOR if unit["region"] == "tumor" else NONTUMOR)
        ax.text(u["L_total_um"] / 1000 * 1.02, y, f"fLS = {u['fLS']:.3f}\n{u['n']:,} branches", va="center", fontsize=6.3)
    ax.set_yticks(range(len(dims)), [d.upper() for d in dims][::-1], fontsize=7)
    ax.set_xlabel("branch length in the unit (mm)", fontsize=6.8); ax.tick_params(labelsize=6.5)
    ax.set_xlim(0, max(unit[d]["L_total_um"] for d in dims) / 1000 * 1.55); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"(8) Fig. 2g unit: block {unit['blk']} × {unit['region']}", fontsize=7.5, loc="left")
    ax.text(0.0, -0.3, "fLS = Σ L(long straight) / Σ L(all ≥ 3 µm)  = one dot of Fig. 2g", transform=ax.transAxes, fontsize=6.3, color="#333")


def draw_method_figure(fig, ex, br, summary):
    gs = fig.add_gridspec(2, 4, hspace=0.32, wspace=0.08, left=0.02, right=0.93, top=0.94, bottom=0.08)
    top = [fig.add_subplot(gs[0, k]) for k in range(4)]
    lc = draw_ctfire_steps(top, ex)
    cb = fig.colorbar(lc, cax=fig.add_axes([0.94, 0.58, 0.008, 0.3])); cb.set_label("fiber s = d / L", fontsize=6.5); cb.ax.tick_params(labelsize=6)
    draw_branches(fig.add_subplot(gs[1, 0]), ex, br, summary)
    concept = draw_straightness_concept(fig.add_subplot(gs[1, 1]))
    draw_branch_concept(fig.add_subplot(gs[1, 2]))
    ax8 = fig.add_subplot(gs[1, 3]); pos = ax8.get_position(); ax8.set_position([pos.x0 + 0.03, pos.y0 + 0.06, pos.width - 0.03, pos.height - 0.12])
    draw_unit_bar(ax8, summary["unit"])
    return concept
