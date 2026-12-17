"""Panel h: immune cell - collagen contact per ROI.

Per ROI, % of CD45+ nuclei whose shortest distance to a collagen fiber centre line is <= 2 um, measured on the 2D (grey, MIP) and on the
3D (black) CT-FIRE skeleton: 100 x (CD45+ nuclei within 2 um) / (all CD45+ nuclei in the ROI) (contact.contact_table).
Number above the bars = CD45+ nuclei in the ROI; ROIs without CD45+ nuclei (ROI 2) have no bar.
"""
import numpy as np

GREY_2D, DARK_3D, COUNT_TEXT = "#b0b4b8", "#1b2a33", "#555555"


def draw_contact_bars(ax, table):
    x = np.arange(len(table)); w = 0.38
    ax.bar(x - w / 2, table.contact2d.fillna(0), w, color=GREY_2D, label="2D CT-FIRE (MIP)")
    ax.bar(x + w / 2, table.contact3d.fillna(0), w, color=DARK_3D, label="3D CT-FIRE")
    for i, r in table.reset_index(drop=True).iterrows():
        if r.n_cd45 == 0:
            ax.text(i, 2, "n = 0", ha="center", va="bottom", fontsize=5.5, rotation=90)
        else:
            ax.text(i, max(r.contact2d, r.contact3d) + 2, f"{int(r.n_cd45)}", ha="center", va="bottom", fontsize=6, color=COUNT_TEXT)
    ax.set_xticks(x); ax.set_xticklabels([f"{r.roi} {'T' if r.region == 'tumor' else 'N'}" for r in table.itertuples()], fontsize=7)
    ax.set_ylim(0, 105); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("CD45$^+$ nuclei touching collagen (%)", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="upper right", title="N above bars: number of CD45$^+$", title_fontsize=6.5)
    ax.set_title("contact ≤ 2 µm,  T = tumor, N = non-tumor", fontsize=7, pad=2)
    return ax
