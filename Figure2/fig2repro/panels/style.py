"""Shared figure style: Arial (if installed), editable text in PDF/SVG, and the colours used across Figure 2."""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager

TUMOR = "#c0392b"            # tumor ROI / region colour (red)
NONTUMOR = "#2c7fb8"         # non-tumor ROI / region colour (blue)
TUMOR_LIGHT, NONTUMOR_LIGHT = "#d9534f", "#5b9bd5"   # violin fills of panel g
CONTACT_3D = "#ff2bd6"       # magenta: CD45+ nucleus touching collagen in 3D
CONTACT_2D_ONLY = "#ffd400"  # yellow: touching in 2D only (false 2D contact)
NO_CONTACT = "#9a9a9a"       # grey: no contact
FIBER = "#39e639"            # green: CT-FIRE skeleton
TUMOR_CORE_LINE, NONTUMOR_CORE_LINE = "#00e5ff", "#76ff03"


def use_figure_style(font_size: float = 7):
    for f in list(Path("/usr/share/fonts/truetype/msttcorefonts").glob("[Aa]rial*.ttf")):
        font_manager.fontManager.addfont(str(f))
    family = "Arial" if any("Arial" in f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams.update({"font.family": family, "font.size": font_size, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none"})


def save(fig, out_dir: Path, name: str, dpi: int = 600):
    """Save a figure as PDF, SVG (editable text) and PNG."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=dpi if ext == "png" else None, bbox_inches="tight")
    return [out_dir / f"{name}.{e}" for e in ("pdf", "svg", "png")]


def roi_badge(ax, x, y, text, region, transform=None, fontsize=8):
    """Numbered circle (red = tumor, blue = non-tumor) used to label ROIs."""
    write = getattr(ax, "text2D", ax.text)                       # 3D axes need text2D for axes-fraction coordinates
    write(x, y, str(text), transform=transform or ax.transAxes, fontsize=fontsize, weight="bold", va="top", ha="left",
            bbox=dict(boxstyle="circle,pad=0.25", fc=TUMOR if region == "tumor" else NONTUMOR, ec="yellow", lw=0.8))


matplotlib.rcParams["savefig.facecolor"] = "white"
