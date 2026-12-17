"""Panel b: collagen and immune cells inferred from HT alone, field S009 (whole field, 309 x 309 um, planes 14-37).

    (1) HT volume as a block (top face = middle plane, side faces = xz / yz sections; z stretched for display)
    (2) Raw CBP   measured collagen-binding peptide (FITC on the HT grid), z-projection, yellow
    (3) Raw CD45  measured CD45 (TRITC on the HT grid), z-projection, red
    (4) Enhanced CBP  HT-derived CBP (P >= 0.7, enclosed holes <= 64 um2 filled), middle plane, green
                      (each plane is ~20-25 % collagen; projected over the 24 planes it would cover almost the whole field)
    (5) Inferred immune nucleus  vDAPI nuclei called CD45+ by the HT-derived CD45 model, any plane, magenta
    (6) Inferred immune cells and collagens  (4) + (5)
Background of (2)-(6): HT of the middle plane, grey. The measured channels (2, 3) are shown for comparison only; (4)-(6) use HT alone.
Arrays come from immune_collagen_s009.build_s009.
"""
import numpy as np
import matplotlib.pyplot as plt

YELLOW, RED, GREEN, MAGENTA = (1.0, 1.0, 0.0), (1.0, 0.15, 0.1), (0.25, 1.0, 0.25), (1.0, 0.2, 1.0)
LABELS = ["Raw CBP", "Raw CD45", "Enhanced CBP", "Inferred immune\nnucleus", "Inferred immune\ncells and collagens"]


def _stretch(a, lo_q, hi_q):
    lo, hi = np.percentile(a, [lo_q, hi_q]); return np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)


def ht_background(ht: np.ndarray, dim: float = 0.62) -> np.ndarray:
    """Middle HT plane, 0.5-99.5 % stretch, dimmed so that the colour overlays stand out (RGB)."""
    g = _stretch(ht[len(ht) // 2], 0.5, 99.5) * dim
    return np.dstack([g] * 3)


def overlay(base: np.ndarray, layers) -> np.ndarray:
    """layers: (alpha map 0-1, rgb colour); alpha-composited in order."""
    out = base.copy()
    for a, c in layers:
        a = a[..., None].astype(np.float32); out = out * (1 - a) + np.array(c, np.float32) * a
    return np.clip(out, 0, 1)


def panel_images(s: dict) -> list:
    """The five overlay images (2)-(6) as RGB arrays."""
    base = ht_background(s["ht"])
    # display range and hue fitted to the Raw CBP panel of Figure2-3.png (pure yellow; yellow-excess quantiles, ~22 % of the field yellow):
    # 60th-99.8th percentile of the projection, linear, opacity 0.8
    raw_cbp = _stretch(s["cbp"].max(0), 60, 99.8) * 0.8
    # display range fitted to the Raw CD45 panel of Figure2-3.png (red-excess quantiles and the 6 % of the field that is clearly red):
    # 85th-99.95th percentile of the projection, linear, opacity 0.8
    raw_cd45 = _stretch(s["cd45"].max(0), 85, 99.95) * 0.8
    enh = s["enhanced_cbp"][len(s["enhanced_cbp"]) // 2] * 0.8          # middle plane (a projection would cover ~all of the field)
    nuc = (s["nuclei_cd45pos"] > 0).any(0) * 0.95
    return [overlay(base, [(raw_cbp, YELLOW)]), overlay(base, [(raw_cd45, RED)]), overlay(base, [(enh, GREEN)]),
            overlay(base, [(nuc, MAGENTA)]), overlay(base, [(enh, GREEN), (nuc, MAGENTA)])]


def draw_ht_block(ax, ht: np.ndarray, voxel_um: dict, z_stretch: float = 3.0, step: int = 6):
    """HT volume as a 3D block: top face = middle plane, front faces = the xz section at the last row and the yz section at the last column."""
    v = _stretch(ht[:, ::step, ::step], 0.5, 99.5)
    nz, ny, nx = v.shape; sx = nx * step * voxel_um["xy"]; sy = ny * step * voxel_um["xy"]; sz = nz * voxel_um["z"] * z_stretch
    X, Y = np.meshgrid(np.linspace(0, sx, nx), np.linspace(0, sy, ny))
    ax.plot_surface(X, Y, np.full_like(X, sz), facecolors=plt.cm.gray(v[nz // 2]), rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False)
    Xs, Zs = np.meshgrid(np.linspace(0, sx, nx), np.linspace(0, sz, nz))
    ax.plot_surface(Xs, np.zeros_like(Xs), Zs, facecolors=plt.cm.gray(v[:, 0, :]), rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False)
    Ys, Zs = np.meshgrid(np.linspace(0, sy, ny), np.linspace(0, sz, nz))
    ax.plot_surface(np.full_like(Ys, sx), Ys, Zs, facecolors=plt.cm.gray(v[:, :, -1]), rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False)
    ax.set_box_aspect((sx, sy, sz)); ax.view_init(elev=28, azim=-45); ax.set_axis_off()
    ax.set_facecolor("black")
    ax.text2D(0.5, 0.02, f"HT, {sx:.0f} × {sy:.0f} × {nz * voxel_um['z']:.0f} µm (z × {z_stretch:g})", transform=ax.transAxes, color="w", ha="center", fontsize=7)


def draw_overlay_panel(ax, img: np.ndarray, label: str, voxel_um: dict, scale_um: float = 20):
    ax.imshow(img, interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("0.3")
    n = img.shape[1]; px = scale_um / voxel_um["xy"]
    ax.plot([0.03 * n, 0.03 * n + px], [0.97 * n, 0.97 * n], color="w", lw=2, solid_capstyle="butt")
    ax.text(0.03 * n + px / 2, 0.955 * n, f"{scale_um:g} µm", color="w", fontsize=6, ha="center", va="bottom")
    ax.text(0.5, 0.1, label, transform=ax.transAxes, ha="center", va="center", fontsize=8.5, color="black", linespacing=1.1,
            bbox=dict(boxstyle="square,pad=0.35", fc="white", ec="none"))


def draw_panel_b(fig, s: dict):
    """Six panels in one row on a black background."""
    fig.patch.set_facecolor("black")
    vox = s["summary"]["voxel_um"]
    ax3 = fig.add_axes([0.0, 0.05, 0.16, 0.9], projection="3d"); draw_ht_block(ax3, s["ht"], vox)
    imgs = panel_images(s); w = 0.158; gap = 0.006; x0 = 0.17
    for k, (img, lab) in enumerate(zip(imgs, LABELS)):
        draw_overlay_panel(fig.add_axes([x0 + k * (w + gap), 0.05, w, 0.9]), img, lab, vox)
    return imgs
