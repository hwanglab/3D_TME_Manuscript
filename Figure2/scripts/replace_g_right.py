"""Replace the Fig. 2g-right bars in Figure2-3.png with the vDAPI + u-Segment3D values (results/30 table_g.csv).
Only the bars and the CD45+ counts above them are redrawn, at the geometry measured from the old bars; axes, legend and text stay."""
import sys
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
Image.MAX_IMAGE_PIXELS = None
src, dst, table = sys.argv[1:4]
OX, OY = 6500, 8200                          # crop origin of the g-right panel in the full figure
GREY, DARK, TEXT = (176, 180, 184), (27, 42, 51), (85, 85, 85)
full = Image.open(src); a = np.array(full.crop((OX, OY, 10070, 10200)))
al = a[..., 3]

def boxes(rgb, tol, min_area):
    m = (al > 0) & (np.abs(a[..., :3].astype(int) - rgb).max(-1) <= tol)
    lab, _ = ndi.label(m, structure=np.ones((3, 3)))
    return [(s[1].start, s[1].stop, s[0].start, s[0].stop) for s in ndi.find_objects(lab)
            if (s[0].stop - s[0].start) * (s[1].stop - s[1].start) > min_area]

LEGEND = (2150, 2450, 380, 620)              # legend swatches: keep
def in_legend(b): return b[0] >= LEGEND[0] and b[1] <= LEGEND[1] and b[2] >= LEGEND[2] and b[3] <= LEGEND[3]
grey = sorted(b for b in boxes(GREY, 8, 800) if not in_legend(b))
dark = sorted(b for b in boxes(DARK, 8, 800) if not in_legend(b))
base = grey[0][3]                            # bar bottom row (top row of the x axis line)
old = pd.read_csv(sys.argv[4]).set_index("roi")   # old table: calibrate px per %
pairs = [(old.contact2d.dropna().values, [base - b[2] for b in grey]), (old.contact3d.dropna().values, [base - b[2] for b in dark])]
pct = np.concatenate([p for p, _ in pairs]); hpx = np.concatenate([h for _, h in pairs])
px_per_pct = float((pct * hpx).sum() / (pct * pct).sum())
print(f"baseline {base}, {px_per_pct:.3f} px per %, max fit error {np.abs(hpx - px_per_pct * pct).max():.1f} px")
# group geometry from the old bars (ROI 2 has no bars: interpolate its x from neighbours)
rois_with_bars = old.contact2d.dropna().index.tolist()
grey_x = dict(zip(rois_with_bars, [(b[0], b[1]) for b in grey])); dark_x = dict(zip(rois_with_bars, [(b[0], b[1]) for b in dark]))
# clear old bars and old count labels (count labels = grey text outside the legend text rows)
labels = [b for b in boxes(TEXT, 30, 50) if not (650 <= b[2] <= 760)]
for b in grey + dark:
    a[b[2]:base, b[0]:b[1]] = 0
for b in labels:
    a[max(b[2] - 4, 0):b[3] + 4, b[0] - 4:b[1] + 4] = 0
im = Image.fromarray(a); d = ImageDraw.Draw(im)
font = ImageFont.truetype("/usr/share/fonts/truetype/msttcorefonts/Arial.ttf", 102)
label_gap = 29                               # px between the count label and the top of the 2D bar (measured)
new = pd.read_csv(table).set_index("roi")
for roi, r in new.iterrows():
    if roi not in grey_x or pd.isna(r.contact2d):
        continue
    (g0, g1), (d0, d1) = grey_x[roi], dark_x[roi]
    top2 = base - int(round(r.contact2d * px_per_pct)); top3 = base - int(round(r.contact3d * px_per_pct))
    d.rectangle([g0, top2, g1 - 1, base - 1], fill=GREY + (255,)); d.rectangle([d0, top3, d1 - 1, base - 1], fill=DARK + (255,))
    txt = str(int(r.n_cd45)); bb = d.textbbox((0, 0), txt, font=font)
    cx = g1; bottom = min(top2, top3) - label_gap
    d.text((cx - (bb[0] + bb[2]) / 2, bottom - bb[3]), txt, font=font, fill=TEXT + (255,))
    print(f"ROI {roi}: 2D {r.contact2d:.1f}% 3D {r.contact3d:.1f}% n {txt}")
full.paste(im, (OX, OY)); full.save(dst, dpi=full.info.get("dpi", (330, 330)))
