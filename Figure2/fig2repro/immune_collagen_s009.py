"""Fig. 2b: collagen and immune cells inferred from HT alone, on field S009 of the GC351 rescan (after de-crosslinking).

Same chain, functions and values as the S009 notebook 11s_S009_cmask_pipeline.ipynb (steps 1-10; step scripts 11b, 11h, 11k, 11m, 11n,
11q, p19), with the trained models shipped in data/checkpoints (weights only, exported from the original checkpoints):
    s009_vdapi_base_unext.pt    base HT-derived DAPI (UNeXt, 3 HT planes -> DAPI of all nuclei)
    s009_virtual_cd45_unext.pt  HT-derived CD45 = the base model fine-tuned (encoder frozen) to draw only the DAPI of CD45+ nuclei (11m)
    s009_virtual_cbp_unet.pt    HT-derived CBP = U-Net, 3 HT planes -> collagen probability (p19; trained on S001-S007, S009 held out)

1. Read the TCF: HT (78 planes x 1994 x 1994, 0.155 x 0.155 x 0.863 um) and DAPI / CBP (FITC) / CD45 (TRITC) fluorescence
   (53 planes x 1.14 um, 0.157 um px, a different grid).
2. vDAPI and HT-derived CD45: HT normalised to [median - 350, median + 150] of this file (the mounting medium differs from training),
   512 px patches (128 px overlap, raised-cosine blending), output x 1500.
3. Fluorescence onto the HT grid: xy shift = phase correlation of tissue-slab projections (vDAPI vs real DAPI); z shift = the shift
   (-6..+6 planes, step 0.25) maximising the mean per-plane correlation; CBP and CD45 get the same shift plus an extra axial shift for
   chromatic aberration (CBP +0.75, CD45 +0.88 HT planes, measured in 11k). The measured CBP and CD45 are used only for display.
4. HT-derived CBP probability per plane (each HT plane and its neighbours normalised to their 0.5-99.5 percentiles); tissue = local HT SD
   (61 px window) > 0.3 x its median.
5. Planes 14-37 (the tissue and the collagen layers around it) are kept.
6. Nuclei from vDAPI: 0.31 um isotropic volume -> StarDist 2D (xy, xz, yz) -> u-Segment3D -> watershed split -> back to the HT grid,
   objects < 10 um3 removed.
7. Model CD45 call: a nucleus is CD45+ if >= 30 % of its voxels have HT-derived CD45 >= 525 (HT only, no fluorescence).
8. Enhanced CBP: HT-derived CBP P >= 0.7 with enclosed holes <= 64 um2 filled (per plane, inside tissue; 0.7 / 64 um2 chosen on the val
   field S008).
Results are cached in paths.s009_dir; the panel itself is drawn by panels/panel_b.py.
"""
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import tifffile
import torch
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.registration import phase_cross_correlation

S009_FIELD = "S009"
Z0, Z1 = 14, 37                                  # HT planes kept (inclusive)
NORM_BELOW, NORM_ABOVE, VFL_SCALE = 350.0, 150.0, 1500.0
PATCH, PATCH_OVERLAP, BATCH, Z_WINDOW = 512, 128, 8, 3
DZ_CBP, DZ_CD45 = 0.75, 0.88                     # extra axial shift of CBP / CD45 (HT planes)
PRED_T, HIT_FRAC = 525.0, 0.3                    # model CD45 call
FILL_T, FILL_MAX_UM2 = 0.7, 64.0                 # enhanced CBP: probability threshold and largest hole filled
VCBP_T = 0.75                                    # HT-derived CBP threshold used for the Dice against measured CBP (QC only)
CBP_SIG_UM = 0.5                                 # measured CBP smoothing before Otsu (QC reference only)
ISO_UM, SD_PROB, SD_NMS, MIN_NUC_UM3 = 0.31, 0.5, 0.3, 10.0
# the files of the original notebook run (11s, 2026-11-05) used by compare_with_reference() are located by
# config.Paths.s009_reference_dir (env FIG2_S009_REFERENCE_DIR); the comparison is skipped when that folder is absent


def _log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---- 1. TCF -------------------------------------------------------------------------------------------------------------
def find_s009_tcf(tcf_dir: Path) -> Path:
    return next(Path(tcf_dir).glob(f"*.{S009_FIELD}.TCF"))


def read_tcf(tcf: Path):
    """HT (uint16, RI x 10000), the three fluorescence stacks and the grid geometry."""
    A = lambda o, k: float(np.asarray(o.attrs[k]).ravel()[0])
    with h5py.File(tcf, "r") as f:
        h, fg = f["Data/3D"], f["Data/3DFL"]
        g = dict(ht_nz=int(A(h, "SizeZ")), ht_ny=int(A(h, "SizeY")), ht_nx=int(A(h, "SizeX")), ht_rz=A(h, "ResolutionZ"), ht_rxy=A(h, "ResolutionX"),
                 fl_nz=int(A(fg, "SizeZ")), fl_rz=A(fg, "ResolutionZ"), fl_rxy=A(fg, "ResolutionX"), offset_z=A(f["Data/3DFL/CH0"], "OffsetZ"))
        g["fl_bottom_um"] = g["offset_z"] - g["fl_nz"] * g["fl_rz"] / 2               # physical z of the bottom of the FL stack
        ht = h["000000"][()]
        fl = {c: f[f"Data/3DFL/{c}/000000"][()] for c in ("CH0", "CH1", "CH2")}       # DAPI, CBP (FITC), CD45 (TRITC)
    g["ht_median"] = float(np.median(ht[::4, ::8, ::8]))                               # HT of the mounting medium
    return ht, fl, g


# ---- 2. vDAPI and HT-derived CD45 (UNeXt, same patching as the lab's vs.infer.infer_tcf) -----------------------------------
def load_unext(checkpoint: Path, device):
    from .unext_model import UNext2d
    net = UNext2d(num_classes=1, input_channels=Z_WINDOW, img_size=PATCH, nker=64).to(device)
    net.load_state_dict(torch.load(str(checkpoint), map_location=device, weights_only=False))
    return net.eval()


def _tile_starts(n: int) -> list:
    step = PATCH - PATCH_OVERLAP
    return sorted(set(list(range(0, n - PATCH, step)) + [n - PATCH]))


def _cosine_window() -> np.ndarray:
    w = np.ones(PATCH, np.float32); rise = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, PATCH_OVERLAP, endpoint=False, dtype=np.float32))
    w[:PATCH_OVERLAP] = rise; w[-PATCH_OVERLAP:] = rise[::-1]
    return np.outer(w, w).astype(np.float32)


@torch.no_grad()
def unext_predict(net, ht: np.ndarray, ht_median: float, device) -> np.ndarray:
    """Prediction (model scale, 0..~1) for every HT plane (planes 1..Z-3 predicted; the edge planes are filled by the caller).
    Patch order and batch size as vs.infer.infer_tcf, so results match the original run."""
    lo, hi = ht_median - NORM_BELOW, ht_median + NORM_ABOVE
    x = np.clip((ht.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
    Z, Y, X = x.shape; m = Z_WINDOW // 2; win = _cosine_window()
    meta = [(z, z - m, y0, x0) for z in range(m, Z - m - 1) for y0 in _tile_starts(Y) for x0 in _tile_starts(X)]
    acc, wsum = np.zeros((Z, Y, X), np.float32), np.zeros((Z, Y, X), np.float32)
    for i in range(0, len(meta), BATCH):
        batch = meta[i:i + BATCH]
        inp = torch.stack([torch.from_numpy(x[z0:z0 + Z_WINDOW, y0:y0 + PATCH, x0:x0 + PATCH]) for _, z0, y0, x0 in batch]).to(device)
        out = net(inp).squeeze(1).cpu().numpy()
        for k, (z, _, y0, x0) in enumerate(batch):
            acc[z, y0:y0 + PATCH, x0:x0 + PATCH] += out[k] * win; wsum[z, y0:y0 + PATCH, x0:x0 + PATCH] += win
    pred = np.where(wsum > 0, acc / np.where(wsum > 0, wsum, 1.0), 0.0)
    return np.clip(pred, 0, None).astype(np.float32)


# ---- 3. fluorescence -> HT grid ------------------------------------------------------------------------------------------
def fl_on_ht(fl: np.ndarray, g: dict, dy=0.0, dx=0.0, dz=0.0, step=1) -> np.ndarray:
    """FL (Z, Y, X) -> HT grid (every `step`-th HT px); dy, dx in HT px, dz in HT planes. Linear in xy and z."""
    Z, Y, X = g["ht_nz"], g["ht_ny"], g["ht_nx"]
    kz = ((np.arange(Z) + dz + 0.5) * g["ht_rz"] - g["fl_bottom_um"]) / g["fl_rz"] - 0.5
    ky = ((np.arange(0, Y, step) - dy) + 0.5) * g["ht_rxy"] / g["fl_rxy"] - 0.5
    kx = ((np.arange(0, X, step) - dx) + 0.5) * g["ht_rxy"] / g["fl_rxy"] - 0.5
    KY, KX = np.meshgrid(ky, kx, indexing="ij")
    xy = np.stack([ndi.map_coordinates(p.astype(np.float32), [KY, KX], order=1, mode="nearest") for p in fl])
    k0 = np.clip(np.floor(kz).astype(int), 0, len(fl) - 1); k1 = np.clip(k0 + 1, 0, len(fl) - 1)
    t = np.clip(kz - np.floor(kz), 0, 1)[:, None, None]
    out = (1 - t) * xy[k0] + t * xy[k1]; out[(kz < -0.5) | (kz > len(fl) - 0.5)] = 0
    return out


def register_fluorescence(fl: dict, ht: np.ndarray, vdapi_model_scale: np.ndarray, g: dict) -> tuple:
    """Real DAPI vs vDAPI -> (dy, dx, dz); returns DAPI, CBP, CD45 on the HT grid (uint16) and the shifts."""
    st = 4; vds = vdapi_model_scale[:, ::st, ::st]
    tz = np.sort(np.argsort(ht[:, ::8, ::8].std((1, 2)))[::-1][:20])                   # tissue slab = 20 planes with the highest HT SD
    shift, _, _ = phase_cross_correlation(vds[tz].max(0), fl_on_ht(fl["CH0"], g, step=st)[tz].max(0), upsample_factor=10)
    dy, dx = float(shift[0] * st), float(shift[1] * st)
    grid = np.arange(-6, 6.01, 0.25)
    def score(dz):
        d = fl_on_ht(fl["CH0"], g, dy, dx, dz, step=st)
        return float(np.mean([np.corrcoef(vds[z].ravel(), d[z].ravel())[0, 1] for z in tz]))
    sc = np.array([score(z) for z in grid]); dz = float(grid[sc.argmax()])
    u16 = lambda a: np.clip(a, 0, 65535).astype(np.uint16)
    return (u16(fl_on_ht(fl["CH0"], g, dy, dx, dz)), u16(fl_on_ht(fl["CH1"], g, dy, dx, dz + DZ_CBP)), u16(fl_on_ht(fl["CH2"], g, dy, dx, dz + DZ_CD45)),
            dict(dy_px=dy, dx_px=dx, dz_planes=dz, r_before=score(0.0), r_after=float(sc.max())))


# ---- 4. HT-derived CBP (U-Net of p19) ----------------------------------------------------------------------------------------
class CollagenUNet(torch.nn.Module):
    """p17/p18 U-Net with 3 HT input planes -> collagen logit (same layer names as the checkpoint)."""
    def __init__(self, cin=3, ch=(32, 64, 128, 256)):
        super().__init__()
        nn = torch.nn
        blk = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(True), nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(True))
        self.cin = cin; self.down = nn.ModuleList(); a = cin
        for c in ch:
            self.down.append(blk(a, c)); a = c
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, stride=2) for i in range(len(ch) - 1, 0, -1)])
        self.dec = nn.ModuleList([blk(ch[i - 1] * 2, ch[i - 1]) for i in range(len(ch) - 1, 0, -1)])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        import torch.nn.functional as F
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.max_pool2d(x, 2)); skips.append(x)
        for u, d, sk in zip(self.up, self.dec, reversed(skips[:-1])):
            x = d(torch.cat([u(x), sk], 1))
        return self.head(x)


@torch.no_grad()
def ht_derived_cbp(ht: np.ndarray, checkpoint: Path, device) -> tuple:
    """Collagen probability and tissue mask for planes Z0..Z1."""
    net = CollagenUNet().to(device); net.load_state_dict(torch.load(str(checkpoint), map_location=device)); net.eval()
    def nrm(a):
        lo, hi = np.percentile(a, [0.5, 99.5]); return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
    prob, tissue = [], []
    for z in range(Z0, Z1 + 1):
        st3 = np.stack([nrm(ht[max(z - 1, 0)].astype(np.float32)), nrm(ht[z].astype(np.float32)), nrm(ht[min(z + 1, len(ht) - 1)].astype(np.float32))], -1)
        H, W = st3.shape[:2]; padded = np.pad(st3, ((0, (-H) % 16), (0, (-W) % 16), (0, 0)), mode="reflect")       # U-Net needs multiples of 16
        x = torch.tensor(padded.astype(np.float32).transpose(2, 0, 1)[None], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            prob.append(torch.sigmoid(net(x).float())[0, 0].cpu().numpy()[:H, :W].astype(np.float32))
        hz = ht[z].astype(np.float32)
        sd = np.sqrt(np.maximum(ndi.uniform_filter(hz ** 2, 61) - ndi.uniform_filter(hz, 61) ** 2, 0)); tissue.append(sd > 0.3 * np.median(sd))
    return np.stack(prob), np.stack(tissue)


# ---- 6. nuclei from vDAPI ------------------------------------------------------------------------------------------------
def segment_nuclei(vdapi: np.ndarray, g: dict, work: Path, useg3d_python: Path) -> np.ndarray:
    """StarDist (xy, xz, yz) on the 0.31 um isotropic vDAPI -> u-Segment3D + watershed (useg3d_worker.py) -> HT grid, >= 10 um3."""
    from .nuclei import run_useg3d, stardist_orthogonal_views
    rz, rxy = g["ht_rz"], g["ht_rxy"]
    iso = ndi.zoom(vdapi.astype(np.float32), (rz / ISO_UM, rxy / ISO_UM, rxy / ISO_UM), order=1)
    lo, hi = np.percentile(iso, [1, 99.8]); iso = np.clip((iso - lo) / (hi - lo), 0, 1.5).astype(np.float32)
    ortho, labels = work / "vdapi_orthoviews.npz", work / "vdapi_labels_iso.npz"
    if not ortho.exists():
        t0 = time.time(); views = stardist_orthogonal_views(iso)
        np.savez_compressed(ortho, **views, dapi_iso=iso, iso_um=ISO_UM); _log(f"StarDist xy/xz/yz done ({(time.time() - t0) / 60:.1f} min)")
    if not labels.exists():
        t0 = time.time(); run_useg3d(useg3d_python, ortho, labels, log=_log); _log(f"u-Segment3D done ({(time.time() - t0) / 60:.1f} min)")
    ws = np.load(labels)["labels"].astype(np.int32)
    idx = [np.clip(((np.arange(n) + 0.5) * r / ISO_UM).astype(int), 0, s - 1) for n, r, s in zip(vdapi.shape, (rz, rxy, rxy), ws.shape)]
    N = ws[np.ix_(*idx)]                                                                   # nearest isotropic voxel of every HT voxel
    keep = np.where(np.bincount(N.ravel()) * rxy * rxy * rz >= MIN_NUC_UM3)[0]; keep = keep[keep > 0]
    lut = np.zeros(N.max() + 1, np.int32); lut[keep] = np.arange(1, len(keep) + 1)
    return lut[N]


# ---- 8. enhanced CBP: hole filling ---------------------------------------------------------------------------------------
def fill_holes(mask: np.ndarray, max_um2: float, rxy: float) -> np.ndarray:
    """Fill background pieces enclosed by a 2D mask (not touching the image edge) up to max_um2."""
    lab, n = ndi.label(~mask)
    area = np.bincount(lab.ravel(), minlength=n + 1) * rxy * rxy
    ok = area <= max_um2; ok[0] = False
    ok[np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])] = False
    return mask | ok[lab]


# ---- whole chain, cached -------------------------------------------------------------------------------------------------
def build_s009(paths, force: bool = False) -> dict:
    """Run steps 1-8 (or load them from paths.s009_dir). Returns the arrays of planes Z0..Z1 needed for Fig. 2b and a summary."""
    d = paths.s009_dir; d.mkdir(parents=True, exist_ok=True); cache = d / "s009_panel_b.npz"
    if cache.exists() and not force:
        z = np.load(cache); out = {k: z[k] for k in z.files}; out["summary"] = json.loads((d / "summary.json").read_text()); return out
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); ck = paths.data_dir / "checkpoints"
    tcf = find_s009_tcf(paths.s009_tcf_dir); t0 = time.time()
    ht, fl, g = read_tcf(tcf); _log(f"read {tcf.name}: HT {ht.shape}, median {g['ht_median']:.0f}")
    net = load_unext(ck / "s009_vdapi_base_unext.pt", dev); vd = unext_predict(net, ht, g["ht_median"], dev); del net
    vd[-2:] = vd[-3]; vd[0] = vd[1]                                                         # the z window leaves the edge planes empty
    vdapi = np.clip(vd * VFL_SCALE, 0, 65535).astype(np.uint16); _log("vDAPI done")
    dapi, cbp, cd45, reg = register_fluorescence(fl, ht, vd, g); del fl, vd
    _log(f"registration dy {reg['dy_px']:+.1f} dx {reg['dx_px']:+.1f} px, dz {reg['dz_planes']:+.2f} planes")
    net = load_unext(ck / "s009_virtual_cd45_unext.pt", dev); p = unext_predict(net, ht, g["ht_median"], dev) * VFL_SCALE; del net
    p[-1] = p[-2]; p[0] = p[1]; vcd45 = np.clip(p, 0, 65535).astype(np.uint16); del p; _log("HT-derived CD45 done")
    prob, tissue = ht_derived_cbp(ht, ck / "s009_virtual_cbp_unet.pt", dev); _log("HT-derived CBP done")
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    zs = slice(Z0, Z1 + 1)
    ht, vdapi, dapi, cbp, cd45, vcd45 = (a[zs] for a in (ht, vdapi, dapi, cbp, cd45, vcd45))
    nuclei = segment_nuclei(vdapi, g, d, paths.useg3d_python)
    ids = np.arange(1, nuclei.max() + 1); frac = ndi.mean(vcd45 >= PRED_T, nuclei, ids)
    pos = ids[frac >= HIT_FRAC]; lut = np.zeros(nuclei.max() + 1, bool); lut[pos] = True
    nuc_pos = np.where(lut[nuclei], nuclei, 0).astype(np.uint16)
    fill = np.stack([fill_holes(p_ >= FILL_T, FILL_MAX_UM2, g["ht_rxy"]) & t_ for p_, t_ in zip(prob, tissue)])
    # QC: Dice of the HT-derived collagen masks with the measured CBP mask (CBP smoothed 0.5 um, Otsu), inside tissue
    cbs = np.stack([ndi.gaussian_filter(q.astype(np.float32), CBP_SIG_UM / g["ht_rxy"]) for q in cbp]); ref = cbs >= float(threshold_otsu(cbs[:, ::4, ::4])); del cbs
    dice = lambda m: float(2 * (m[tissue] & ref[tissue]).sum() / max(m[tissue].sum() + ref[tissue].sum(), 1))
    summary = dict(tcf=tcf.name, planes=[Z0, Z1], voxel_um=dict(xy=g["ht_rxy"], z=g["ht_rz"]), ht_median=g["ht_median"], registration=reg,
                   n_nuclei=int(nuclei.max()), n_cd45pos=int(len(pos)), enhanced_cbp_fraction=float(fill.mean()),
                   dice_ht_derived_vs_measured_cbp=dict(p_ge_075=dice((prob >= VCBP_T) & tissue), holes_filled=dice(fill)),
                   minutes=round((time.time() - t0) / 60, 1))
    np.savez_compressed(cache, ht=ht, cbp=cbp, cd45=cd45, vcbp_prob=prob.astype(np.float16), enhanced_cbp=fill, tissue=tissue,
                        nuclei=nuclei.astype(np.uint16), nuclei_cd45pos=nuc_pos, vcd45=vcd45)
    (d / "summary.json").write_text(json.dumps(summary, indent=1))
    pd.DataFrame(dict(label=ids, frac_vcd45_ge_T=np.round(frac, 3), model_cd45pos=lut[ids])).to_csv(d / "nuclei_model_call.csv", index=False)
    _log(f"S009 done: {summary['n_nuclei']} nuclei, {summary['n_cd45pos']} CD45+ ({summary['minutes']} min)")
    out = dict(ht=ht, cbp=cbp, cd45=cd45, vcbp_prob=prob, enhanced_cbp=fill, tissue=tissue, nuclei=nuclei, nuclei_cd45pos=nuc_pos, vcd45=vcd45)
    out["summary"] = summary
    return out


def compare_with_reference(s: dict, ref_dir: Path = None) -> pd.DataFrame:
    """Compare with the files of the original 11s run (if reachable): HT identical, CD45+ nuclei (count, Dice), measured CBP / CD45.
    ref_dir defaults to config.Paths().s009_reference_dir."""
    if ref_dir is None:
        from .config import Paths
        ref_dir = Paths().s009_reference_dir
    if not Path(ref_dir).exists():
        return pd.DataFrame([dict(check="reference folder not found", value=str(ref_dir))])
    rows = []; read = lambda n: tifffile.imread(Path(ref_dir) / n)
    r0 = read("cmask_0.tif"); rows.append(dict(check="HT planes 14-37, max |diff|", value=int(np.abs(s["ht"].astype(int) - r0.astype(int)).max())))
    rp = read("nuclei_cd45pos_labels.tif") > 0; a = s["nuclei_cd45pos"] > 0
    rows.append(dict(check="CD45+ nuclei, n (here / reference)", value=f"{s['summary']['n_cd45pos']} / {len(np.unique(read('nuclei_cd45pos_labels.tif'))) - 1}"))
    rows.append(dict(check="CD45+ nuclei, voxel Dice", value=round(float(2 * (a & rp).sum() / max(a.sum() + rp.sum(), 1)), 4)))
    vc = read("virtual_cd45.tif"); rows.append(dict(check="HT-derived CD45, max |diff| (of max %d)" % vc.max(), value=int(np.abs(s["vcd45"].astype(int) - vc.astype(int)).max())))
    rv = read("virtual_cbp_prob.tif"); rows.append(dict(check="HT-derived CBP x 255, max |diff|", value=int(np.abs(np.round(s["vcbp_prob"].astype(np.float32) * 255) - rv).max())))
    return pd.DataFrame(rows)
