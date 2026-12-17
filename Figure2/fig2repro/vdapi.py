"""HT-derived DAPI (vDAPI) of a ROI crop, predicted from HT and registered to the DAPI fluorescence.

Network: UNeXt (unext_model.UNext2d, 3 input planes, nker 64) with the weights fine-tuned on this scan's in-range DAPI labels
(data/checkpoints/vdapi_unext_finetuned.pt). Input = three consecutive HT planes, normalised as (HT - 14850) / 500 and clipped to 0-1;
output = sigmoid = vDAPI of the middle plane. Large crops are predicted in 512 px patches (128 px overlap) blended with a raised-cosine window.

Per ROI (150 um crop + 20 um margin = 608 x 608 px of 0.313 um; FL planes za..zb = collagen depth range +- 4 planes):
  1. HT sub-volume covering the crop (+ 48 HT px padding) and the depth range (+- 7 HT planes) -> vDAPI on every HT plane;
  2. vDAPI resampled onto the FL planes of the crop (bilinear in xy, linear between HT planes);
  3. xy registration to the DAPI fluorescence projection by phase correlation (shift rejected if > 20 HT px);
     depth registration: the shift (-4..+4 HT planes, step 0.25) maximising the mean per-plane correlation with DAPI on the 12 most
     textured DAPI planes;
  4. registered vDAPI resampled to an isotropic 0.313 um grid (z from FL plane za) and normalised to its 1-99.8 percentiles (clip 0-1.5).
"""
import h5py
import numpy as np
import torch
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

from .config import FL_PLANE_UM, BIN_PIXEL_UM
from .tcf_io import bin2, ht_fl_geometry, ht_plane_of_fl_plane

HT_BACKGROUND = 15200.0          # typical HT value of glass; input normalisation = (HT - (HT_BACKGROUND - 350)) / 500
PATCH, PATCH_OVERLAP = 512, 128


def load_vdapi_network(checkpoint, device):
    from .unext_model import UNext2d
    net = UNext2d(num_classes=1, input_channels=3, img_size=512, nker=64).to(device)
    net.load_state_dict(torch.load(str(checkpoint), map_location=device, weights_only=False))
    return net.eval()


def raised_cosine_window(size: int, overlap: int) -> np.ndarray:
    """2D blending weight of a patch: 1 in the centre, raised-cosine ramps over `overlap` px at the edges."""
    w = np.ones(size, np.float32)
    if overlap > 0:
        rise = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, overlap, endpoint=False, dtype=np.float32))
        w[:overlap] = rise; w[-overlap:] = rise[::-1]
    return np.outer(w, w).astype(np.float32)


def patch_starts(dim: int, patch: int, overlap: int) -> list:
    step = patch - overlap
    return sorted(set(list(range(0, dim - patch, step)) + [dim - patch]))


def predict_plane(net, device, three_planes: np.ndarray, window: np.ndarray) -> np.ndarray:
    """vDAPI of the middle plane of a (3, n, n) normalised HT stack, patch-wise with blending."""
    n = three_planes.shape[1]; starts = patch_starts(n, PATCH, PATCH_OVERLAP)
    acc = np.zeros((n, n), np.float32); wsum = np.zeros((n, n), np.float32)
    with torch.no_grad():
        for y in starts:
            for x in starts:
                a = np.zeros((3, PATCH, PATCH), np.float32); c = three_planes[:, y:y + PATCH, x:x + PATCH]; a[:, :c.shape[1], :c.shape[2]] = c
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = torch.sigmoid(net(torch.tensor(a[None], device=device)).float())[0, 0].cpu().numpy()
                hh, ww = min(PATCH, n - y), min(PATCH, n - x)
                acc[y:y + hh, x:x + ww] += (o * window)[:hh, :ww]; wsum[y:y + hh, x:x + ww] += window[:hh, :ww]
    return acc / np.maximum(wsum, 1e-9)


def vdapi_roi(net, device, tcf_path: str, row0: int, col0: int, size: int, za: int, zb: int, log=print) -> dict:
    """vDAPI of the crop with origin (row0, col0) (0.313 um grid of the field), side `size`, FL planes za..zb.
    Returns vdapi_fl (FL planes, registered), iso_norm (isotropic normalised volume for StarDist) and the registration numbers."""
    n_planes = zb - za + 1
    with h5py.File(tcf_path, "r") as f:
        g = ht_fl_geometry(f); s_ = g["ht_per_fl_px"]
        PAD = 48
        hy0 = int(np.floor((2 * row0 + 0.5) / s_ - 0.5)) - PAD; hx0 = int(np.floor((2 * col0 + 0.5) / s_ - 0.5)) - PAD
        hn = int(np.ceil(2 * size / s_)) + 2 * PAD
        k0 = max(int(np.floor(ht_plane_of_fl_plane(g, za))) - 7, 0); k1 = min(int(np.ceil(ht_plane_of_fl_plane(g, zb))) + 7, g["ht_nz"] - 1)
        ht = f["Data/3D/000000"][k0:k1 + 1, hy0:hy0 + hn, hx0:hx0 + hn].astype(np.float32)
        dapi = np.stack([bin2(p) for p in f["Data/3DFL/CH0/000000"][za:zb + 1, 2 * row0:2 * (row0 + size), 2 * col0:2 * (col0 + size)].astype(np.float32)])
    # 1. vDAPI on every HT plane (the first and last plane lack a neighbour and stay 0)
    ht_norm = np.clip((ht - (HT_BACKGROUND - 350)) / 500, 0, 1); vd = np.zeros_like(ht_norm); window = raised_cosine_window(PATCH, PATCH_OVERLAP)
    for z in range(1, len(ht_norm) - 1):
        vd[z] = predict_plane(net, device, ht_norm[z - 1:z + 2], window)

    # 2. resampling onto FL planes (fractional plane list), with an xy shift (HT px) and a depth shift (HT planes)
    rows_full = 2 * (row0 + np.arange(size)) + 0.5                                  # FL full-res coordinate of each 0.313 um pixel centre
    def resample(fl_planes, dy, dx, dz):
        ky = (rows_full + 0.5) / s_ - 0.5 - hy0 + dy; kx = (2 * (col0 + np.arange(size)) + 1.0) / s_ - 0.5 - hx0 + dx
        KY, KX = np.meshgrid(ky, kx, indexing="ij"); out = []
        for zf in fl_planes:
            t = ht_plane_of_fl_plane(g, zf) + dz - k0; a = int(np.clip(np.floor(t), 1, len(vd) - 2)); b = min(a + 1, len(vd) - 2); w = float(np.clip(t - a, 0, 1))
            out.append((1 - w) * ndi.map_coordinates(vd[a], [KY, KX], order=1, mode="nearest") + w * ndi.map_coordinates(vd[b], [KY, KX], order=1, mode="nearest"))
        return np.stack(out).astype(np.float32)

    # 3. registration to the DAPI fluorescence
    fl_planes = np.arange(za, zb + 1).astype(float); v0 = resample(fl_planes, 0, 0, 0)
    shift, _, _ = phase_cross_correlation(dapi.max(0), v0.max(0), upsample_factor=10)
    dy, dx = -shift[0] * 2 / s_, -shift[1] * 2 / s_                                   # 0.313 um px -> HT px
    xy_rejected = bool(np.hypot(dy, dx) > 20)
    if xy_rejected:
        dy = dx = 0.0
    textured = np.argsort(dapi.reshape(n_planes, -1).std(1))[::-1][:12]
    score = lambda dz: float(np.mean([np.corrcoef(a.ravel(), dapi[z].ravel())[0, 1] for a, z in zip(resample(fl_planes[textured], dy, dx, dz), textured)]))
    grid = np.arange(-4, 4.01, 0.25); scores = np.array([score(v) for v in grid]); dz = float(grid[int(np.argmax(scores))])
    vdapi_fl = resample(fl_planes, dy, dx, dz)

    # 4. isotropic grid for 3D segmentation
    n_iso = int(np.floor((zb - za) * FL_PLANE_UM / BIN_PIXEL_UM)) + 1
    iso = resample(za + np.arange(n_iso) * BIN_PIXEL_UM / FL_PLANE_UM, dy, dx, dz)
    lo, hi = np.percentile(iso, [1, 99.8]); iso_norm = np.clip((iso - lo) / (hi - lo + 1e-9), 0, 1.5).astype(np.float32)
    reg = dict(dy_htpx=dy, dx_htpx=dx, xy_rejected=xy_rejected, dz_htplanes=dz, r_vdapi_dapi=float(scores.max()), r_dz0=score(0.0))
    log(f"  vDAPI registered: dy {dy:+.1f} dx {dx:+.1f} HT px{' (rejected)' if xy_rejected else ''}, dz {dz:+.2f} HT planes, r {scores.max():.3f}")
    return dict(vdapi_fl=vdapi_fl, iso_norm=iso_norm, registration=reg)
