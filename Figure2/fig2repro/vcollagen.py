"""HT-derived collagen (vCollagen) planes of a ROI crop, used only as the background of the Fig. 2e plane panels.

Network: a small U-Net (4 levels, 32-256 channels) predicting in-range CBP (FITC) from three consecutive HT planes, fine-tuned on this scan
(train TP01, TP03-TP08; validation TP09; test TP02 crop). Weights: data/checkpoints/vcollagen_unet_finetuned.pt.
Input: each HT plane normalised to its own 0.5-99.5 percentiles; output: sigmoid probability. Predicted on the HT crop of the ROI and
resampled to the FL planes on the 0.313 um grid. HT -> FL registration per ROI: xy = phase correlation of the vCollagen and FITC
projections (rejected if > 20 HT px); depth = shift (-4..+4 HT planes, step 0.25) maximising the mean per-plane correlation with FITC.
"""
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

from .config import ROI_CROP_PX, ROI_MARGIN_PX
from .tcf_io import ht_fl_geometry, ht_plane_of_fl_plane, read_fl_planes


class UNet(nn.Module):
    """Plain U-Net: 3 input planes -> 1 logit."""
    def __init__(self, cin=3, ch=(32, 64, 128, 256)):
        super().__init__()
        block = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(True),
                                           nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(True))
        self.down = nn.ModuleList(); a = cin
        for c in ch:
            self.down.append(block(a, c)); a = c
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, stride=2) for i in range(len(ch) - 1, 0, -1)])
        self.dec = nn.ModuleList([block(ch[i - 1] * 2, ch[i - 1]) for i in range(len(ch) - 1, 0, -1)])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else Fn.max_pool2d(x, 2)); skips.append(x)
        for u, d, k in zip(self.up, self.dec, reversed(skips[:-1])):
            x = d(torch.cat([u(x), k], 1))
        return self.head(x)


def vcollagen_roi(checkpoint, device, tcf_path: str, row0: int, col0: int, za: int, n_planes: int, log=print):
    """vCollagen on FL planes za..za+n_planes-1 of the 150 um crop with origin (row0, col0). Returns (planes, registration dict)."""
    S, M = ROI_CROP_PX, ROI_MARGIN_PX
    net = UNet().to(device); net.load_state_dict(torch.load(str(checkpoint), map_location=device, weights_only=False)); net.eval()
    with h5py.File(tcf_path, "r") as f:
        g = ht_fl_geometry(f); s_ = g["ht_per_fl_px"]; PAD = 48
        hy0 = int(np.floor((2 * row0 + 0.5) / s_ - 0.5)) - PAD; hx0 = int(np.floor((2 * col0 + 0.5) / s_ - 0.5)) - PAD; hn = int(np.ceil(2 * S / s_)) + 2 * PAD
        kz = ht_plane_of_fl_plane(g, np.arange(za, za + n_planes))                    # HT plane of every FL plane (before the depth shift)
        k0, k1 = max(int(np.floor(kz.min())) - 6, 0), min(int(np.ceil(kz.max())) + 6, g["ht_nz"] - 1)
        kb = max(k0 - 1, 0); ht = f["Data/3D/000000"][kb:k1 + 2, hy0:hy0 + hn, hx0:hx0 + hn].astype(np.float32)
    pnorm = lambda a: np.clip((a - np.percentile(a, 0.5)) / (np.percentile(a, 99.5) - np.percentile(a, 0.5) + 1e-6), 0, 1)
    planes = np.stack([pnorm(p) for p in ht]); vcol = np.zeros((len(planes), hn, hn), np.float32); pad = (-hn) % 16
    with torch.no_grad():
        for k in range(1, len(planes) - 1):
            a = np.pad(planes[k - 1:k + 2], ((0, 0), (0, pad), (0, pad)), mode="reflect")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vcol[k] = torch.sigmoid(net(torch.tensor(a[None], device=device)).float())[0, 0].cpu().numpy()[:hn, :hn]
    del net; torch.cuda.empty_cache()
    rows_full = 2 * (row0 + np.arange(S)) + 0.5; cols_full = 2 * (col0 + np.arange(S)) + 0.5

    def resample(dy, dx, dz, planes_sel=None):
        ky = (rows_full + 0.5) / s_ - 0.5 - hy0 + dy; kx = (cols_full + 0.5) / s_ - 0.5 - hx0 + dx; KY, KX = np.meshgrid(ky, kx, indexing="ij"); out = []
        for z in (range(n_planes) if planes_sel is None else planes_sel):
            t = kz[z] + dz - kb; a = int(np.clip(np.floor(t), 1, len(vcol) - 2)); b = min(a + 1, len(vcol) - 2); w = float(np.clip(t - a, 0, 1))
            out.append((1 - w) * ndi.map_coordinates(vcol[a], [KY, KX], order=1, mode="nearest") + w * ndi.map_coordinates(vcol[b], [KY, KX], order=1, mode="nearest"))
        return np.stack(out)

    fitc = read_fl_planes(tcf_path, "fitc", za, za + n_planes - 1, row0 - M, col0 - M, S + 2 * M)[:, M:M + S, M:M + S]
    shift, _, _ = phase_cross_correlation(fitc.max(0), resample(0, 0, 0).max(0), upsample_factor=10)
    dy, dx = -shift[0] * 2 / s_, -shift[1] * 2 / s_
    if np.hypot(dy, dx) > 20:
        log(f"  vCollagen: xy shift {dy:+.1f}, {dx:+.1f} HT px rejected (> 20 px) -> 0"); dy = dx = 0.0
    textured = np.argsort(fitc.reshape(n_planes, -1).std(1))[::-1][:12]
    score = lambda dz: float(np.mean([np.corrcoef(v.ravel(), fitc[z].ravel())[0, 1] for v, z in zip(resample(dy, dx, dz, textured), textured)]))
    grid = np.arange(-4, 4.01, 0.25); scores = np.array([score(v) for v in grid]); dz = float(grid[int(np.argmax(scores))])
    log(f"  vCollagen: dy {dy:+.1f} dx {dx:+.1f} HT px, dz {dz:+.2f} HT planes, r(vCollagen, FITC) {scores.max():.3f}")
    return resample(dy, dx, dz).astype(np.float32), dict(dy=dy, dx=dx, dz=dz, r=float(scores.max()))
