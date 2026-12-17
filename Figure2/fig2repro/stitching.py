"""HT-based registration of the nine fields in x, y and z (the stitched frame of Fig. 2d and Fig. 2g left).

Starting point: the stage positions (Info/Tile X, Y in mm; +X = image right, +Y = image up), which are within ~20 um of the truth.
xy per adjacent pair (12 pairs of the 3 x 3 mosaic, ~115 um overlap):
    normalized cross-correlation (NCC) of the HT projections in the overlap, background removed by a Gaussian high-pass
    (sigma 64 full-res px); exhaustive search of +-30 px at 8 x binning (+-37 um), then +-3 px at 2 x with a parabolic sub-pixel fit.
z per pair: NCC of the six most textured 256 x 256 px HT sub-volumes of the overlap (2 x binned, high-passed in xy), for depth shifts
    of -12..+12 HT planes, summed over the sub-volumes; parabolic sub-plane fit.
Field positions: least squares over all pairs separately for y, x and z (loop-closure residuals <= 0.13 um in xy, 0.18 um in z).
The mean field corner is placed at config.STITCHED_FRAME_MEAN_CORNER_UM, and the mean z offset is 0.
"""
import json

import h5py
import numpy as np
from scipy import ndimage as ndi

from .config import FIELDS, STITCHED_FRAME_MEAN_CORNER_UM
from .tcf_io import attr

HT_N = 12910                                            # HT projection size (px of 0.155 um)


def stage_layout_um(metas: dict, ht_pixel_um: float) -> np.ndarray:
    """Field corner (row, col) in um from the stage position: column grows with stage X, row grows with decreasing stage Y."""
    X = np.array([metas[f]["stage_mm"]["X"] for f in FIELDS]) * 1000
    Y = np.array([metas[f]["stage_mm"]["Y"] for f in FIELDS]) * 1000
    return np.c_[Y.max() - Y, X - X.min()]


def _highpassed_ht(ht_mip: np.ndarray, binning: int) -> np.ndarray:
    n = HT_N // binning * binning
    a = np.asarray(ht_mip[:n, :n], np.float32).reshape(n // binning, binning, n // binning, binning).mean((1, 3))
    return a - ndi.gaussian_filter(a, 64 / binning)


def _overlap_slices(n: int, d):
    """Slices of image A and image B that overlap when B's corner sits at A's corner + d (pixels)."""
    return ((slice(max(0, d[0]), min(n, n + d[0])), slice(max(0, d[1]), min(n, n + d[1]))),
            (slice(max(0, -d[0]), min(n, n - d[0])), slice(max(0, -d[1]), min(n, n - d[1]))))


def _ncc(A, B, d, edge=3) -> float:
    (ys, xs), (yd, xd) = _overlap_slices(A.shape[0], d)
    return np.corrcoef(A[ys, xs][edge:-edge, edge:-edge].ravel(), B[yd, xd][edge:-edge, edge:-edge].ravel())[0, 1]


def _parabola_peak(r) -> float:
    """Sub-sample offset of the maximum of three samples (0 if the samples are not a proper peak)."""
    if not (np.isfinite(r).all() and r[0] + r[2] - 2 * r[1] < 0):
        return 0.0
    return 0.5 * (r[0] - r[2]) / (r[0] + r[2] - 2 * r[1])


def register_fields(ht_mips: dict, tcf_paths: dict, metas: dict, log=print) -> dict:
    """ht_mips: field -> HT projection; tcf_paths: field -> TCF file. Returns the layout dict (pos_um = field corner (row, col) in um,
    z_um = depth origin offset in um, residuals, per-pair results)."""
    with h5py.File(tcf_paths[FIELDS[0]], "r") as f:
        HR, HZ = attr(f["Data/2DMIP"], "ResolutionX"), attr(f["Data/3D"], "ResolutionZ")
    P0 = stage_layout_um(metas, HR)
    # adjacent pairs: overlap along one axis (offset < 300 um), one field step (1500-2300 um) along the other
    pairs = [(i, j) for i in range(9) for j in range(i + 1, 9)
             if np.sort(np.abs(P0[j] - P0[i]))[0] < 300 and 1500 < np.sort(np.abs(P0[j] - P0[i]))[1] < 2300]
    S8 = {f: _highpassed_ht(ht_mips[f], 8) for f in FIELDS}
    S2 = {f: _highpassed_ht(ht_mips[f], 2) for f in FIELDS}
    results = []
    for i, j in pairs:
        a, b = FIELDS[i], FIELDS[j]
        # ---- xy: coarse exhaustive search at 8 x, refinement at 2 x
        d8 = np.rint((P0[j] - P0[i]) / (8 * HR)).astype(int); R = 30
        G = np.array([[_ncc(S8[a], S8[b], d8 + [dy, dx]) for dx in range(-R, R + 1)] for dy in range(-R, R + 1)])
        k = np.unravel_index(np.nanargmax(G), G.shape); d2 = (d8 + np.array(k) - R) * 4
        G2 = np.array([[_ncc(S2[a], S2[b], d2 + [dy, dx], 10) for dx in range(-3, 4)] for dy in range(-3, 4)])
        ky, kx = np.unravel_index(np.nanargmax(G2), G2.shape)
        sy = _parabola_peak(G2[ky - 1:ky + 2, kx]) if 0 < ky < 6 else 0.0
        sx = _parabola_peak(G2[ky, kx - 1:kx + 2]) if 0 < kx < 6 else 0.0
        dxy_um = (d2 + np.array([ky, kx]) - 3 + [sy, sx]) * 2 * HR                 # corner of b minus corner of a
        # ---- z: NCC of textured HT sub-volumes at the refined xy offset
        dq = np.rint(dxy_um / HR).astype(int); (ys, xs), _ = _overlap_slices(HT_N, dq)
        overlap8 = S8[a][ys.start // 8: ys.stop // 8, xs.start // 8: xs.stop // 8]
        texture = ndi.uniform_filter(overlap8 ** 2, 32)[16:-16, 16:-16]
        places = []
        for _ in range(6):                                                        # six most textured, non-overlapping places
            p = np.unravel_index(np.argmax(texture), texture.shape); places.append(p)
            texture[max(0, p[0] - 40):p[0] + 40, max(0, p[1] - 40):p[1] + 40] = -1
        ncc_sum = np.zeros(25)
        with h5py.File(tcf_paths[a], "r") as fa, h5py.File(tcf_paths[b], "r") as fb:
            for p in places:
                r0 = int(np.clip(ys.start + (p[0] + 16) * 8 - 128, 0, HT_N - 256)); c0 = int(np.clip(xs.start + (p[1] + 16) * 8 - 128, 0, HT_N - 256))
                rb, cb = r0 - dq[0], c0 - dq[1]
                if not (0 <= rb <= HT_N - 256 and 0 <= cb <= HT_N - 256):
                    continue
                A = fa["Data/3D/000000"][:, r0:r0 + 256, c0:c0 + 256].astype(np.float32).reshape(-1, 128, 2, 128, 2).mean((2, 4))
                B = fb["Data/3D/000000"][:, rb:rb + 256, cb:cb + 256].astype(np.float32).reshape(-1, 128, 2, 128, 2).mean((2, 4))
                A -= ndi.gaussian_filter(A, (0, 8, 8)); B -= ndi.gaussian_filter(B, (0, 8, 8)); n = A.shape[0]
                for s in range(-12, 13):                                          # plane p of b matches plane p + s of a
                    pa, pb = A[max(0, s):n + min(0, s)], B[max(0, -s):n - max(0, s)]
                    ncc_sum[s + 12] += np.corrcoef(pa[2:-2].ravel(), pb[2:-2].ravel())[0, 1]
        ncc_sum /= len(places); kz = int(np.argmax(ncc_sum))
        dz_um = (kz - 12 + (_parabola_peak(ncc_sum[kz - 1:kz + 2]) if 0 < kz < 24 else 0.0)) * HZ
        results.append(dict(a=a, b=b, i=i, j=j, d_stage=(P0[j] - P0[i]).tolist(), d_new=dxy_um.tolist(), r_xy=float(np.nanmax(G2)),
                            dz_um=float(dz_um), r_z=float(ncc_sum[kz]), z_profile=[round(float(v), 3) for v in ncc_sum]))
        log(f"{a}-{b}: offset {np.round(dxy_um, 2)} um (r {np.nanmax(G2):.3f}), dz {dz_um:+.2f} um (r {ncc_sum[kz]:.3f})")

    def solve(values):
        A = np.zeros((len(results) + 1, 9)); b = np.zeros(len(results) + 1)
        for k, q in enumerate(results):
            A[k, q["j"]], A[k, q["i"]] = 1, -1; b[k] = values[k]
        A[-1, :] = 1                                                              # gauge: positions sum to 0
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        return x, A[:-1] @ x - b[:-1]
    py, ey = solve([q["d_new"][0] for q in results]); px, ex = solve([q["d_new"][1] for q in results]); pz, ez = solve([q["dz_um"] for q in results])
    pos = np.c_[py, px]; pos += np.array(STITCHED_FRAME_MEAN_CORNER_UM) - pos.mean(0)
    stage_z = np.array([metas[f]["stage_mm"]["Z"] for f in FIELDS]) * 1000
    layout = dict(field_um=HT_N * HR, pos_um=pos.tolist(), z_um=(pz - pz.mean()).tolist(), stage_z_um=(stage_z - stage_z.mean()).tolist(),
                  resid_y=ey.tolist(), resid_x=ex.tolist(), resid_z=ez.tolist(), pairs=results, fields=FIELDS)
    log(f"loop-closure residual (max): y {abs(ey).max():.2f}, x {abs(ex).max():.2f}, z {abs(ez).max():.2f} um")
    return layout


def save_layout(layout: dict, path):
    with open(path, "w") as f:
        json.dump(layout, f, indent=1)
