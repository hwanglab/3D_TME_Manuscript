"""FITC tile flat field.

Each field is acquired as 7 x 7 camera tiles. Inside every tile the FITC signal rises ~2.7 x from left to right (the ramp is along x only;
folded-profile variance 0.135 along x vs 0.008 along y). The ramp is estimated once for all fields:
  1. FITC projection binned 8 x 8 (1.25 um), log(1 + I), glass (log I < log 31) ignored;
  2. per column, the median over tissue pixels -> an x profile; the slow trend is removed with a running mean of one tile pitch;
  3. the detrended profile is folded by the tile pitch (237.25 px at 8 x = 1898 full-resolution px) into 64 phase bins;
  4. median over the nine fields, circular Gaussian smoothing (1 bin), exponentiated -> multiplicative gain per phase bin (mean 1).
A FITC image is corrected by dividing every column by the gain of its phase.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.transform import downscale_local_mean

from .config import FL_FULL_PX

TILE_PITCH_PX_AT_8X = 237.25         # acquisition tile pitch in 8 x binned px
N_PHASE_BINS = 64


def estimate_fitc_flat_field(fitc_mips: dict) -> tuple[np.ndarray, dict]:
    """fitc_mips: field -> full-resolution FITC projection. Returns (gain per phase bin, QC dict)."""
    profiles = []
    for field, mip in fitc_mips.items():
        log_img = np.log1p(downscale_local_mean(np.asarray(mip[:FL_FULL_PX, :FL_FULL_PX], np.float32), (8, 8)))
        is_tissue = log_img > np.log1p(30)                                         # skip empty glass
        prof = np.array([np.median(log_img[is_tissue[:, j], j]) if is_tissue[:, j].sum() > 50 else np.nan
                         for j in range(log_img.shape[1])])
        ok = ~np.isnan(prof)
        prof[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), prof[ok])  # fill glass-only columns
        prof = prof - ndi.uniform_filter1d(prof, int(TILE_PITCH_PX_AT_8X))        # remove the slow trend across the field
        phase = ((np.arange(prof.size) % TILE_PITCH_PX_AT_8X) / TILE_PITCH_PX_AT_8X * N_PHASE_BINS).astype(int)
        profiles.append(np.bincount(phase, prof, N_PHASE_BINS) / np.bincount(phase, minlength=N_PHASE_BINS))
    profiles = np.array(profiles)
    folded = ndi.gaussian_filter1d(np.median(profiles, 0), 1, mode="wrap")
    gain = np.exp(folded - folded.mean())
    qc = dict(min=float(gain.min()), max=float(gain.max()),
              mean_r_between_fields=float(np.mean(np.corrcoef(profiles)[np.triu_indices(len(profiles), 1)])))
    return gain, qc


def gain_row(gain: np.ndarray, width_px: int, binning: int) -> np.ndarray:
    """Gain of every column of an image of `width_px` columns sampled at `binning` x the full FL resolution, shape (1, width_px)."""
    x8 = np.arange(width_px) * (binning / 8)                                       # column position in 8 x binned px
    return gain[((x8 % TILE_PITCH_PX_AT_8X) / TILE_PITCH_PX_AT_8X * gain.size).astype(int) % gain.size][None, :]
