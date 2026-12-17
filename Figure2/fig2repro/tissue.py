"""Tissue mask of every field at 2.5 um (16 x binned) resolution.

Glass has neither collagen (FITC) nor nuclei (DAPI), so tissue = log(FITC) + log(DAPI) above one Otsu threshold shared by all fields
(both maps smoothed with a 2 px Gaussian); small specks (< 200 px) are removed and small holes (< 400 px) filled.
"""
import numpy as np
from skimage.filters import gaussian, threshold_otsu
from skimage.morphology import remove_small_holes, remove_small_objects
from skimage.transform import downscale_local_mean

from .config import FL_FULL_PX, BIN_PX
from .flatfield import gain_row


def corrected_fitc_bin2(fitc_mip: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """FITC projection binned 2 x 2 (0.313 um) and divided by the tile flat field."""
    binned = downscale_local_mean(np.asarray(fitc_mip[:FL_FULL_PX, :FL_FULL_PX], np.float32), (2, 2))
    return binned / gain_row(gain, binned.shape[1], 2)


def tissue_masks_16x(fitc_mips: dict, dapi_mips: dict, gain: np.ndarray) -> tuple[dict, float]:
    """field -> boolean tissue mask on the 16 x binned grid (798 x 798 px of 2.5 um); also returns the shared threshold."""
    score = {}
    for field in fitc_mips:
        fitc16 = corrected_fitc_bin2(fitc_mips[field], gain)[::8, ::8]
        dapi16 = downscale_local_mean(np.asarray(dapi_mips[field][:FL_FULL_PX, :FL_FULL_PX], np.float32), (16, 16))
        score[field] = np.log1p(gaussian(fitc16, 2)) + np.log1p(gaussian(dapi16, 2))
    threshold = threshold_otsu(np.concatenate([v.ravel() for v in score.values()]))
    masks = {f: remove_small_holes(remove_small_objects(s > threshold, 200), 400) for f, s in score.items()}
    return masks, float(threshold)


def upsample_mask_to_bin_grid(mask16: np.ndarray) -> np.ndarray:
    """16 x binned tissue mask -> the 0.313 um analysis grid (6384 x 6384)."""
    return np.kron(mask16, np.ones((8, 8), bool))[:BIN_PX, :BIN_PX]
