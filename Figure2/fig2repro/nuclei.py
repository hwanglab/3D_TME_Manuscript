"""3D nucleus segmentation of a ROI from HT-derived DAPI.

1. StarDist 2D (pretrained '2D_versatile_fluo', probability 0.5, NMS 0.3) on every xy, xz and yz slice of the isotropic vDAPI volume
   (environment: the main one, TensorFlow).
2. u-Segment3D indirect method (Zhou et al., Nat Methods 2025) fuses the three label stacks into 3D nuclei, and a marker-controlled watershed
   splits merged nuclei (vDAPI smoothed sigma 1.0 / 0.5 um in z / xy, h-maxima h = 0.1, pieces >= 40 um3). This step runs in the
   u-Segment3D conda environment through `useg3d_worker.py` (subprocess), because u-Segment3D's dependencies conflict with TensorFlow.
"""
import os
import subprocess
from pathlib import Path

import numpy as np

_STARDIST = None


def stardist_model():
    global _STARDIST
    if _STARDIST is None:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
        for gpu in tf.config.list_physical_devices("GPU"):           # do not reserve the whole GPU (PyTorch runs in the same process)
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass
        from stardist.models import StarDist2D
        from .config import Paths
        bundled = Paths().data_dir / "stardist"                       # weights shipped with the repository (no internet needed)
        if (bundled / "2D_versatile_fluo" / "weights_best.h5").exists():
            _STARDIST = StarDist2D(None, name="2D_versatile_fluo", basedir=str(bundled))
        else:                                                         # fall back to the StarDist model zoo (downloads once)
            _STARDIST = StarDist2D.from_pretrained("2D_versatile_fluo")
    return _STARDIST


def stardist_orthogonal_views(iso_norm: np.ndarray) -> dict:
    """StarDist 2D label stacks of the xy, xz and yz slices of an isotropic (z, y, x) volume (each stack in its slicing order)."""
    model = stardist_model()
    seg = lambda vol: np.stack([model.predict_instances(p, prob_thresh=0.5, nms_thresh=0.3, verbose=False)[0] for p in vol]).astype(np.int32)
    return dict(labels_xy=seg(iso_norm), labels_xz=seg(iso_norm.transpose(1, 0, 2)), labels_yz=seg(iso_norm.transpose(2, 0, 1)))


def run_useg3d(useg3d_python: Path, orthoview_file: Path, label_file: Path, log=print):
    """Run the u-Segment3D + watershed step in its own environment; writes label_file (npz with 'useg' and 'labels')."""
    worker = Path(__file__).with_name("useg3d_worker.py")
    # The worker runs in another conda environment. Do not let it inherit settings of this (Jupyter) process:
    # a notebook kernel sets MPLBACKEND to its inline backend, which the worker's matplotlib rejects, and a
    # PYTHONPATH pointing at this environment's packages would mix the two environments.
    env = {k: v for k, v in os.environ.items() if k not in ("MPLBACKEND", "PYTHONPATH", "PYTHONHOME")}
    env["MPLBACKEND"] = "Agg"
    proc = subprocess.run([str(useg3d_python), str(worker), str(orthoview_file), str(label_file)],
                          capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"u-Segment3D worker failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
    log("  " + proc.stdout.strip().splitlines()[-1])
