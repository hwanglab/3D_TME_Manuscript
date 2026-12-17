"""Reading TCF files (Tomocube HDF5 container: holotomography + 3D fluorescence of one field of view).

Layout of the datasets used here:
    Data/2DFLMIP/CH0|CH1|CH2/000000   fluorescence maximum-intensity projections (DAPI, FITC = collagen-binding peptide, TRITC = CD45)
    Data/3DFL/CH0|CH1|CH2/000000      fluorescence z-stacks (77 planes, 1.1875 um), 12770 x 12770 px of 0.157 um
    Data/2DMIP/000000                 HT (refractive index) maximum-intensity projection, 12910 x 12910 px of 0.155 um
    Data/3D/000000                    HT volume (78 planes, 0.898 um)
    Info/Tile                         stage position of the field (X, Y, Z in mm)
"""
import glob
import json
from pathlib import Path

import h5py
import numpy as np
from skimage.transform import downscale_local_mean

FL_CHANNEL = {"dapi": "CH0", "fitc": "CH1", "tritc": "CH2"}


def find_tcf(tcf_dir, field: str) -> str:
    """Path of the TCF file of one field (file names end in '.<field>.TCF'; the '_crop' test file is not matched)."""
    hits = glob.glob(str(Path(tcf_dir) / f"*.{field}.TCF"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected exactly one TCF for {field} in {tcf_dir}, found {hits}")
    return hits[0]


def attr(node, key: str) -> float:
    """TCF attributes are stored as 1-element arrays; return the scalar."""
    return float(np.asarray(node.attrs[key]).ravel()[0])


def extract_field_maps(tcf_path: str, out_dir: Path, field: str, overwrite: bool = False) -> dict:
    """Copy the 2D maps the analysis needs out of one TCF (contiguous reads only, ~1 min per field):
    FITC, DAPI and TRITC projections, the HT projection, and the stage position. Saved as <field>_<name>.npy + <field>_meta.json."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    meta_file = out_dir / f"{field}_meta.json"
    if meta_file.exists() and not overwrite:
        return json.loads(meta_file.read_text())
    with h5py.File(tcf_path, "r") as f:
        for name, channel in FL_CHANNEL.items():
            np.save(out_dir / f"{field}_{name}_mip.npy", f[f"Data/2DFLMIP/{channel}/000000"][()])
        np.save(out_dir / f"{field}_ht_mip.npy", f["Data/2DMIP/000000"][()])
        meta = dict(field=field,
                    stage_mm={k: attr(f["Info/Tile"], k) for k in ("X", "Y", "Z")},
                    fl_pixel_um=attr(f["Data/2DFLMIP"], "ResolutionX"),
                    ht_pixel_um=attr(f["Data/2DMIP"], "ResolutionX"))
    meta_file.write_text(json.dumps(meta, indent=1))
    return meta


def load_map(maps_dir: Path, field: str, name: str, mmap: bool = False) -> np.ndarray:
    """Load one extracted 2D map: name in {'fitc_mip', 'dapi_mip', 'tritc_mip', 'ht_mip'}."""
    return np.load(Path(maps_dir) / f"{field}_{name}.npy", mmap_mode="r" if mmap else None)


def bin2(image: np.ndarray) -> np.ndarray:
    """2 x 2 mean binning (full-resolution FL px -> 0.313 um analysis px)."""
    return downscale_local_mean(np.asarray(image, np.float32), (2, 2))


def read_fl_planes(tcf_path: str, channel: str, first_plane: int, last_plane: int, row0: int, col0: int, size: int) -> np.ndarray:
    """Fluorescence planes first_plane..last_plane (inclusive) of a square crop given on the BINNED grid
    (origin row0, col0 and side `size` in 0.313 um px); returned 2 x 2 binned, shape (planes, size, size)."""
    with h5py.File(tcf_path, "r") as h:
        stack = h[f"Data/3DFL/{FL_CHANNEL.get(channel, channel)}/000000"][first_plane:last_plane + 1,
                                                                          2 * row0:2 * (row0 + size), 2 * col0:2 * (col0 + size)].astype(np.float32)
    return np.stack([bin2(p) for p in stack])


def ht_fl_geometry(f: h5py.File) -> dict:
    """Pixel sizes and the depth relation between the HT volume and the FL stack of one TCF.
    The FL stack is centred at Data/3DFL/CH0 'OffsetZ'; HT planes start at depth 0. `fl_bottom_um` is the depth of the first FL plane edge."""
    ht, fl = f["Data/3D"], f["Data/3DFL"]
    g = dict(ht_dz=attr(ht, "ResolutionZ"), ht_dxy=attr(ht, "ResolutionX"), ht_nz=int(attr(ht, "SizeZ")),
             fl_dz=attr(fl, "ResolutionZ"), fl_dxy=attr(fl, "ResolutionX"), fl_nz=int(attr(fl, "SizeZ")))
    g["fl_bottom_um"] = attr(f["Data/3DFL/CH0"], "OffsetZ") - g["fl_nz"] * g["fl_dz"] / 2
    g["ht_per_fl_px"] = g["ht_dxy"] / g["fl_dxy"]                      # HT px size / full-res FL px size (~0.989)
    return g


def ht_plane_of_fl_plane(geom: dict, fl_plane):
    """Fractional HT plane index at the depth of (fractional) FL plane index `fl_plane` (plane centres)."""
    return (geom["fl_bottom_um"] + (np.asarray(fl_plane, float) + 0.5) * geom["fl_dz"]) / geom["ht_dz"] - 0.5
