"""Paths and physical constants shared by every stage.

Every path can be overridden with an environment variable (for example `FIG2_TCF_DIR=/data/tcf jupyter lab`), by passing it to
`Paths(...)`, or by editing the defaults below. All lab-share locations hang off `SHARE_ROOT`, defined once below: on another
machine change that one line (or set FIG2_SHARE_ROOT). The pipeline writes only to `WORK_DIR` and `OUTPUT_DIR`;
`python -m fig2repro.download` writes the downloaded TCF files and weights into `tcf_dir`, `s009_tcf_dir` and `data_dir/checkpoints`.
See README, 'Configuring paths (config.py)'.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]          # .../Figure2/code (the repository root)


def _env_path(name: str, default) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser()


# Root of the lab network share. Every default path to raw data or reference files on the share is built from this one value.
SHARE_ROOT = _env_path("FIG2_SHARE_ROOT", "/media/hwangt_share")

# BioImage Archive study with the raw TCF files and the network weights (fig2repro/download.py, README 'Data').
# Empty until the study is released; then set it here once, e.g. "S-BIAD1234" (or set FIG2_BIA_ACCESSION).
BIA_ACCESSION = os.environ.get("FIG2_BIA_ACCESSION", "")


@dataclass
class Paths:
    """All input and output locations of the pipeline."""
    # raw data: the nine 102 GB TCF files stay where the microscope wrote them
    tcf_dir: Path = field(default_factory=lambda: _env_path("FIG2_TCF_DIR", SHARE_ROOT / "HT_Data/Dongjoo/GC351_post_entire"))
    # Fig. 2b: the S009 field of the GC351 rescan after de-crosslinking (one TCF; HT + DAPI / CBP / CD45 fluorescence)
    s009_tcf_dir: Path = field(default_factory=lambda: _env_path("FIG2_S009_TCF_DIR", SHARE_ROOT / "HT_Data/Dongjoo/GC351_rescan_after decross"))
    # Fig. 2b QC only: files of the original S009 notebook run (11s, 2026-11-05), read by immune_collagen_s009.compare_with_reference();
    # the comparison is skipped when the folder is absent, so a run without lab-share access needs nothing here
    s009_reference_dir: Path = field(default_factory=lambda: _env_path(
        "FIG2_S009_REFERENCE_DIR", SHARE_ROOT / "Projects/3d_tumor_modeling/stomach/2.GC351_50um_FL_CBP_CD45/results/"
        "11m_cd45pos_vdapi_2026-11-01/S009_notebook_run_v4_2026-11-05"))
    # small inputs that ship with the repository (ROI table, display ranges, region labels, network weights, CT-FIRE parameters)
    data_dir: Path = field(default_factory=lambda: _env_path("FIG2_DATA_DIR", CODE_DIR / "data"))
    # large intermediate files (projections, CT-FIRE tiles and output, skeletons, label volumes); ~40 GB, local disk recommended
    work_dir: Path = field(default_factory=lambda: _env_path("FIG2_WORK_DIR", Path.home() / "fig2_repro_work"))
    # final tables and figure panels
    output_dir: Path = field(default_factory=lambda: _env_path("FIG2_OUTPUT_DIR", CODE_DIR / "outputs"))
    # CT-FIRE (CurveAlign 6.0 Beta2 command-line build for Linux) and the MATLAB Runtime R2023b it needs
    curvealign_dir: Path = field(default_factory=lambda: _env_path(
        "FIG2_CURVEALIGN_DIR", Path.home() / "tools/curvealign/cl/CurveAlign6.0Beta2_command-Line_Linux64_MATLAB2023b_20250324build"))
    matlab_runtime_dir: Path = field(default_factory=lambda: _env_path("FIG2_MCR_DIR", Path.home() / "tools/MCR/R2023b"))
    # python interpreter of the conda environment that has u-Segment3D installed (see README)
    useg3d_python: Path = field(default_factory=lambda: _env_path("FIG2_USEG3D_PYTHON", Path.home() / "miniconda3/envs/u_Segment3D_env/bin/python"))

    def make_dirs(self):
        for p in (self.work_dir, self.output_dir, self.output_dir / "figures", self.output_dir / "tables"):
            p.mkdir(parents=True, exist_ok=True)
        return self

    # ---- convenience sub-folders of the work directory
    @property
    def maps_dir(self) -> Path:            # 2D maps extracted from the TCF files (step 1)
        return self.work_dir / "field_maps"

    @property
    def ctfire_mip_dir(self) -> Path:      # CT-FIRE tiles + output on the FITC projection (step 3)
        return self.work_dir / "ctfire_mip"

    @property
    def ctfire_planes_dir(self) -> Path:   # CT-FIRE tiles + output on every z plane (step 4)
        return self.work_dir / "ctfire_planes"

    @property
    def skeleton3d_dir(self) -> Path:      # per-field 3D skeletons (step 5)
        return self.work_dir / "field_skeleton3d"

    @property
    def stitched_dir(self) -> Path:        # layout + stitched branch graphs (steps 6-7)
        return self.work_dir / "stitched"

    @property
    def s009_dir(self) -> Path:            # Fig. 2b: S009 predictions, registration, nuclei (step 0b)
        return self.work_dir / "s009_panel_b"

    @property
    def nuclei_dir(self) -> Path:          # vDAPI crops, StarDist / u-Segment3D label volumes (step 9)
        return self.work_dir / "nuclei"


# ----------------------------------------------------------------------------------------------------------------------
# Fields and physical constants of the GC351 post-Xenium scan (read from the TCF attributes and fixed for all fields)
# ----------------------------------------------------------------------------------------------------------------------
FIELDS = [f"TP0{k}" for k in range(1, 10)]               # the nine fields of view (3 x 3 mosaic)

FL_PIXEL_UM = 0.15661411                                 # fluorescence (FL) pixel size at full resolution
BIN_PIXEL_UM = 2 * FL_PIXEL_UM                           # every analysis grid is the FL grid binned 2 x 2 (0.313 um)
FL_PLANE_UM = 1.1875                                     # FL z step (77 planes)
FL_FULL_PX = 12768                                       # FL images are cropped to this size (multiple of 16)
BIN_PX = FL_FULL_PX // 2                                 # 6384 px binned grid of one field

WINDOW_PX = 160                                          # 50 um analysis window on the binned grid (160 x 0.313 um)
ROI_CROP_PX = 480                                        # 150 um ROI crop (3 x 3 windows, centred on the ROI window)
ROI_MARGIN_PX = 64                                       # 20 um margin around a ROI crop for nucleus segmentation / contact

CTFIRE_TILE_CORE_PX = 1024                               # CT-FIRE tile = 1024 px core + 128 px margin on every side
CTFIRE_TILE_MARGIN_PX = 128
CTFIRE_MIN_FIBER_PX = 30                                 # CT-FIRE default LL1: fibers of <= 30 px (9.4 um) are discarded

BRANCH_MIN_LENGTH_UM = 3.0                               # branches shorter than this are not used for straightness
DEPTH_SMOOTHING_UM = 3.0                                 # sigma (um of xy arc length) of the depth smoothing along 3D branches
CONTACT_DISTANCE_UM = 2.0                                # nucleus "touches" collagen when its surface is <= 2 um from a fiber centre line
CD45_RING_UM = 1.6                                       # width of the perinuclear ring scored for CD45

# Column order of the CT-FIRE vertex table `data.Xa`: Xa[:, 1] is the image row and Xa[:, 0] the column
# (checked by overlaying the traced fibers on tile TP06_0000_2048).
CTFIRE_XA_ROW_COL = [1, 0]

# Global frame of the stitched tissue: the mean field corner position (um). The value is the mean corner of the first,
# stage-based layout of the original analysis; it only fixes where (0, 0) of the stitched canvas lies, which matters for
# the 500 um bootstrap blocks (block = floor(position / 500 um)). Relative field positions are measured in step 6.
STITCHED_FRAME_MEAN_CORNER_UM = (1886.0185447682961, 1884.7092003871965)


# ----------------------------------------------------------------------------------------------------------------------
# Inputs a run from scratch needs (checked by the setup cell of the notebook before anything is computed)
# ----------------------------------------------------------------------------------------------------------------------
REQUIRED_DATA_FILES = [
    "rois.csv", "rois_ed2b.csv", "region_windows_50um.csv", "fiber_depth_planes.csv",       # ROI table, region labels, fiber depth
    "display_ranges/FITC_threshold.txt", "display_ranges/TRITC_threshold.txt",              # display ranges of the original viewer
    "ctfire/CTFP_cluster.txt",                                                               # CT-FIRE parameters
    "checkpoints/vdapi_unext_finetuned.pt", "checkpoints/vcollagen_unet_finetuned.pt",       # vDAPI / vCollagen (Fig. 2e, f, h)
    "checkpoints/s009_vdapi_base_unext.pt", "checkpoints/s009_virtual_cd45_unext.pt", "checkpoints/s009_virtual_cbp_unet.pt",  # Fig. 2b
    "stardist/2D_versatile_fluo/weights_best.h5", "stardist/2D_versatile_fluo/config.json",  # StarDist (nuclei)
    "he/HE_section_ed2b.png",                                                                # H&E image (Extended Data Fig. 2-b a)
]


def check_inputs(paths: "Paths") -> list:
    """Return a list of problems (empty = everything a run from the raw TCF files needs is in place)."""
    from .tcf_io import find_tcf
    problems = []
    fetch = "; download with: python -m fig2repro.download (README, 'Data')"
    for f in FIELDS:
        try:
            find_tcf(paths.tcf_dir, f)
        except Exception as e:                                       # noqa: BLE001 (report, do not stop at the first one)
            problems.append(f"TCF of field {f} not found in {paths.tcf_dir} ({e}){fetch}")
    if not list(Path(paths.s009_tcf_dir).glob("*.S009.TCF")):
        problems.append(f"S009 TCF (Fig. 2b) not found in {paths.s009_tcf_dir}{fetch}")
    problems += [f"missing data file {paths.data_dir / r}" + (fetch if r.endswith(".pt") else "")
                 for r in REQUIRED_DATA_FILES if not (paths.data_dir / r).exists()]
    if not (paths.curvealign_dir / "run_CurveAlign_CommandLine.sh").exists():
        problems.append(f"CurveAlign command-line build not found in {paths.curvealign_dir} (README, 'External tools')")
    if not paths.matlab_runtime_dir.exists():
        problems.append(f"MATLAB Runtime R2023b not found in {paths.matlab_runtime_dir} (README, 'External tools')")
    if not paths.useg3d_python.exists():
        problems.append(f"u-Segment3D environment python not found at {paths.useg3d_python} (README, 'Environments')")
    return problems
