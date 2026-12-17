# Figure 2 b, d–h from raw holotomography TCF files

Code that regenerates panels **b, d–h** of Figure 2 (layout of `Figure2-3.png`, 2026-12-07) and **Extended Data Fig. 2-b** (layout of `Extended_Fig2.b.png`, 2026-12-16) from the nine raw `.TCF` files of the GC351 post-treatment gastric cancer section and one `.TCF` file (field S009) of the GC351 rescan after de-crosslinking (panel b)
(holotomography (HT) + fluorescence: DAPI, FITC = collagen-binding protein (CBP), TRITC = CD45).

| panel | what it shows | output file |
|---|---|---|
| d | stitched section, Xenium epithelial fraction, tumor / non-tumor cores, the eight 150 µm ROIs | `outputs/figures/fig2d_section_map.*` |
| e | CD45⁺ nucleus–collagen contact in 2D (MIP) vs 3D, tumor ROI 4 and non-tumor ROI 7: MIP, 2 × 2 z planes, 2D zoom over the 3D view | `outputs/figures/fig2e_contact_2d_vs_3d.*` |
| f | 3D CT-FIRE collagen networks of ROI 4 and ROI 7, coloured by network longest path | `outputs/figures/fig2f_3d_networks.*` |
| b | collagen and immune cells inferred from HT alone, field S009 (HT block, raw CBP, raw CD45, enhanced CBP, CD45⁺ nuclei, both; notebook section 0b) | `outputs/figures/fig2b_s009_immune_collagen.*` |
| g | long straight fiber fraction per 500 µm block × region, tumor vs non-tumor (2D, 3D; Cliff's δ, 500 µm block bootstrap) | `outputs/figures/fig2g_long_straight_fraction.*` |
| g (method) | worked example of CT-FIRE → branches → fLS on ROI 4 (notebook section 14b) | `outputs/figures/fig2g_method_ctfire_to_fLS.*`, `outputs/tables/fig2g_method_example.json` |
| h | % CD45⁺ nuclei touching collagen per ROI, 2D vs 3D | `outputs/figures/fig2h_contact_per_roi.*` |
| ED 2-b a–d | a: HT section map with cores and ROIs + H&E; b: FITC projection with 2D CT-FIRE branches and the 3D network of eight 150 µm ROIs; c: mean 3D branch length (≥ 7 µm) at every depth; d: % tumor − % non-tumor branches ≥ c for c = 3–20 µm | `outputs/figures/ed2b_extended_fig2b.*` |

Each figure is written as PDF and SVG with editable text, and as a 600 dpi PNG. The tables behind every panel go to `outputs/tables/`.

Panels **a** and **c** are not generated here:
- a: schematic.
- c: an Imaris 3D rendering of one HT/FL field.

Panel b is drawn with matplotlib from the computed volumes (the original panel was an Imaris rendering), so colours and the 3D block differ in look, not in content.

## Quick start

```bash
git clone https://github.com/hwanglab/3D_TME_Manuscript.git
cd 3D_TME_Manuscript/Figure2                                   # every command below runs from this folder

conda env create -f environment/main_environment.yml          # -> env "fig2repro"
conda env create -f environment/useg3d_environment.yml        # -> env "u_Segment3D_env"

export FIG2_BIA_ACCESSION=S-BIAD____                          # BioImage Archive study (see 'Data'), unless set in config.py
export FIG2_TCF_DIR=/path/to/GC351_post_entire                # folder for the nine *.TP01 ... *.TP09.TCF files
export FIG2_S009_TCF_DIR=/path/to/GC351_rescan_after_decross  # folder for the *.S009.TCF file (panel b)
conda run -n fig2repro python -m fig2repro.download           # TCF files + network weights, ~930 GB (see 'Data')
export FIG2_WORK_DIR=/fast/disk/fig2_work                     # ~60 GB of intermediate files
export FIG2_CURVEALIGN_DIR=/path/to/CurveAlign6.0Beta2_command-Line_Linux64_MATLAB2023b_20250324build
export FIG2_MCR_DIR=/path/to/MCR/R2023b
export FIG2_USEG3D_PYTHON=$(conda run -n u_Segment3D_env which python)
# optional: FIG2_SHARE_ROOT (default /media/hwangt_share), FIG2_OUTPUT_DIR (default ./outputs), FIG2_DATA_DIR (default ./data),
#           FIG2_S009_REFERENCE_DIR (files of the original S009 run, comparison only); see 'Configuring paths (config.py)'

conda activate fig2repro
jupyter lab Figure2_d-g_from_TCF.ipynb                        # run all cells
```

**Only the raw TCF files are needed** (plus the network weights; both come from the BioImage Archive, see 'Data'). `FIG2_WORK_DIR` can start empty: every intermediate file (TIFF, NPY, NPZ, CT-FIRE tiles and
`.mat` output, skeletons, label volumes, parquet tables) is created by the notebook. The setup cell (`config.check_inputs`) lists any
missing TCF file, `data/` input, network weight or external tool and stops before computing anything. A run from an empty work
directory was checked end to end on 2026-12-17 (see 'Reproducibility notes').

Every step saves its result in `FIG2_WORK_DIR`. A step is skipped when its result already exists, so an interrupted run continues
where it stopped. Set `force=True` in a step's cell to recompute it.

### External tools
- **CT-FIRE / CurveAlign 6.0 Beta2, command-line Linux build** (MATLAB 2023b compiled), plus the free **MATLAB Runtime R2023b**.
  - Get both from the LOCI CurveAlign page (https://loci.wisc.edu/software/curvealign).
  - CT-FIRE runs with its default parameters (`data/ctfire/CTFP_cluster.txt`, plot output off).
- **u-Segment3D** (Zhou et al., *Nat Methods* 2025, https://github.com/DanuserLab/u-segment3D) in its own conda environment. The
  notebook calls it as a subprocess (`fig2repro/useg3d_worker.py`).

### Hardware and run time (20-core workstation, 1 GPU with ≥ 8 GB free, 250 GB RAM, TCF files on a network share)

| step | run time |
|---|---|
| 1 extract 2D maps | ~10 min |
| 2 flat field and tissue | ~3 min |
| 3 CT-FIRE on the projections | ~50 min |
| 4 CT-FIRE on every z plane | ~4.5 h |
| 5 per-field 3D skeletons | ~30 min |
| 6 stitching | ~15 min |
| 7 stitched graphs | ~70 min |
| 8 statistics (labels, fLS) | ~5 min |
| 9 nuclei and contact | ~25 min per ROI, ~3.5 h total |
| 10 vCollagen | ~2 min |
| 0b panel b (S009: vDAPI, HT-derived CD45 / CBP, StarDist, u-Segment3D) | ~45 min |
| figures | ~5 min |

The total is about 11–12 h. Step 7 needs ~120 GB of RAM: the whole-tissue 3D stack is about 30 × 25,000 × 25,000 voxels.

## Data (BioImage Archive)

The raw TCF files and the network weights are too large for GitHub. They are deposited in one BioImage Archive study,
accession **`S-BIAD____`** (to be filled in on release; the same value goes into `config.BIA_ACCESSION`):

| in the study | files | size | downloaded to |
|---|---|---|---|
| `TCF/GC351_post_entire/` | nine `*.TP01` … `*.TP09.TCF`, the fields of the section | ~103 GB each, ~925 GB | `tcf_dir` (`FIG2_TCF_DIR`) |
| `TCF/GC351_rescan_after_decross/` | one `*.S009.TCF`, field S009 of the rescan (panel b) | ~2 GB | `s009_tcf_dir` (`FIG2_S009_TCF_DIR`) |
| `checkpoints/` | five `*.pt` network weights (see 'Inputs in `data/`') | ~320 MB | `data/checkpoints/` |

`data/bia_manifest.tsv` (in this repository) lists every file with its size and MD5. `fig2repro/download.py` reads it:

```bash
export FIG2_TCF_DIR=/big/disk/GC351_post_entire                  # where the TCF files go (choose before downloading)
export FIG2_S009_TCF_DIR=/big/disk/GC351_rescan_after_decross
python -m fig2repro.download --dry-run                           # what would be fetched, and where
python -m fig2repro.download --only checkpoint                   # the weights only (~320 MB), e.g. to try the code first
python -m fig2repro.download                                     # everything, ~930 GB
```

- Files already in place with the manifest size are skipped, so the same command finishes an interrupted download.
  A file being downloaded is written as `<name>.part` and continued from where it stopped.
- Every downloaded file is checked against its MD5 before it is moved into place (`--no-md5` skips the check).
- The command checks free space before each file and stops with a message if the folder is too small.
- Without a command line: from the notebook, `from fig2repro.download import download; download(paths)`. In a browser, the study
  page on the BioImage Archive lists every file; FTP (`ftp://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/…`) and Globus are also offered there.
- Inside the lab nothing needs downloading: the defaults of `config.py` already point to the share (`SHARE_ROOT`).

## Configuring paths (`config.py`)

Every input and output location is defined in one place, `fig2repro/config.py`. No other module contains a machine-specific path.

**The share root.** The lab network share is defined once, at the top of `config.py`:

```python
SHARE_ROOT = _env_path("FIG2_SHARE_ROOT", "/media/hwangt_share")
BIA_ACCESSION = os.environ.get("FIG2_BIA_ACCESSION", "")   # BioImage Archive study, used only by fig2repro/download.py
```

The default TCF folders and the Fig. 2b reference folder are built from it (`SHARE_ROOT / "HT_Data/..."`). If the share is mounted
somewhere else (another Linux box, `Z:/` on Windows), change this one line or set `FIG2_SHARE_ROOT`; nothing else needs editing.
Without access to the share, set the individual folders below instead.

**`Paths`: all locations of one run.** `C.Paths()` (notebook setup cell) collects them. Each field takes, in this order of priority:
a value passed to `Paths(...)`, its environment variable, the default in `config.py`.

| field | environment variable | default | what it is |
|---|---|---|---|
| `tcf_dir` | `FIG2_TCF_DIR` | `SHARE_ROOT/HT_Data/Dongjoo/GC351_post_entire` | the nine raw `*.TP01` … `*.TP09.TCF` files (read only) |
| `s009_tcf_dir` | `FIG2_S009_TCF_DIR` | `SHARE_ROOT/HT_Data/Dongjoo/GC351_rescan_after decross` | the `*.S009.TCF` file of panel b (read only) |
| `s009_reference_dir` | `FIG2_S009_REFERENCE_DIR` | `SHARE_ROOT/Projects/3d_tumor_modeling/stomach/2.GC351_50um_FL_CBP_CD45/results/11m_cd45pos_vdapi_2026-11-01/S009_notebook_run_v4_2026-11-05` | optional: files of the original S009 run, used only by `immune_collagen_s009.compare_with_reference()`; the comparison is skipped when the folder is absent |
| `data_dir` | `FIG2_DATA_DIR` | `./data` | small inputs shipped with the repository |
| `work_dir` | `FIG2_WORK_DIR` | `~/fig2_repro_work` | intermediate files, ~60 GB, local disk recommended (written) |
| `output_dir` | `FIG2_OUTPUT_DIR` | `./outputs` | figures and tables (written) |
| `curvealign_dir` | `FIG2_CURVEALIGN_DIR` | `~/tools/curvealign/cl/CurveAlign6.0Beta2_command-Line_Linux64_MATLAB2023b_20250324build` | CT-FIRE command-line build |
| `matlab_runtime_dir` | `FIG2_MCR_DIR` | `~/tools/MCR/R2023b` | MATLAB Runtime R2023b |
| `useg3d_python` | `FIG2_USEG3D_PYTHON` | `~/miniconda3/envs/u_Segment3D_env/bin/python` | python of the u-Segment3D environment |

Relative defaults (`./data`, `./outputs`) are relative to the repository root, not to the working directory. `~` is expanded.
The notebook writes only to `work_dir` and `output_dir`; `python -m fig2repro.download` writes into `tcf_dir`, `s009_tcf_dir` and
`data_dir/checkpoints`. Set those three before downloading, then the notebook reads the files from the same place.

**Three ways to set them** (use one):

1. Edit the defaults in `config.py`: `SHARE_ROOT` for a different mount point, or any field's default.
2. Environment variables, set before starting Jupyter (see Quick start):
   ```bash
   export FIG2_SHARE_ROOT=/mnt/lab_share
   export FIG2_WORK_DIR=/scratch/fig2_work
   jupyter lab Figure2_d-g_from_TCF.ipynb
   ```
3. In the notebook setup cell, pass them to `Paths`:
   ```python
   paths = C.Paths(tcf_dir=Path("/data/GC351_post_entire"), work_dir=Path("/scratch/fig2_work"))
   ```
   `FIG2_SHARE_ROOT` is read once, when `config` is imported; the other variables are read each time `Paths()` is created. After
   changing `FIG2_SHARE_ROOT` (or editing `config.py`) inside a running notebook, restart the kernel.

**Check before running.** `C.check_inputs(paths)` (setup cell) returns a list of everything missing: TCF files, `data/` files,
network weights, CurveAlign, MATLAB Runtime, the u-Segment3D python. An empty list means a run from scratch can start.
`s009_reference_dir` is not checked, because it is optional.

**Fixed constants.** Below the paths, `config.py` also holds the scan constants (pixel sizes, z step, field names) and the analysis
parameters (window size, CT-FIRE tile and fiber length, branch length, contact distance). They are part of the method; change them
only to test a different analysis.

## Repository layout

```
Figure2_d-g_from_TCF.ipynb   the notebook: one section per pipeline step, then one per panel, then a comparison with the manuscript
fig2repro/                   the Python package the notebook calls
  config.py                  SHARE_ROOT, BIA_ACCESSION, all paths (env-overridable, see 'Configuring paths') and every fixed constant
  download.py                fetches the TCF files and network weights from the BioImage Archive (see 'Data')
  pipeline.py                the cached steps 1-11 called by the notebook
  tcf_io.py                  reading TCF (HDF5) files: projections, z planes, HT <-> FL geometry
  flatfield.py, tissue.py    FITC camera-tile flat field; tissue masks
  ctfire.py                  CT-FIRE input tiles, running CurveAlign, reading its .mat output
  fiber_graph.py             drawing fibers, skeleton -> branch table (skan), 3D thinning in blocks
  field_skeleton3d.py        per-field 3D collagen skeleton from plane-wise CT-FIRE
  stitching.py               x/y/z registration of the nine fields from HT
  stitched_graph.py          whole-tissue 2D / 3D branch graphs in the stitched frame
  regions.py                 tumor / non-tumor 50 um windows in the stitched frame, branch labelling
  statistics.py              Cliff's delta, spatial block bootstrap
  straightness.py            branch labels + per-branch straightness (earlier Fig. 2g, kept as a table)
  long_straight.py           Fig. 2g: long straight fiber fraction per 500 um block x region
  depth_length.py            Extended Data Fig. 2-b c, d: 3D branch length by depth and by length cutoff
  immune_collagen_s009.py    Fig. 2b: S009 vDAPI / HT-derived CD45 / HT-derived CBP, FL registration, nuclei, CD45 call, enhanced CBP (as notebook 11s)
  ctfire_explain.py          Fig. 2g method example: CT-FIRE re-run (plotflag = 1) on the ROI 4 crop, its branches and Fig. 2g unit
  unext_model.py, vdapi.py   HT-derived DAPI network (UNeXt) and its per-ROI inference + registration
  nuclei.py, useg3d_worker.py  StarDist xy/xz/yz + u-Segment3D 3D nuclei
  contact.py                 CD45 call, nucleus-collagen distances in 2D and 3D, per-ROI table
  vcollagen.py               HT-derived collagen planes (background of the Fig. 2e plane panels)
  panels/                    one module per panel (d, e, f, g, h), ext_fig2b.py (Extended Data Fig. 2-b), panel_g_method.py (Fig. 2g method figure), panel_b.py (Fig. 2b) + shared style
data/                        small inputs fixed by the original analysis (see below)
environment/                 conda environment files
outputs/                     created by the notebook (figures, tables, executed notebook); not tracked
```

## Inputs in `data/` and where they came from

| file | content | origin |
|---|---|---|
| `display_ranges/FITC_threshold.txt`, `TRITC_threshold.txt` | display range (lower, upper) of each field | set by eye per field. The FITC range scales the CT-FIRE input to 8 bit; the TRITC lower bound is the CD45⁺ threshold |
| `fiber_depth_planes.csv` | first / last FL plane with collagen signal per field | per-plane FITC signal profile of each field (original script 21a) |
| `region_windows_50um.csv` | per 50 µm window: Xenium cell count, epithelial fraction, region (tumor / non-tumor / other) | Xenium on the adjacent section, cell typing of 2026-08-13 (details below) |
| `rois.csv` | the eight 150 µm ROIs (field, window row / column) | chosen inside the cores where the tissue is intact and covers the whole crop (original script 10d) |
| `rois_ed2b.csv` | the eight 150 µm ROIs of Extended Data Fig. 2-b (same format as `rois.csv`) | the 'stiffness ROIs' of the original script 25d: per field, the window whose straightness is closest to the field median (`roi_selection_stiffness.csv`, 2026-11-19); not the Fig. 2 ROIs |
| `he/HE_section_ed2b.png` | H&E image of the section (Extended Data Fig. 2-b a) | the author's H&E panel, cropped from `Extended_Fig2.b.png` (rows 3772–6353, columns 693–3175); the crop and registration of the slide scan `GC351_Post-Xenium.svs` to this view were not kept as a script |
| `ctfire/CTFP_cluster.txt` | CT-FIRE parameter file | CurveAlign default, plot output off |
| `checkpoints/vdapi_unext_finetuned.pt` ¹ | HT-derived DAPI UNeXt weights, fine-tuned on this scan | lab HT-derived staining model, fine-tuned on in-range DAPI of TP01 and TP03–TP08. Training log alongside |
| `checkpoints/vcollagen_unet_finetuned.pt` ¹ | HT-derived collagen U-Net weights, fine-tuned on this scan | lab CBP model, fine-tuned the same way |
| `checkpoints/s009_vdapi_base_unext.pt`, `s009_virtual_cd45_unext.pt`, `s009_virtual_cbp_unet.pt` ¹ | Fig. 2b (field S009): base vDAPI, HT-derived CD45 (CD45⁺ vDAPI) and HT-derived CBP weights | generator weights (`netG`) of the lab vDAPI base model and of the 11m fine-tune, and the p19 HT-derived CBP net; weights only, no optimiser state |
| `stardist/2D_versatile_fluo/` (`config.json`, `thresholds.json`, `weights_best.h5`) | StarDist 2D pretrained model used for all nuclei | the public StarDist model zoo model `2D_versatile_fluo` (BSD-3), bundled so that no download is needed; loaded with `StarDist2D(None, name, basedir)` |
| `bia_manifest.tsv` | path, kind, size and MD5 of every file on the BioImage Archive | `scripts/make_bia_manifest.py` |

¹ Not in git: downloaded from the BioImage Archive into `data/checkpoints/` (`python -m fig2repro.download --only checkpoint`).
The `*_trainlog.json` files next to them are in git.

`region_windows_50um.csv` cannot be regenerated here because the Xenium data are not part of this repository. It was made in four
steps:
1. The Xenium cell map was registered to the HT tissue map with a similarity transform: flip, 199° rotation, scale 1.02, fitted by
   NCC of tissue and cell-density maps at 20 µm/px.
2. The registration was refined with a local shift per field.
3. In each window, the epithelial fraction was counted among the typed cells within 100 µm of the window centre.
4. Tumor = fraction ≥ 0.5 and non-tumor = fraction ≤ 0.1, each core eroded by 150 µm.

The windows are defined per field, so they are placed in the stitched frame with the step 6 layout.

## Method summary (what each panel's numbers mean)

- **Fibers.**
  - CT-FIRE runs on the flat-field-corrected FITC: on the MIP (2D) and on every plane of the fiber depth range (3D).
  - A fiber is kept if it is longer than 30 px (9.4 µm) and its half-arc point lies in the tile core.
  - 3D: plane fibers are stacked, dilated by 3 × 3 × 3 and thinned in 3D.
- **Branches** (skan) on the stitched whole-tissue skeleton. For each branch: length L, end-to-end distance d, straightness S = d / L.
  Only branches with L ≥ 3 µm are used.
- **Region of a branch:** the 50 µm window (tissue ≥ 50%) that contains the branch's end-node midpoint.
- **Fig. 2g, long straight fiber fraction (fLS):**
  - Unit = one 500 µm block × one region, kept if it holds ≥ 30 branches.
  - fLS = length in branches with L ≥ 20 µm and S ≥ 0.90 / total length of branches ≥ 3 µm in the unit.
  - Why: per-branch S piles up near 0.9 in both regions; the regions differ in how much fiber length sits in long, straight branches.
- **Statistics:**
  - Cliff's δ = P(fLS_tumor > fLS_non-tumor) − P(fLS_tumor < fLS_non-tumor), over the units.
  - 95% CI from a spatial block bootstrap: 500 µm blocks (both region parts of a block together), 2,000 draws, seed 0 per dimension.
  - Expected: 2D δ +0.75 [+0.52, +0.91], blocks 30 / 21; 3D δ +0.64 [+0.38, +0.86], blocks 32 / 25.
- **Extended Data Fig. 2-b c, d** (`depth_length.py`, from the original scripts 34a and 34c of 2026-12-02):
  - c: a 3D branch is counted at every depth plane its skeleton path touches, with its full length L (branches are not cut by depth).
    Bar = mean L of branches ≥ 7 µm at that depth; 95% CI from a 500 µm block bootstrap (300 draws, seed 0).
  - d: gap(c) = % tumor branches ≥ c − % non-tumor branches ≥ c, each branch once, c = 3–30 µm in 0.5 µm steps (3–20 µm drawn);
    95% CI from a 500 µm block bootstrap (200 draws, seed 0, same draws for every c). The maximum (7.0 µm; 33.0% vs 21.4%,
    gap 11.6 [6.3, 15.7] points) is the Kolmogorov–Smirnov distance of the two length distributions; c uses this cutoff.
  - Depth = global plane of the stitched volume (field z offsets and tilt included), not depth below the tissue surface.
- **Nuclei:** steps 9.1–9.3 in the notebook. vDAPI from HT, then StarDist 2D on the xy, xz and yz slices, then u-Segment3D fusion
  and a watershed split. Nuclei of 30–1,500 µm³ are kept.
- **CD45⁺ (Fig. 2h):** 90th percentile of the TRITC MIP in a 1.6 µm ring around the nucleus ≥ the TRITC lower display bound.
- **Contact:** shortest nucleus-surface to fiber-centre-line distance ≤ 2 µm, measured on the 3D skeleton (3D) or on the MIP CT-FIRE
  skeleton (2D).

## Reproducibility notes

- **Expected agreement with the manuscript:** branch counts, δ and CIs within rounding, and CD45⁺ counts within a few nuclei.
  - CT-FIRE is deterministic.
  - GPU inference (vDAPI, bf16 autocast) and StarDist can change a few borderline nuclei between GPUs or driver versions.
  - A few branch midpoints fall exactly on a 50 µm window edge. Which window they join depends on floating-point rounding of the
    window centres, so n can differ from the manuscript by a handful of branches out of ~24,000 (e.g. 24,478 vs 24,473). δ and its CI
    are unchanged at the reported precision.
  - The last notebook section prints the manuscript values next to the reproduced ones.
- **Figure2-3.png (2026-12-07):** g = long straight fiber fraction (`long_straight.py`, from the original scripts 33a/33b of
  2026-11-29) and h = the CD45⁺ contact bars (formerly Fig. 2g right), vDAPI + u-Segment3D: 72 / 0 / 16 / 62 / 17 / 473 / 395 / 46
  CD45⁺ nuclei per ROI 1–8. The per-branch straightness violins of the earlier g are still computed (`step8_straightness`,
  `panel_g.draw_branch_straightness`) for the supplement.
- **Extended Data Fig. 2-b (2026-12-16):** c and d agree with the original tables (34a `depth_mean_length_L7.csv`, 34c
  `cutoff_scan.csv`) to ≤ 0.002 µm in mean length and ≤ 0.04 points in the gap and its CI, from the window-edge branches above
  (24,478 vs 24,473 tumor branches). The 3D view of panel b uses elevation 30°, azimuth −60°.
- **Stitched frame origin:** the absolute origin keeps the mean field corner of the original layout
  (`config.STITCHED_FRAME_MEAN_CORNER_UM`). This keeps the 500 µm bootstrap blocks identical to the original analysis.
- **Panel f:** recreated from the analysis description, because the original plotting script was not kept. The networks, colours and
  view match the published panel. Small differences in the 3D view angle are possible.
- `fig2repro/unext_model.py` is copied unchanged from the lab HT-derived staining pipeline. The architecture is UNeXt (Valanarasu &
  Patel, MICCAI 2022).

## Depositing the data (maintainers)

Steps to put the TCF files and weights on the BioImage Archive and to publish this repository:

1. `python scripts/make_bia_manifest.py` (in the `fig2repro` env, with access to the share). It writes `data/bia_manifest.tsv`
   (sizes and MD5s; reading the ~925 GB of TCF takes a few hours, an interrupted run keeps the MD5s already computed),
   `bia_upload/file_list.tsv` (the BioImage Archive File List) and `bia_upload/upload_layout.txt` (source file -> upload path).
   `--no-tcf-md5` writes the sizes only, for a quick look.
2. Upload every file to the path in `upload_layout.txt` in the BioStudies user space (FTP, Aspera or Globus for the 103 GB files;
   see https://www.ebi.ac.uk/bioimage-archive/submit/), then submit the study with `file_list.tsv` as the File List.
3. When the accession is issued, put it into `config.BIA_ACCESSION` and replace `S-BIAD____` in this README.
4. Commit `data/bia_manifest.tsv`. `data/checkpoints/*.pt` and `bia_upload/` are in `.gitignore` and never go to GitHub;
   Git LFS is not used.
5. Test from a clean clone on another machine: `python -m fig2repro.download --only checkpoint`, then the notebook setup cell.
