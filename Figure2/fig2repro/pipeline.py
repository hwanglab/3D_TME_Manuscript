"""The pipeline as a sequence of cached steps (each step skips its work when its outputs already exist, unless force=True).

    step1_extract_maps        TCF -> 2D projections (FITC, DAPI, TRITC, HT) + stage positions               ~10 min
    step2_flatfield_tissue    FITC tile flat field, tissue masks                                            ~3 min
    step3_ctfire_projection   CT-FIRE on the FITC projection tiles                                          ~50 min
    step4_ctfire_planes       CT-FIRE on every FITC plane of the fiber depth range                          ~25 min tiles + ~4 h CT-FIRE
    step5_field_skeletons     per-field 3D skeleton (fields that contain a ROI)                             ~30 min
    step6_stitch              HT-based x/y/z registration of the nine fields                                ~15 min
    step7_stitched_graphs     whole-tissue 2D and 3D branch graphs                                          ~70 min
    step8_straightness        tumor / non-tumor labels of every branch, per-branch straightness              ~5 min
    step8b_long_straight_fraction  Fig. 2g: long straight fiber fraction per 500 um block x region            ~1 min
    step9_nuclei_contact      vDAPI -> StarDist xy/xz/yz -> u-Segment3D -> contact per ROI (Fig. 2e, 2h)    ~25 min per ROI
    step10_vcollagen          vCollagen planes of the two example ROIs (panel e background)                 ~2 min
    step11_depth_length       Extended Data Fig. 2-b c, d: 3D branch length by depth and by length cutoff   ~15 min (first run)
Run times are for a 20-core workstation with one GPU, reading the TCF files over the network share.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .config import FIELDS, Paths


def _log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_rois(paths: Paths) -> pd.DataFrame:
    return pd.read_csv(paths.data_dir / "rois.csv")


# ----------------------------------------------------------------------------------------------------------------------
def step1_extract_maps(paths: Paths, force=False) -> dict:
    from .tcf_io import extract_field_maps, find_tcf
    metas = {}
    for f in FIELDS:
        t0 = time.time(); metas[f] = extract_field_maps(find_tcf(paths.tcf_dir, f), paths.maps_dir, f, overwrite=force)
        _log(f"step 1 {f}: maps ready ({time.time() - t0:.0f} s), stage X {metas[f]['stage_mm']['X']:.3f} Y {metas[f]['stage_mm']['Y']:.3f} mm")
    return metas


def step2_flatfield_tissue(paths: Paths, force=False) -> dict:
    from .flatfield import estimate_fitc_flat_field
    from .tissue import tissue_masks_16x
    out = paths.work_dir / "flatfield_tissue.npz"
    if out.exists() and not force:
        d = np.load(out); return dict(gain=d["gain"], tissue16={f: d[f"tissue16_{f}"] for f in FIELDS})
    fitc = {f: np.load(paths.maps_dir / f"{f}_fitc_mip.npy", mmap_mode="r") for f in FIELDS}
    dapi = {f: np.load(paths.maps_dir / f"{f}_dapi_mip.npy", mmap_mode="r") for f in FIELDS}
    gain, qc = estimate_fitc_flat_field(fitc); _log(f"step 2: flat-field gain {qc['min']:.2f}-{qc['max']:.2f}, between-field r {qc['mean_r_between_fields']:.2f}")
    tissue16, thr = tissue_masks_16x(fitc, dapi, gain); _log(f"step 2: tissue threshold {thr:.3f}; tissue fraction " +
                                                           ", ".join(f"{f} {m.mean():.2f}" for f, m in tissue16.items()))
    np.savez(out, gain=gain, **{f"tissue16_{f}": m for f, m in tissue16.items()})
    return dict(gain=gain, tissue16=tissue16)


def step3_ctfire_projection(paths: Paths, ff: dict, n_batches=8, force=False) -> pd.DataFrame:
    from .ctfire import make_mip_tiles, read_display_ranges, run_ctfire
    from .tissue import upsample_mask_to_bin_grid
    root = paths.ctfire_mip_dir; table = root / "tiles.csv"
    if not table.exists() or force:
        ranges = read_display_ranges(paths.data_dir / "display_ranges" / "FITC_threshold.txt"); rows = []
        for f in FIELDS:
            rows += make_mip_tiles(f, np.load(paths.maps_dir / f"{f}_fitc_mip.npy"), ff["gain"], ranges[f], upsample_mask_to_bin_grid(ff["tissue16"][f]),
                                   root, n_batches, first_index=len(rows))
            _log(f"step 3 {f}: FITC range {ranges[f]}, {len(rows)} tiles so far")
        pd.DataFrame(rows).to_csv(table, index=False)
    tiles = pd.read_csv(table)
    n_done = sum((root / f"batch{t.batch}" / "ctFIREout" / f"ctFIREout_{t.name}.mat").exists() for t in tiles.itertuples())
    if n_done < len(tiles) * 0.95 or force:                       # a few tiles legitimately give no CT-FIRE output (no fibers)
        _log(f"step 3: running CT-FIRE on {len(tiles)} projection tiles ({n_batches} parallel processes)")
        run_ctfire(root, paths.curvealign_dir, paths.matlab_runtime_dir, paths.data_dir / "ctfire" / "CTFP_cluster.txt", log=_log)
    _log(f"step 3: CT-FIRE output for {sum((root / f'batch{t.batch}' / 'ctFIREout' / f'ctFIREout_{t.name}.mat').exists() for t in tiles.itertuples())} / {len(tiles)} tiles")
    return tiles


def step4_ctfire_planes(paths: Paths, ff: dict, mip_tiles: pd.DataFrame, n_batches=18, force=False) -> pd.DataFrame:
    from .ctfire import make_plane_tiles, read_display_ranges, run_ctfire
    from .tcf_io import find_tcf
    from .tissue import upsample_mask_to_bin_grid
    root = paths.ctfire_planes_dir; table = root / "tiles_z.csv"
    if not table.exists() or force:
        ranges = read_display_ranges(paths.data_dir / "display_ranges" / "FITC_threshold.txt")
        depth = pd.read_csv(paths.data_dir / "fiber_depth_planes.csv").set_index("field"); rows = []
        for f in FIELDS:
            t0 = time.time()
            rows += make_plane_tiles(f, find_tcf(paths.tcf_dir, f), ff["gain"], ranges[f], upsample_mask_to_bin_grid(ff["tissue16"][f]), mip_tiles,
                                     int(depth.first_plane[f]), int(depth.last_plane[f]), root, n_batches)
            _log(f"step 4 {f}: planes {depth.first_plane[f]}-{depth.last_plane[f]}, {len(rows)} plane tiles so far ({(time.time() - t0) / 60:.1f} min)")
        pd.DataFrame(rows).to_csv(table, index=False)
    tiles = pd.read_csv(table)
    n_done = sum((root / f"batch{t.batch}" / "ctFIREout" / f"ctFIREout_{t.name}.mat").exists() for t in tiles.itertuples())
    if n_done < len(tiles) * 0.95 or force:
        _log(f"step 4: running CT-FIRE on {len(tiles)} plane tiles ({n_batches} parallel processes; several hours)")
        run_ctfire(root, paths.curvealign_dir, paths.matlab_runtime_dir, paths.data_dir / "ctfire" / "CTFP_cluster.txt", log=_log)
    return tiles


def step5_field_skeletons(paths: Paths, plane_tiles: pd.DataFrame, fields=None, force=False) -> list:
    from .field_skeleton3d import build_field_skeleton3d
    paths.skeleton3d_dir.mkdir(parents=True, exist_ok=True); info = []
    for f in (fields or sorted(load_rois(paths).field.unique())):
        out = paths.skeleton3d_dir / f"{f}_skeleton3d.npz"
        if out.exists() and not force:
            continue
        t0 = time.time(); info.append(build_field_skeleton3d(f, plane_tiles, paths.ctfire_planes_dir, out, log=_log))
        _log(f"step 5 {f}: done ({(time.time() - t0) / 60:.1f} min)")
    return info


def step6_stitch(paths: Paths, metas: dict, force=False) -> dict:
    from .stitching import register_fields, save_layout
    from .tcf_io import find_tcf
    paths.stitched_dir.mkdir(parents=True, exist_ok=True); out = paths.stitched_dir / "layout_xyz.json"
    if out.exists() and not force:
        return json.loads(out.read_text())
    ht = {f: np.load(paths.maps_dir / f"{f}_ht_mip.npy", mmap_mode="r") for f in FIELDS}
    layout = register_fields(ht, {f: find_tcf(paths.tcf_dir, f) for f in FIELDS}, metas, log=_log)
    save_layout(layout, out); return layout


def step7_stitched_graphs(paths: Paths, layout: dict, mip_tiles, plane_tiles, n_workers=18, force=False) -> dict:
    from .stitched_graph import build_stitched_graphs
    d = paths.stitched_dir
    if not (d / "summary.json").exists() or force:
        build_stitched_graphs(layout, mip_tiles, paths.ctfire_mip_dir, plane_tiles, paths.ctfire_planes_dir, d, n_workers=n_workers, log=_log)
    return dict(summary=json.loads((d / "summary.json").read_text()),
                branches={k: pd.read_parquet(d / f"branches_{k}.parquet") for k in ("2d", "3d")})


def region_windows(paths: Paths, layout: dict, ff: dict) -> pd.DataFrame:
    from .regions import load_region_windows, window_tissue_fraction
    from .tissue import upsample_mask_to_bin_grid
    tf = {f: window_tissue_fraction(upsample_mask_to_bin_grid(ff["tissue16"][f])) for f in FIELDS}
    return load_region_windows(paths.data_dir, layout, tf)


def step8_straightness(paths: Paths, graphs: dict, windows: pd.DataFrame):
    from .straightness import straightness_statistics
    stats, per_field, labelled = straightness_statistics(graphs["branches"], windows, seed=0)
    stats.to_csv(paths.output_dir / "tables" / "fig2g_left_branch_straightness_stats.csv", index=False)
    per_field.to_csv(paths.output_dir / "tables" / "fig2g_left_per_field_medians.csv", index=False)
    return stats, per_field, labelled


def step8b_long_straight_fraction(paths: Paths, labelled: dict):
    """Fig. 2g: long straight fiber fraction per 500 um block x region (long_straight.py), tumor vs non-tumor."""
    from .long_straight import long_straight_statistics
    stats, units = long_straight_statistics(labelled, seed=0)
    stats.to_csv(paths.output_dir / "tables" / "fig2g_long_straight_fraction_stats.csv", index=False)
    for dim, u in units.items():
        u.to_csv(paths.output_dir / "tables" / f"fig2g_long_straight_fraction_units_{dim}.csv", index=False)
    return stats, units


def step9_nuclei_contact(paths: Paths, rois=None, force=False) -> pd.DataFrame:
    """vDAPI + StarDist (this environment), u-Segment3D (its own environment), contact measurement, for every ROI."""
    import torch
    from .contact import PADDED_PX, collagen_depth_range, measure_roi, roi_geometry
    from .ctfire import read_display_ranges
    from .nuclei import run_useg3d, stardist_orthogonal_views
    from .tcf_io import find_tcf
    from .vdapi import load_vdapi_network, vdapi_roi
    d = paths.nuclei_dir; d.mkdir(parents=True, exist_ok=True)
    R = load_rois(paths) if rois is None else rois
    tritc_lo = {k: v[0] for k, v in read_display_ranges(paths.data_dir / "display_ranges" / "TRITC_threshold.txt").items()}
    mip_tiles = pd.read_csv(paths.ctfire_mip_dir / "tiles.csv"); net = None; registrations, tables = [], []
    for roi in R.itertuples():
        ortho, lab, meas = d / f"roi{roi.roi}_orthoviews.npz", d / f"roi{roi.roi}_labels.npz", d / f"roi{roi.roi}_nuclei.csv"
        tcf = find_tcf(paths.tcf_dir, roi.field); g = roi_geometry(roi.window_row, roi.window_col); z = collagen_depth_range(paths.skeleton3d_dir, roi.field)
        if not ortho.exists() or force:
            t0 = time.time(); _log(f"step 9 ROI {roi.roi} ({roi.region}, {roi.field}): vDAPI planes {z['za']}-{z['zb']}")
            if net is None:
                dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); net = load_vdapi_network(paths.data_dir / "checkpoints" / "vdapi_unext_finetuned.pt", dev)
            v = vdapi_roi(net, dev, tcf, g["row_pad"], g["col_pad"], PADDED_PX, z["za"], z["zb"], log=_log)
            views = stardist_orthogonal_views(v["iso_norm"])
            np.savez_compressed(ortho, **views, dapi_iso=v["iso_norm"].astype(np.float16), vdapi_fl=v["vdapi_fl"].astype(np.float16), **z,
                                row_pad=g["row_pad"], col_pad=g["col_pad"], row0=g["row0"], col0=g["col0"])
            (d / f"roi{roi.roi}_registration.json").write_text(json.dumps(v["registration"], indent=1))
            _log(f"step 9 ROI {roi.roi}: StarDist xy/xz/yz done ({(time.time() - t0) / 60:.1f} min)")
        if not lab.exists() or force:
            t0 = time.time(); run_useg3d(paths.useg3d_python, ortho, lab, log=_log); _log(f"step 9 ROI {roi.roi}: u-Segment3D done ({(time.time() - t0) / 60:.1f} min)")
        if not meas.exists() or force:
            labels = np.load(lab)["labels"].astype(np.int32)
            T = measure_roi(pd.Series(roi._asdict()), labels, z["za"], z["zb"], z["zc0"], z["zc1"], tcf, tritc_lo[roi.field],
                            paths.skeleton3d_dir, mip_tiles, paths.ctfire_mip_dir)
            T.to_csv(meas, index=False); _log(f"step 9 ROI {roi.roi}: {len(T)} nuclei, {int(T.cd45.sum())} CD45+")
        tables.append(pd.read_csv(meas))
        registrations.append(dict(roi=roi.roi, **json.loads((d / f"roi{roi.roi}_registration.json").read_text())))
    nuclei = pd.concat(tables, ignore_index=True)
    nuclei.to_csv(paths.output_dir / "tables" / "nuclei_contact_all_rois.csv", index=False)
    pd.DataFrame(registrations).to_csv(paths.output_dir / "tables" / "vdapi_registration.csv", index=False)
    return nuclei


def step10_vcollagen(paths: Paths, roi_ids=(4, 7), force=False) -> dict:
    import pickle
    import torch
    from .contact import roi_geometry
    from .tcf_io import find_tcf
    from .vcollagen import vcollagen_roi
    out = paths.work_dir / f"vcollagen_rois_{'_'.join(map(str, roi_ids))}.pkl"
    if out.exists() and not force:
        return pickle.load(open(out, "rb"))
    R = load_rois(paths).set_index("roi"); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); res = {}
    for r in roi_ids:
        q = R.loc[r]; z = np.load(paths.nuclei_dir / f"roi{r}_orthoviews.npz"); g = roi_geometry(q.window_row, q.window_col)
        _log(f"step 10 ROI {r}: vCollagen")
        res[r] = vcollagen_roi(paths.data_dir / "checkpoints" / "vcollagen_unet_finetuned.pt", dev, find_tcf(paths.tcf_dir, q.field),
                               g["row0"], g["col0"], int(z["za"]), int(z["zb"]) - int(z["za"]) + 1, log=_log)
    pickle.dump(res, open(out, "wb")); return res


def step11_depth_length(paths: Paths, labelled: dict):
    """Extended Data Fig. 2-b c and d (depth_length.py): mean 3D branch length (>= 7 um) at every depth plane, and the difference in
    % of tumor vs non-tumor branches >= c for every cutoff c. The depth range of every 3D branch is computed once and cached."""
    from .depth_length import branch_depth_ranges, length_cutoff_gap, mean_length_by_depth
    _log("step 11: depth range of every 3D branch (cached after the first run)")
    ranges = branch_depth_ranges(paths.stitched_dir)
    depth = mean_length_by_depth(labelled["3d"], ranges)
    gap, best = length_cutoff_gap(labelled["3d"])
    tables = paths.output_dir / "tables"
    depth.to_csv(tables / "ed2b_c_depth_mean_length.csv", index=False)
    gap.to_csv(tables / "ed2b_d_length_cutoff_gap.csv", index=False)
    (tables / "ed2b_d_best_cutoff.json").write_text(json.dumps(best, indent=1))
    return depth, gap, best
