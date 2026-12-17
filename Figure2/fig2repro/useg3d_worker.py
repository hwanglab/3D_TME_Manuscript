"""u-Segment3D + watershed split of one ROI (run in the u-Segment3D conda environment; called by nuclei.run_useg3d).

usage: <u-Segment3D python> useg3d_worker.py <roi>_orthoviews.npz <roi>_labels.npz

Input npz: labels_xy, labels_xz, labels_yz (StarDist label stacks) and dapi_iso (isotropic vDAPI, 0.313 um, or the grid given by an
optional 'iso_um' entry).
u-Segment3D parameters (indirect method): distance transform 'cellpose_improve', gradient decay 0, 200 gradient-descent iterations,
no binary dilation / closing, objects < 300 voxels removed; 2D labels smaller than 8 px removed first.
Watershed split: inside each nucleus, h-maxima (h = 0.1) of the smoothed vDAPI (sigma 1.0 um in z, 0.5 um in xy) are markers; the nucleus
is split by a watershed only if at least two pieces are >= 40 um3 (markers of smaller pieces are dropped).
Output npz: useg (u-Segment3D labels) and labels (after the split), uint32.
"""
import sys

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

ISO_UM = 0.15661411 * 2


def main(orthoview_file: str, label_file: str):
    import segment3D.filters as filters
    import segment3D.parameters as parameters
    import segment3D.usegment3d as usegment3d
    params = parameters.get_2D_to_3D_aggregation_params()
    params["indirect_method"]["dtform_method"] = "cellpose_improve"
    params["gradient_descent"]["gradient_decay"] = 0.0
    params["gradient_descent"]["n_iter"] = 200
    params["postprocess_binary"]["binary_dilation"] = 0
    params["postprocess_binary"]["binary_closing"] = 0
    params["postprocess_binary"]["remove_small_objects"] = 300

    z = np.load(orthoview_file)
    iso_um = float(z["iso_um"]) if "iso_um" in z.files else ISO_UM          # S009 panel b uses a 0.31 um grid (as script 11s)
    stacks = [filters.filter_2d_label_slices(z[k].copy(), bg_label=0, minsize=8) for k in ("labels_xy", "labels_xz", "labels_yz")]
    seg, _ = usegment3d.aggregate_2D_to_3D_segmentation_indirect_method(segmentations=stacks, img_xy_shape=stacks[0].shape, precomputed_binary=None,
                                                                         params=params, savefolder=None, basename=None)
    seg = seg.astype(np.int32)

    # marker-controlled watershed split of merged nuclei
    smooth = ndi.gaussian_filter(z["dapi_iso"].astype(np.float32), (1.0 / iso_um, 0.5 / iso_um, 0.5 / iso_um))
    out = np.zeros_like(seg); next_id = 1; n_split = 0
    for label_id, sl in enumerate(ndi.find_objects(seg), 1):
        if sl is None:
            continue
        mask = seg[sl] == label_id; intensity = np.where(mask, smooth[sl], 0); pieces = [mask]
        markers, n_markers = ndi.label(h_maxima(intensity, 0.1) & mask)
        if n_markers > 1:
            volumes = np.bincount(watershed(-intensity, markers, mask=mask).ravel(), minlength=n_markers + 1)[1:] * iso_um ** 3
            if (volumes >= 40).sum() > 1:
                big = np.isin(markers, np.where(volumes >= 40)[0] + 1) * markers
                ws = watershed(-intensity, big, mask=mask); pieces = [ws == u for u in np.unique(ws[ws > 0])]; n_split += 1
        for piece in pieces:
            out[sl][piece] = next_id; next_id += 1
    np.savez_compressed(label_file, useg=seg.astype(np.uint32), labels=out.astype(np.uint32))
    print(f"u-Segment3D {seg.max()} objects, watershed split {n_split} -> {out.max()} nuclei")


if __name__ == "__main__":                       # the guard is required: u-Segment3D spawns worker processes
    main(sys.argv[1], sys.argv[2])
