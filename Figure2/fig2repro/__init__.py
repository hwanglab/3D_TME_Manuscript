"""fig2repro: reproduce Figure 2 d-g (GC351 post-Xenium collagen / immune-cell analysis) from the raw TCF files.

The package is organised by processing stage; the notebook `Figure2_d-g_from_TCF.ipynb` calls the stages in order:

    config            paths and physical constants (edit `config.py` or set environment variables)
    tcf_io            reading 2D maps, fluorescence planes and holotomography (HT) volumes from TCF (HDF5) files
    flatfield         FITC tile flat field (removes the left-to-right intensity ramp inside each acquisition tile)
    tissue            tissue masks of each field (FITC + DAPI projections)
    ctfire            CT-FIRE input tiles, running the CurveAlign command-line tool, reading the traced fibers
    fiber_graph       drawing fibers, 2D skeletons, 3D thinning, skan branch tables, network longest paths
    field_skeleton3d  per-field 3D CT-FIRE skeleton (plane-wise fibers stacked in depth and thinned in 3D)
    stitching         HT-based x/y/z registration of the nine fields
    stitched_graph    one whole-tissue 2D and 3D branch graph on the stitched canvas
    regions           tumor / non-tumor core labels (Xenium epithelial fraction, 50 um windows) in the stitched frame
    statistics        Cliff's delta and the spatial block bootstrap
    straightness      window-free branch straightness, tumor vs non-tumor (Fig. 2g, left)
    vdapi             HT-derived DAPI (UNeXt), registered to the DAPI fluorescence
    nuclei            StarDist orthogonal-view segmentation; the u-Segment3D step runs in its own environment
    contact           CD45 call and nucleus-to-collagen distances in 2D and 3D (Fig. 2e, 2g right)
    vcollagen         HT-derived collagen (U-Net) planes, used as background of the Fig. 2e plane panels
    panels            one module per figure panel (d, e, f, g)
"""
