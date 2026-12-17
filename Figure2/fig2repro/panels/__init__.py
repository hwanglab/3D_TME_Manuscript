"""Figure panels. Each module draws one panel from the tables / arrays produced by the pipeline stages:
    panel_b   field S009: HT block, raw CBP / CD45, enhanced (HT-derived) CBP, inferred CD45+ nuclei
    panel_d   whole-tissue map: Xenium epithelial fraction, tumor / non-tumor cores, ROI locations
    panel_e   2D vs 3D contact of CD45+ nuclei with collagen, tumor ROI 4 and non-tumor ROI 7
    panel_f   3D CT-FIRE networks of ROI 4 and ROI 7, branches coloured by network longest path
    panel_g   long straight fiber fraction per 500 um block x region, tumor vs non-tumor, 2D and 3D (violins)
    panel_g_method  method figure for g: CT-FIRE intermediates, branches, S = d / L, one fLS unit (worked example on ROI 4)
    panel_h   % CD45+ nuclei touching collagen per ROI, 2D vs 3D (bars)
    ext_fig2b Extended Data Fig. 2-b: section map + H&E, 2D / 3D networks of eight ROIs, branch length by depth and by cutoff
"""
