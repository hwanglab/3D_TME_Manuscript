"""Before uploading to the BioImage Archive (maintainers only): list the files to deposit with size and MD5.

Writes
    data/bia_manifest.tsv            bia_path, kind, size_bytes, md5    (committed; read by fig2repro/download.py)
    bia_upload/file_list.tsv         BioImage Archive 'File List' of the study component (Files + description columns)
    bia_upload/upload_layout.txt     source file -> path to upload it to in the BioStudies user space

Sources are the folders of config.Paths (tcf_dir, s009_tcf_dir, data_dir/checkpoints). MD5s already in the manifest are kept for
files whose size has not changed, so an interrupted run continues. Reading the nine TCF files (~925 GB) takes a few hours.

    python scripts/make_bia_manifest.py              # all files
    python scripts/make_bia_manifest.py --no-tcf-md5 # sizes for everything, MD5 only for S009 and the weights (minutes)
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fig2repro import config as C                                   # noqa: E402
from fig2repro.download import md5sum, read_manifest                # noqa: E402
from fig2repro.tcf_io import find_tcf                               # noqa: E402

DESCRIPTION = {
    "tcf": "Holotomography + fluorescence (DAPI, collagen-binding peptide, CD45) TCF of one field, GC351 post-treatment section",
    "s009_tcf": "Field S009 of the GC351 rescan after de-crosslinking (HT + DAPI / CBP / CD45), Fig. 2b",
    "checkpoint": "PyTorch weights of an HT-derived staining network used by the Fig. 2 pipeline",
}


def sources(paths) -> list:
    out = [(Path(find_tcf(paths.tcf_dir, f)), "tcf", f"TCF/GC351_post_entire/{Path(find_tcf(paths.tcf_dir, f)).name}", f)
           for f in C.FIELDS]
    s009 = next(Path(paths.s009_tcf_dir).glob("*.S009.TCF"))
    out.append((s009, "s009_tcf", f"TCF/GC351_rescan_after_decross/{s009.name}", "S009"))
    for pt in sorted((paths.data_dir / "checkpoints").glob("*.pt")):
        out.append((pt, "checkpoint", f"checkpoints/{pt.name}", ""))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-tcf-md5", action="store_true", help="leave the MD5 of the nine large TCF files empty for now")
    a = ap.parse_args(argv)
    paths = C.Paths()
    manifest = paths.data_dir / "bia_manifest.tsv"
    old = {r["bia_path"]: r for r in read_manifest(manifest)} if manifest.exists() else {}
    rows, layout = [], []
    for src, kind, bia_path, field in sources(paths):
        size = src.stat().st_size
        prev = old.get(bia_path)
        md5 = prev["md5"] if prev and prev["size_bytes"] == size and prev["md5"] else ""
        if not md5 and not (a.no_tcf_md5 and kind == "tcf"):
            print(f"md5 {src} ({size / 1e9:.1f} GB)", flush=True)
            md5 = md5sum(src)
        rows.append(dict(bia_path=bia_path, kind=kind, size_bytes=size, md5=md5, field=field))
        layout.append(f"{src}\t{bia_path}")
        with open(manifest, "w", newline="") as f:                   # rewrite after every file: an interrupted run keeps its MD5s
            w = csv.DictWriter(f, ["bia_path", "kind", "size_bytes", "md5"], delimiter="\t", extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
    up = C.CODE_DIR / "bia_upload"; up.mkdir(exist_ok=True)
    with open(up / "file_list.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["Files", "Type", "Field", "Size (bytes)", "MD5", "Description"])
        for r in rows:
            w.writerow([r["bia_path"], r["kind"], r["field"], r["size_bytes"], r["md5"], DESCRIPTION[r["kind"]]])
    (up / "upload_layout.txt").write_text("source\tupload as\n" + "\n".join(layout) + "\n")
    print(f"wrote {manifest}, {up / 'file_list.tsv'}, {up / 'upload_layout.txt'}")
    missing = [r["bia_path"] for r in rows if not r["md5"]]
    if missing:
        print(f"{len(missing)} file(s) without MD5 (run again without --no-tcf-md5 before uploading)")


if __name__ == "__main__":
    main()
