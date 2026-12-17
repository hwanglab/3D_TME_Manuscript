"""Download the raw TCF files and the network weights from the BioImage Archive.

The study (accession `config.BIA_ACCESSION`, env FIG2_BIA_ACCESSION) holds
    TCF/GC351_post_entire/*.TP01 ... *.TP09.TCF      nine fields of the section (~103 GB each)   -> Paths.tcf_dir
    TCF/GC351_rescan_after_decross/*.S009.TCF         field S009 of panel b (~2 GB)               -> Paths.s009_tcf_dir
    checkpoints/*.pt                                   network weights (~320 MB in all)            -> Paths.data_dir / "checkpoints"
`data/bia_manifest.tsv` lists every file with its size and MD5 (written by scripts/make_bia_manifest.py before upload).

    python -m fig2repro.download                        # everything (~930 GB)
    python -m fig2repro.download --only checkpoint      # only the weights
    python -m fig2repro.download --dry-run              # show what would be fetched and where

A file that is already in place with the manifest size is skipped. Interrupted downloads continue from the partial file
(`<name>.part`). Every downloaded file is checked against its MD5 before it is renamed into place.
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

from . import config as C

KINDS = ("tcf", "s009_tcf", "checkpoint")
CHUNK = 16 * 2 ** 20
INFO_URL = "https://www.ebi.ac.uk/biostudies/api/v1/studies/{acc}/info"


def destination_dir(paths: "C.Paths", kind: str) -> Path:
    """Folder a file of this kind goes to (the same folders the notebook reads)."""
    return {"tcf": paths.tcf_dir, "s009_tcf": paths.s009_tcf_dir, "checkpoint": paths.data_dir / "checkpoints"}[kind]


def read_manifest(path: Path) -> list:
    """Rows of data/bia_manifest.tsv: bia_path, kind, size_bytes (int), md5 (may be empty)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        r["size_bytes"] = int(r["size_bytes"])
    return rows


def study_http_link(accession: str) -> str:
    """HTTPS root of a released study, e.g. https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/234/S-BIAD1234 (files under /Files/)."""
    try:
        with urllib.request.urlopen(INFO_URL.format(acc=accession), timeout=60) as r:
            return json.load(r)["httpLink"].rstrip("/")
    except Exception:                                                # noqa: BLE001 (fall back to the documented layout)
        digits = accession.split("BIAD")[-1]
        return f"https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/{digits[-3:]}/{accession}"


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _fetch(url: str, part: Path, size: int):
    """Stream url into part, continuing from its current length (HTTP Range)."""
    done = part.stat().st_size if part.exists() else 0
    if done > size:
        part.unlink(); done = 0
    if done == size:
        return
    req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    t0, last, got = time.time(), 0.0, 0
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if done else "wb") as f:
        if done and r.status != 206:                                 # server ignored the range: start again
            f.seek(0); f.truncate(); done = 0
        for block in iter(lambda: r.read(CHUNK), b""):
            f.write(block); got += len(block)
            if time.time() - last > 5:                               # progress line every 5 s
                last = time.time(); rate = got / max(last - t0, 1e-6) / 1e6
                print(f"\r    {(done + got) / 1e9:7.2f} / {size / 1e9:.2f} GB  {rate:6.1f} MB/s", end="", flush=True)
    print(f"\r    {(done + got) / 1e9:7.2f} / {size / 1e9:.2f} GB  done")


def download(paths: "C.Paths" = None, accession: str = None, kinds=KINDS, verify_md5: bool = True,
             dry_run: bool = False) -> list:
    """Fetch the manifest files of the given kinds into the folders of `paths`. Returns the paths of the files in place."""
    paths = paths or C.Paths()
    accession = accession or C.BIA_ACCESSION
    if not accession:
        raise SystemExit("No BioImage Archive accession: set FIG2_BIA_ACCESSION=S-BIAD... or config.BIA_ACCESSION (README, 'Data').")
    rows = [r for r in read_manifest(paths.data_dir / "bia_manifest.tsv") if r["kind"] in kinds]
    todo = []
    for r in rows:
        dest = destination_dir(paths, r["kind"]) / Path(r["bia_path"]).name
        if dest.exists() and dest.stat().st_size == r["size_bytes"]:
            print(f"  present  {dest}")
        else:
            todo.append((r, dest))
    need = sum(r["size_bytes"] for r, _ in todo)
    print(f"{len(rows) - len(todo)} of {len(rows)} files in place; {len(todo)} to download ({need / 1e9:.1f} GB) from {accession}")
    if dry_run or not todo:
        for r, dest in todo:
            print(f"  would fetch {r['bia_path']} -> {dest}")
        return [d for _, d in todo] if dry_run else [destination_dir(paths, r["kind"]) / Path(r["bia_path"]).name for r in rows]
    root = study_http_link(accession)
    for r, dest in todo:
        dest.parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(dest.parent).free
        part = dest.with_name(dest.name + ".part")
        missing = r["size_bytes"] - (part.stat().st_size if part.exists() else 0)
        if missing > free:
            raise SystemExit(f"not enough space in {dest.parent}: {missing / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free")
        print(f"  fetching {r['bia_path']} -> {dest}")
        _fetch(f"{root}/Files/{r['bia_path']}", part, r["size_bytes"])
        if part.stat().st_size != r["size_bytes"]:
            raise SystemExit(f"size mismatch for {part} ({part.stat().st_size} != {r['size_bytes']}); run again to continue")
        if verify_md5 and r["md5"]:
            got = md5sum(part)
            if got != r["md5"]:
                part.unlink()
                raise SystemExit(f"MD5 mismatch for {r['bia_path']} ({got} != {r['md5']}); the partial file was removed, run again")
        part.rename(dest)
    return [destination_dir(paths, r["kind"]) / Path(r["bia_path"]).name for r in rows]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--accession", help="BioImage Archive accession (default: config.BIA_ACCESSION / FIG2_BIA_ACCESSION)")
    ap.add_argument("--only", nargs="+", choices=KINDS, default=list(KINDS), help="kinds of files to fetch (default: all)")
    ap.add_argument("--no-md5", action="store_true", help="skip the MD5 check of downloaded files")
    ap.add_argument("--dry-run", action="store_true", help="list what would be downloaded and where, fetch nothing")
    a = ap.parse_args(argv)
    download(accession=a.accession, kinds=tuple(a.only), verify_md5=not a.no_md5, dry_run=a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
