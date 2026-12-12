"""Copy the numeric artifacts of the project (metrics JSON/CSV, QC summaries, logs) from the data folder into
artifacts/ so the repository shows the full course of the project. Images, renders, meshes, error maps and
anything under a *private* folder are never copied: MRI-derived faces stay out of git.

Usage: python tools/snapshot_artifacts.py SRC_DATA_DIR DEST_DIR
Writes DEST_DIR/MANIFEST.tsv (relative path, bytes, sha256) and refuses any file above MAX_BYTES.
"""
import hashlib
import os
import shutil
import sys

KEEP_EXT = {".json", ".csv", ".tsv", ".txt", ".log", ".md"}
SKIP_DIR_PARTS = ("private", "results-git-removed")
MAX_BYTES = 2_000_000


def selected(src):
    """Yield relative paths of files to snapshot, sorted."""
    out = []
    for root, dirs, files in os.walk(src):
        rel_root = os.path.relpath(root, src)
        if any(p in part for part in rel_root.split(os.sep) for p in SKIP_DIR_PARTS):
            dirs[:] = []
            continue
        for f in files:
            if os.path.splitext(f)[1].lower() in KEEP_EXT:
                out.append(os.path.normpath(os.path.join(rel_root, f)))
    return sorted(out)


def snapshot(src, dest):
    rows = []
    for rel in selected(src):
        p = os.path.join(src, rel)
        n = os.path.getsize(p)
        if n > MAX_BYTES:
            raise SystemExit(f"refusing {rel}: {n} bytes > {MAX_BYTES}")
        q = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(q), exist_ok=True)
        shutil.copy2(p, q)
        rows.append((rel.replace(os.sep, "/"), n, hashlib.sha256(open(p, "rb").read()).hexdigest()))
    with open(os.path.join(dest, "MANIFEST.tsv"), "w", newline="\n") as fh:
        fh.write("path\tbytes\tsha256\n")
        fh.writelines(f"{r}\t{n}\t{h}\n" for r, n, h in rows)
    return rows


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    rows = snapshot(sys.argv[1], sys.argv[2])
    print(f"{len(rows)} files, {sum(n for _, n, _ in rows) / 1e6:.2f} MB")
