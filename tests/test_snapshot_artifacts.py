"""The artifact snapshot keeps numeric files only: no images or meshes, nothing from private folders."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import snapshot_artifacts as sa  # noqa: E402


def test_only_numeric_files_outside_private_folders(tmp_path):
    src = tmp_path / "src"
    for rel in ["a/eval.json", "a/face.png", "a/mesh.npz", "b_private/x.json", "results-git-removed-1/y.json",
                "c/log.log"]:
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("1")
    dest = tmp_path / "dest"
    dest.mkdir()
    rows = sa.snapshot(str(src), str(dest))
    assert [r for r, _, _ in rows] == ["a/eval.json", "c/log.log"]
    assert not (dest / "a" / "face.png").exists()
    assert (dest / "MANIFEST.tsv").read_text().count("\n") == 3
