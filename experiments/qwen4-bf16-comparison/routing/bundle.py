"""Make a portable data package with no text, token IDs or model weights."""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results")


def paths():
    for name in (
        "README.md",
        "PATTERNS.md",
        "METHOD.md",
        "REPRODUCE.md",
        "fixtures.py",
        "distribution.py",
    ):
        yield Path(name)
    for name in ("native.json", "checkpoints.json", "weight-files.json"):
        yield ROOT / name
    for group in ("queue1", "small", "int4", "controls", "patterns"):
        for path in sorted((ROOT / group).glob("*")):
            if path.name in {"comparisons.csv.gz", "native_same_batches.csv.gz"}:
                continue
            if path.name.endswith((".csv", ".csv.gz", ".json", ".npz")):
                yield path
    for group in ("queue1", "small", "int4"):
        location = Path("replays") / group
        manifest = location / "manifest.csv"
        yield manifest
        rows = pd.read_csv(manifest)
        assert rows["case"].is_unique
        for item in rows.to_dict("records"):
            f = location / (item["case"] + ".npz")
            with np.load(f) as z:
                assert set(z.files) == {"topk_ids", "topk_weights"}
                ids = z["topk_ids"]
                w = z["topk_weights"]
                assert ids.shape == w.shape == (item["m"], 8)
                assert ids.dtype == np.int32 and w.dtype == np.float32
                assert np.allclose(w.sum(1), 1) and w.min() >= 0
                counts = np.bincount(ids.ravel(), minlength=256)
                assert (
                    len(counts) == 256
                    and np.count_nonzero(counts) == item["active"]
                    and counts.max() == item["peak"]
                )
            yield f


def pack():
    for name, n in (("queue1", 176), ("small", 56)):
        record = json.loads((ROOT / name / "recount.json").read_text())
        assert record["requests"] == n
        assert (ROOT / name / "steps.csv.gz").exists()
    tmp = Path("route-data.part.zip")
    checks = {}
    with zipfile.ZipFile(
        tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as f:
        for p in paths():
            assert p.is_file() and not p.is_symlink()
            assert p.as_posix() not in checks
            with p.open("rb") as g:
                checks[p.as_posix()] = hashlib.file_digest(g, "sha256").hexdigest()
            f.write(
                p,
                compress_type=zipfile.ZIP_STORED
                if p.suffix in (".npz", ".gz")
                else zipfile.ZIP_DEFLATED,
            )
        f.writestr("SHA256SUMS", "".join(f"{v}  {k}\n" for k, v in checks.items()))
    with zipfile.ZipFile(tmp) as f:
        assert f.testzip() is None
        for path, expected in checks.items():
            with f.open(path) as g:
                assert hashlib.file_digest(g, "sha256").hexdigest() == expected
    final = Path("route-data.zip")
    tmp.replace(final)
    with final.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    Path("route-data.zip.sha256").write_text(f"{digest}  {final.name}\n")
    print(final, final.stat().st_size, "bytes", len(checks), "verified files", digest)


if __name__ == "__main__":
    pack()
