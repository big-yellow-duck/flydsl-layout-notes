"""Verify all weight files against the LFS digests for the pinned revisions."""

import hashlib
import json
import os
from pathlib import Path


def run():
    base = json.loads(Path("inputs/file-info.json").read_text())
    intel = json.loads(Path("inputs/intel-ai/info.json").read_text())
    root = Path(os.environ["H"])
    other = Path(os.environ["J"])
    assert intel["sha"] == other.name
    required = {
        v
        for k, v in json.loads((other / "model.safetensors.index.json").read_text())[
            "weight_map"
        ].items()
        if k.startswith("model.language_model.layers.") and ".mlp.experts." in k
    }
    files = [
        (root / f, d["bytes"], d["sha256"])
        for f, d in base.items()
        if f.endswith(".safetensors")
    ]
    files += [
        (other / d["rfilename"], d["size"], d["lfs"]["sha256"])
        for d in intel["siblings"]
        if d["rfilename"] in required
    ]
    assert len(required) == 5 and len(files) == 38
    rows = []
    for p, size, digest in files:
        assert p.stat().st_size == size
        with p.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        assert actual == digest, p
        rows.append(
            {"revision": p.parent.name, "file": p.name, "bytes": size, "sha256": actual}
        )
        print(len(rows), p.name, "OK", flush=True)
    Path("results/weight-files.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    run()
