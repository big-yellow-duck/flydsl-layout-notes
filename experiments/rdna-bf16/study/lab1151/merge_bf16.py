"""Build a read-only index of the actual shared-expert BF16 operands.

The first run wrote valid rows up to 1024 before a chunked prefill. Check
each completed row independently. The second recorder reports all attempts.
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs/dec31"
OUT = RUNS / "bf16_merged"


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def merge():
    dst = OUT / "shared"
    dst.mkdir(parents=True, exist_ok=True)
    records = {}
    sources = {}
    model = None
    for tag in ("bf16", "bf16_long"):
        folder = RUNS / tag
        meta, *rows = map(
            json.loads, (folder / "capture.jsonl").read_text().splitlines()
        )
        if model is None:
            model = meta["model"]
        assert (meta["model"], meta["kv"], meta["dtype"]) == (
            model,
            "bfloat16",
            "torch.bfloat16",
        )
        for name, digest in meta["source"].items():
            path = ROOT / name
            if sha(path) != digest:
                assert sha(RUNS / "original" / name) == digest
        sources[tag] = sha(folder / "capture.jsonl")
        assert meta["widths"][: len(rows)] == [r["m"] for r in rows]
        for r in rows:
            m = r["m"]
            real = folder / "shared" / f"{m}.safetensors"
            assert m not in records
            assert r["sha256"]["shared"] == sha(real) and r["qsa_bf16"][str(m)] == 10
            assert r["observed"]["projections"] == (240 if m <= 512 else 120)
            if m in (1856, 2048):
                a, b = r["observed"]["attempts"]
                assert (
                    a["requests"] == 1
                    and a["qsa_bf16"] == {"1088": 10, str(m - 1088): 10, "1": 10}
                    and a["projections"] == 0
                )
                assert (
                    b["requests"] == 2
                    and b["qsa_bf16"] == {str(m): 10, "2": 10}
                    and b["projections"] == 120
                )
            target = dst / real.name
            if not target.exists():
                target.hardlink_to(real)
            assert target.samefile(real)
            records[m] = {**r, "origin": tag, "sha256": {"shared": sha(real)}}
    widths = [
        *range(1, 9),
        16,
        24,
        32,
        40,
        48,
        56,
        64,
        128,
        256,
        512,
        768,
        960,
        1024,
        1088,
        1856,
        2048,
    ]
    assert sorted(records) == widths
    meta = {
        "model": model,
        "kv": "bfloat16",
        "dtype": "torch.bfloat16",
        "widths": widths,
        "origins": sources,
    }
    data = "".join(
        json.dumps(r, sort_keys=True, allow_nan=False) + "\n"
        for r in [meta, *(records[m] for m in widths)]
    )
    manifest = OUT / "capture.jsonl"
    if manifest.exists():
        assert manifest.read_text() == data
    else:
        with manifest.open("x") as f:
            f.write(data)
    print(len(widths), "verified 40-layer BF16 snapshots", sha(manifest))


if __name__ == "__main__":
    merge()
