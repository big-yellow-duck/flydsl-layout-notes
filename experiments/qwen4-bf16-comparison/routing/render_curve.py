"""Pack lossless, layer-local counts and replay differences for the rank curves."""

import argparse
import base64
import json
import zlib
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

DOMAINS = {"coding": "code", "gsm8k": "math", "general": "docs"}
PHASES = ("prefill", "reasoning", "answer")


def pack(c, alternatives=()):
    c = np.asarray(c, dtype=np.int64)
    assert c.shape == (40, 256)
    assert c.max() < 2**32 and c.min() >= 0 and np.all(c.sum(1) == c[0].sum())
    assert c[0].sum() % 8 == 0 and 0 < c.max() <= c[0].sum() // 8
    width = 2 if c.max() < 65536 else 4
    dtype = f"<u{width}"
    chunks = [c.astype(dtype).tobytes()]
    diffs = []
    for other in alternatives:
        a = np.asarray(other, dtype=np.int64)
        assert a.shape == c.shape and a.min() >= 0 and a.max() <= c[0].sum() // 8
        assert np.array_equal(a.sum(1), c.sum(1))
        delta = a - c
        size = next(w for w in (1, 2, 4) if abs(delta).max() < 2 ** (w * 8 - 1))
        chunks.append(delta.astype(f"<i{size}").tobytes())
        diffs.append(size)
    raw = base64.b64encode(zlib.compress(b"".join(chunks), level=9)).decode()
    rebuilt = zlib.decompress(base64.b64decode(raw))
    x = (
        np.frombuffer(rebuilt, dtype=dtype, count=c.size)
        .reshape(c.shape)
        .astype(np.int64)
    )
    assert np.array_equal(x, c)
    offset = c.size * width
    for a, w in zip(alternatives, diffs):
        diff = np.frombuffer(
            rebuilt, dtype=f"<i{w}", count=c.size, offset=offset
        ).reshape(c.shape)
        assert np.array_equal(x + diff, a)
        offset += c.size * w
    assert offset == len(rebuilt)
    return {
        "tokens": int(c[0].sum() // 8),
        "width": width,
        "diffs": diffs,
        "counts": raw,
    }


def build(stats, long_stats, destination, paired=True):
    sources = [stats / "activation_counts.csv"]
    long_files = [long_stats / "counts.npz"]
    if paired:
        for prec in ("int4", "bf16"):
            sources.append(
                stats.parent / "full-paired" / (prec + "_activation_counts.csv")
            )
        long_files.extend(
            [
                long_stats.parent / "paired" / p
                for p in ("long_int4.npz", "rebinned_bf16.npz")
            ]
        )
    frames = [pd.read_csv(s) for s in sources]
    cols = [f"E{i:03d}" for i in range(256)]
    data = {}
    for phase in PHASES:
        data[phase] = []
        for d in DOMAINS:
            arrays = []
            for df in frames:
                q = df[(df.domain == d) & (df.phase == phase)].sort_values("layer")
                assert np.array_equal(q.layer, np.arange(40))
                arrays.append(q[cols].to_numpy(dtype=np.int64))
            data[phase].append(pack(arrays[0], arrays[1:]))
    with ExitStack() as ctx:
        saved = [ctx.enter_context(np.load(s)) for s in long_files]
        for i in (0, 2, 4):
            group = "long" + str(i)
            data[group] = []
            for k in DOMAINS.values():
                # Two independent prompts from each length band per domain.
                arrays = [
                    sum(z[f"long-{k}-{j}"][0].astype(np.int64) for j in (i, i + 1))
                    for z in saved
                ]
                data[group].append(pack(arrays[0], arrays[1:]))
    shell = Path("curve-template.html").read_text()
    assert shell.count("__ROUTE_COUNTS__") == 1
    out = shell.replace("__ROUTE_COUNTS__", json.dumps(data, separators=(",", ":")))
    assert len(out.encode()) < 1000000, len(out.encode())
    destination.write_text(out)
    print(destination, destination.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stats", type=Path, default=Path("results/full"))
    p.add_argument("--long-stats", type=Path, default=Path("results/int4"))
    p.add_argument("--out", type=Path, default=Path("expert-activations.html"))
    p.add_argument("--observed-only", action="store_true")
    opts = p.parse_args()
    build(opts.stats, opts.long_stats, opts.out, not opts.observed_only)
