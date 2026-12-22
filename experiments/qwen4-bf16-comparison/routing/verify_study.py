"""Recount the actual activations by step, then by request phase and expert."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from distribution import E, K, L, read

COLS = [f"E{i:03d}" for i in range(E)]
BASE = Path("results")
INPUT = Path("runs")
PHASES = ["prefill", "reasoning", "delimiter", "answer", "no_delimiter"]


def verify_steps(ids, offsets, expected):
    """One layer at a time. Pack the step index into the high bits of each ID."""
    assert expected.shape == (len(offsets) - 1, L, E)
    for start in range(0, len(expected), 512):
        end = min(len(expected), start + 512)
        chunk = offsets[start : end + 1]
        x = ids[chunk[0] : chunk[-1]]
        bins = np.repeat(np.arange(end - start, dtype=np.int32) * E, np.diff(chunk))[
            :, None
        ]
        assert len(x) == len(bins)
        for layer in range(L):
            c = np.bincount(
                (x[:, layer, :] + bins).ravel(), minlength=(end - start) * E
            )
            assert np.array_equal(c.reshape(-1, E), expected[start:end, layer]), (
                start,
                layer,
            )


def verify_native(q, native):
    assert q["build"] == native["extensions"] and q["arch"].startswith(native["arch"])
    assert q["torch"] == native["torch"]
    assert q["checks"]["weight_error"] < 2e-5 and q["checks"]["sum_error"] < 1e-4
    check = q["weight_checks"]
    assert (
        check["staged_expert_parameters"] == 80
        and check["dense_checkpoint_tensors"] == 894
    )
    assert check["ple_safetensors_rows"] == 384
    if q["mode"] == "int4":
        assert check["w4_expert_matrices"] == 30720
        assert check["int4_values_vs_compressed_tensors"] == 28311552
    else:
        assert q["mode"] == "bf16" and check["bf16_staged_tensors_sampled"] == 80


def add_by_request(sums, q, x, source=None):
    for j, r in enumerate(q["requests"]):
        rows = np.flatnonzero(x["req"] == j)
        if "repeat" in x:
            rows = rows[~x["repeat"][rows]]
        info = (
            r
            if source is None
            else source[r["source"]]["requests"][r["source_request"]]
        )
        assert r["uid"] == info["uid"]
        assert (
            hashlib.sha256(x["tok"][rows].tobytes()).hexdigest()
            == r["input_sha256"]
            == info["input_sha256"]
        )
        ntok = len(rows)
        n = info["prompt_tokens"]
        assert ntok == n + info["output_tokens"] - 1
        assert np.array_equal(x["pos"][rows], np.arange(ntok))
        markers = np.flatnonzero(x["tok"][rows[n:]] == 248069)
        # Independently partition the causal inputs using only the actual token IDs.
        spans = [("prefill", 0, n)]
        if len(markers):
            cut = n + markers[0]
            spans.extend(
                [
                    ("reasoning", n, cut),
                    ("delimiter", cut, cut + 1),
                    ("answer", cut + 1, ntok),
                ]
            )
        elif info["last_token"] == 248069:
            spans.append(("reasoning", n, ntok))
        elif ntok > n:
            spans.append(("no_delimiter", n, ntok))
        assert sum(b - a for _, a, b in spans) == ntok
        for phase, a, b in spans:
            if a == b:
                continue
            if "phase" in x:
                assert (x["phase"][rows[a:b]] == PHASES.index(phase)).all()
            key = info["domain"], phase
            selected = x["ids"][rows[a:b]]
            for layer in range(L):
                sums[key][layer] += np.bincount(selected[:, layer].ravel(), minlength=E)


def check_table(sums, path):
    table = pd.read_csv(path)
    assert not table.duplicated(["domain", "phase", "layer"]).any()
    for (domain, phase), a in list(sums.items()):
        assert domain != "all"
        sums["all", phase] += a
    for (domain, phase), a in sums.items():
        if phase in ("delimiter", "no_delimiter") and phase not in table.phase.unique():
            continue
        sub = table[(table.domain == domain) & (table.phase == phase)].sort_values(
            "layer"
        )
        assert np.array_equal(sub.layer, np.arange(L))
        assert np.array_equal(sub.tokens * K, a.sum(1))
        assert np.array_equal(sub[COLS].to_numpy(), a), (domain, phase)
    if "decode" in table.phase.unique():
        for domain in table.domain.unique():
            a = sum(sums[domain, name] for name in PHASES[1:])
            sub = table[
                (table.domain == domain) & (table.phase == "decode")
            ].sort_values("layer")
            assert np.array_equal(sub[COLS].to_numpy(), a)
    return int(sum(c.sum() for (d, _), c in sums.items() if d == "all"))


def verify(partial=False, paired=True, stats=BASE / "full", expected=408):
    native = json.loads((BASE / "native.json").read_text())
    keys = pd.read_csv(stats / "audit.csv").tag
    source = {}
    total = 0
    repeats = 0
    sums = defaultdict(lambda: np.zeros((L, E), np.int64))
    with np.load(stats / "counts.npz") as z:
        assert set(z.files) == set(keys)
        for tag in keys:
            q, x = read(INPUT / "full", tag, weights=False)
            assert q["mode"] == "int4"
            verify_native(q, native)
            verify_steps(x["ids"], x["offsets"], z[tag])
            add_by_request(sums, q, x)
            source[tag] = q
            total += q["tokens"]
            repeats += q["repeated_inputs"]
            print("Recounted all steps and phases", tag, flush=True)
    distinct = sum(len(q["requests"]) for q in source.values())
    assert partial or distinct == expected
    n = check_table(sums, stats / "activation_counts.csv")
    assert n == (total - repeats) * K * L
    table = pd.read_csv(stats / "experts.csv.gz")
    for (domain, phase), c in sums.items():
        sub = table[(table.domain == domain) & (table.phase == phase)].sort_values(
            ["layer", "expert"]
        )
        assert np.array_equal(sub.assignments, c.ravel())
        assert np.allclose(sub.route_share * sub.tokens * K, c.ravel(), atol=1e-6)
        assert np.allclose(sub.groupby("layer").weight_share.sum(), 1)
    result = {
        "requests": distinct,
        "steps": int(sum(q["steps"] for q in source.values())),
        "evaluated": total,
        "recomputed": repeats,
        "assignments": total * K * L,
        "unique_assignments": n,
    }
    if paired:
        assert not partial
        out = BASE / "full-paired"
        pairs = [INPUT / ("full-pair-" + key) for key in ("int4", "bf16")]
        tags = [sorted(f.stem for f in p.glob("pair-*.json")) for p in pairs]
        assert tags[0] == tags[1] and tags[0]
        aggregates = [defaultdict(lambda: np.zeros((L, E), np.int64)) for _ in pairs]
        seen = set()
        for tag in tags[0]:
            a, b = [read(p, tag, weights=False) for p in pairs]
            for i, (q, x) in enumerate([a, b]):
                verify_native(q, native)
                assert q["mode"] == ("bf16" if i else "int4")
                add_by_request(aggregates[i], q, x, source=source)
            assert a[0]["source_sha256"] == b[0]["source_sha256"]
            assert [r["uid"] for r in a[0]["requests"]] == [
                r["uid"] for r in b[0]["requests"]
            ]
            for r in a[0]["requests"]:
                key = r["source"], r["source_request"]
                assert key not in seen
                seen.add(key)
            for k in ("req", "pos", "tok", "offsets"):
                assert np.array_equal(a[1][k], b[1][k])
            assert np.array_equal(a[1]["ids"][:, 0], b[1]["ids"][:, 0])
        assert len(seen) == distinct
        for weights, counts in zip(("int4", "bf16"), aggregates):
            assert check_table(counts, out / (weights + "_activation_counts.csv")) == n
        result.update(forced_pairs=len(tags[0]), paired_requests=len(seen))
    print(result, flush=True)
    if not partial:
        (stats / "recount.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    p.add_argument("--observed-only", action="store_true")
    a = p.parse_args()
    verify(a.partial, not (a.partial or a.observed_only))
