"""Verify durable outputs independently of the live vLLM instrumentation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from distribution import E, K, L, read


def verify(root, stats):
    plan = {c["tag"]: c for c in json.loads(Path("inputs/plan.json").read_text())}
    sha = hashlib.sha256(Path("inputs/plan.json").read_bytes()).hexdigest()
    calls = pd.read_csv(stats / "calls.csv.gz", dtype={"bucket": str})
    full = np.load(stats / "counts.npz")
    summary = []
    assert (
        set(full.files)
        == set(calls.tag.unique())
        == {p.stem for p in root.glob("*.json")}
    )
    for tag in full.files:
        meta, x = read(root, tag)
        assert sha == meta["plan_sha256"]
        assert meta["weight_checks"]["staged_expert_parameters"] == 80
        if meta["mode"] == "bf16":
            assert meta["weight_checks"]["bf16_staged_tensors_sampled"] == 80
        else:
            assert meta["weight_checks"]["w4_expert_matrices"] == 30720
        c = full[tag]
        a = calls[calls.tag == tag].sort_values(["step", "layer"])
        assert c.shape == (meta["steps"], L, E)
        length = np.diff(x["offsets"])
        assert np.all(c.sum(axis=2) == K * length[:, None])
        assert np.array_equal(c.max(2).ravel(), a.peak)
        assert np.array_equal(np.count_nonzero(c, axis=2).ravel(), a.active)
        assert np.array_equal((c >= 897).sum(2).ravel(), a.hot128_experts)
        assert np.allclose(x["weights"].sum(2), 1, atol=1e-5)
        assert np.isfinite(x["weights"]).all() and x["weights"].min() >= 0
        # Recheck the layer histograms without any broadcast of layer IDs.
        for i in range(L):
            assert np.array_equal(
                np.bincount(x["ids"][:, i].ravel(), minlength=E), c[:, i].sum(0)
            )
        assert np.all(np.diff(np.sort(x["ids"], axis=-1), axis=-1) > 0)
        assert meta["checks"]["router_rows"] == np.minimum(length, 64).sum() * L
        assert len(plan[tag]["prompts"]) == len(meta["requests"])
        for j, (p, r) in enumerate(zip(plan[tag]["prompts"], meta["requests"])):
            assert p["uid"] == r["uid"]
            keep = x["req"] == j
            data = x["tok"][keep]
            assert np.array_equal(data[: r["prompt_tokens"]], p["input_ids"])
            assert np.array_equal(x["pos"][keep], np.arange(len(data)))
            assert np.array_equal(
                x["decode"][keep], np.arange(len(data)) >= r["prompt_tokens"]
            )
            assert hashlib.sha256(data.tobytes()).hexdigest() == r["input_sha256"]
            if r["finish"] == "stop":
                assert r["last_token"] in (248046, 248044)
            else:
                assert r["finish"] == "length" and r["output_tokens"] == meta["cap"]
        summary.append(
            {
                "kind": meta["kind"],
                "tag": tag,
                "tokens": int(length.sum()),
                "steps": meta["steps"],
                "requests": len(meta["requests"]),
                "decode": meta["decode_tokens"],
                "assignments": int(c.sum()),
                "router_checks": meta["checks"]["router_rows"],
                "exact_ties": meta["checks"]["boundary_ties"],
                "max_weight_error": meta["checks"]["weight_error"],
                "max_sum_error": meta["checks"]["sum_error"],
            }
        )
    full.close()
    q = pd.DataFrame(summary)
    q["prefill"] = q.tokens - q.decode
    z = q.groupby("kind").agg(
        {
            k: ("max" if k.startswith("max_") else "sum")
            for k in q
            if k not in ("kind", "tag")
        }
    )
    assert (z.tokens * L * K == z.assignments).all()
    z.to_csv(stats / "audit.csv")
    print(root, z.to_string(), sep="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/int4"))
    p.add_argument("--stats", type=Path, default=Path("results/int4"))
    args = p.parse_args()
    verify(args.root, args.stats)
