"""Observed vLLM batches and per-domain routing. Each expert is local to a layer."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from distribution import LAYERS, E, K, L, aggregate, histogram, launches, overlap, read


def flat_summary(counts):
    frames = []
    layers = []
    total = []
    for (kind, domain, phase), d in sorted(counts.items()):
        c = d["count"]
        w = d["weight"]
        t = d["tokens"]
        assert (c.sum(axis=1) == t * K).all()
        assert np.allclose(w.sum(axis=1), t)
        p = c / (K * t)
        ac = (c > 0).sum(1)
        winners = np.argsort(-c, axis=1, kind="stable")
        top8 = np.take_along_axis(c, winners[:, :K], axis=1)
        hhi = 1 / (p * p).sum(1)
        entropy = -np.where(p > 0, p * np.log2(p.clip(min=1e-30)), 0).sum(1)
        shared = d["overlap"] / max(d["pairs"], 1)
        group = {"kind": kind, "domain": domain, "phase": phase}
        raw = pd.DataFrame(
            dict(
                **group,
                layer=np.repeat(LAYERS, E),
                expert=np.tile(np.arange(E), L),
                assignments=c.ravel(),
                tokens=t,
                token_rate=c.ravel() / t,
                route_share=p.ravel(),
                weight_share=w.ravel() / t,
                rank=np.argsort(winners, axis=1).ravel() + 1,
            )
        )
        frames.append(raw)
        per_layer = pd.DataFrame(
            dict(
                **group,
                layer=LAYERS,
                tokens=t,
                active=ac,
                top_expert=winners[:, 0],
                top_rate=top8[:, 0] / t,
                top8_share=top8.sum(1) / (t * K),
                effective=hhi,
                entropy_bits=entropy,
                adjacent_shared=shared,
                pairs=d["pairs"],
            )
        )
        layers.append(per_layer)
        total.append(
            dict(
                **group,
                tokens=t,
                top8_mean=per_layer.top8_share.mean(),
                top8_p50=per_layer.top8_share.median(),
                top8_p95=per_layer.top8_share.quantile(0.95),
                effective_p50=np.median(hhi),
                peak_rate_p50=per_layer.top_rate.median(),
                peak_rate_p95=per_layer.top_rate.quantile(0.95),
                peak_rate_max=per_layer.top_rate.max(),
                peak_layer=int(np.argmax(top8[:, 0])),
                peak_expert=int(winners[np.argmax(top8[:, 0]), 0]),
                active_p50=np.median(ac),
                adjacent_mean=shared.mean(),
                adjacent_p50=np.median(shared),
                pairs=d["pairs"],
                zero_cells=int((c == 0).sum()),
                assignments=int(c.sum()),
            )
        )
    return (
        pd.concat(frames, ignore_index=True),
        pd.concat(layers, ignore_index=True),
        pd.DataFrame(total),
    )


def blank():
    return {
        "tokens": 0,
        "count": np.zeros((L, E), np.int64),
        "weight": np.zeros((L, E), np.float64),
        "pairs": 0,
        "overlap": np.zeros(L, np.int64),
    }


def update(counts, meta, x):
    ids = x["ids"]
    for isdecode in (False, True):
        phase = "decode" if isdecode else "prefill"
        for domain in np.unique(x["domain"]):
            indices = np.nonzero((x["domain"] == domain) & (x["decode"] == isdecode))[0]
            if not len(indices):
                continue
            c = histogram(ids[indices])
            w = histogram(ids[indices], x["weights"][indices])
            # Neighboring inputs for the same sequence and phase in causal order.
            order = indices[np.lexsort((x["pos"][indices], x["req"][indices]))]
            same = np.diff(x["req"][order]) == 0
            assert np.all(np.diff(x["pos"][order])[same] == 1)
            common = overlap(ids[order[:-1][same]], ids[order[1:][same]]).sum(
                axis=0, dtype=np.int64
            )
            for key in (domain, "all"):
                obj = counts[(meta["kind"], key, phase)]
                obj["count"] += c
                obj["weight"] += w
                obj["tokens"] += len(indices)
                obj["pairs"] += int(same.sum())
                obj["overlap"] += common


def write(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.9g")


def process(root, dest, subset=False):
    counts = defaultdict(blank)
    cases = []
    invocations = []
    checks = []
    full = {}
    catrows = []
    reqs = []
    for path in sorted(root.glob("*.json")):
        tag = path.stem
        meta, x = read(root, tag)
        assert meta["tag"] == tag
        kind = meta["kind"]
        assert kind != "pair"
        for k, item in enumerate(meta["requests"]):
            n = item["prompt_tokens"] + item["output_tokens"] - 1
            seq = x["req"] == k
            assert int(seq.sum()) == n and np.array_equal(np.arange(n), x["pos"][seq])
            assert np.all(x["decode"][seq] == (np.arange(n) >= item["prompt_tokens"]))
            reqs.append(
                {
                    "tag": tag,
                    "kind": kind,
                    "id": k,
                    "domain": item["domain"],
                    "uid": item["uid"],
                    "subtype": item["subtype"],
                    "prompt_tokens": item["prompt_tokens"],
                    "output_tokens": item["output_tokens"],
                    "finish": item["finish"],
                    "effort": item["effort"],
                }
            )
        checks.append(dict(tag=tag, **meta["checks"]))
        cases.append(
            {
                "kind": kind,
                "tag": tag,
                "requests": len(meta["requests"]),
                "tokens": meta["tokens"],
                "decode_tokens": meta["decode_tokens"],
                "steps": meta["steps"],
            }
        )
        update(counts, meta, x)
        frame, raw = launches(meta, x)
        invocations.append(frame)
        full[tag] = raw.astype(np.uint16, copy=False)
        # Per-bin distributions over all layer/expert pairs including zeros.
        for (phase, bucket), g in frame.groupby(["phase", "bucket"], sort=False):
            step = g.step.unique()
            vals = raw[step].ravel()
            catrows.append(
                pd.DataFrame(
                    {
                        "kind": kind,
                        "phase": phase,
                        "bucket": bucket,
                        "activations": np.arange(vals.max() + 1),
                        "cells": np.bincount(vals),
                    }
                )
            )
    assert cases
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "counts.npz", **full)
    frame = pd.concat(invocations, ignore_index=True)
    experts, layers, totals = flat_summary(counts)
    write(pd.DataFrame(reqs), dest / "requests.csv")
    write(pd.DataFrame(checks), dest / "checks.csv")
    write(pd.DataFrame(cases), dest / "cohorts.csv")
    write(experts, dest / "experts.csv.gz")
    write(layers, dest / "layers.csv")
    write(totals, dest / "domains.csv")
    write(frame, dest / "calls.csv.gz")
    write(aggregate(frame, ["kind", "phase", "bucket"]), dest / "by_size.csv")
    write(aggregate(frame, ["kind", "phase", "m"]), dest / "by_m.csv")
    write(aggregate(frame, ["kind", "phase", "branch"]), dest / "by_branch.csv")
    write(aggregate(frame, ["kind", "phase"]), dest / "phases.csv")
    write(aggregate(frame, ["kind", "phase", "tag"]), dest / "by_cohort.csv")
    actual = frame.query("m>2048")
    if len(actual):
        write(aggregate(actual, ["kind", "domain"]), dest / "large_by_domain.csv")
        by_layer = actual.groupby(["kind", "layer"]).agg(
            calls=("m", "size"),
            hot_calls=("hot128_layer", "sum"),
            peak_max=("peak", "max"),
            top8_p50=("top8_share", "median"),
            peak_rows=("hot128_routes", "sum"),
            tiles128=("tiles128", "sum"),
            hot_tiles=("hot128_tiles", "sum"),
        )
        by_layer["affected_tile_share"] = by_layer.hot_tiles / by_layer.tiles128
        write(by_layer.reset_index(), dest / "large_by_layer.csv")
    hist = pd.concat(catrows, ignore_index=True)
    hist = hist.groupby(
        ["kind", "phase", "bucket", "activations"], as_index=False, sort=False
    ).cells.sum()
    write(hist[hist.cells > 0], dest / "histogram.csv")
    if not subset and root == Path("runs/int4"):
        plan = json.loads(Path("inputs/plan.json").read_text())
        assert set(full) == {c["tag"] for c in plan}
        assert len([r for r in reqs if r["kind"] == "main"]) == 408
        assert set(frame.kind) == {"main", "long", "sensitivity"}
    assert sum(c["steps"] * L for c in cases) == len(frame)
    assert sum(c["tokens"] * K * L for c in cases) == sum(
        int(x.sum()) for x in full.values()
    )
    print(
        root,
        len(reqs),
        "requests",
        len(frame) // L,
        "steps",
        sum(c["tokens"] for c in cases),
        "tokens",
    )
    print(
        aggregate(frame, ["kind", "phase"])[
            [
                "kind",
                "phase",
                "steps",
                "tokens",
                "active_p50",
                "peak_max",
                "hot128_calls",
                "hot128_tile_fraction",
            ]
        ].to_string(index=False)
    )
    print(
        totals.query("kind=='main'")[
            [
                "domain",
                "phase",
                "tokens",
                "peak_rate_p50",
                "top8_p50",
                "effective_p50",
                "adjacent_mean",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/int4"))
    parser.add_argument("--out", type=Path, default=Path("results/int4"))
    parser.add_argument("--partial", action="store_true")
    opts = parser.parse_args()
    process(opts.root, opts.out, opts.partial)
