"""Activation distributions in actual complete Qwen4 generations."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from analyze import blank, flat_summary, write
from distribution import DOMAINS, E, K, L, aggregate, histogram, launches, overlap, read

NAMES = ("prefill", "reasoning", "delimiter", "answer", "no_delimiter")
PROMPTS = Path("inputs/full-plan.json")


def verify(tag, q, x, plan):
    assert q["kind"] == "full" and q["tag"] == tag and q["cap"] == 65536
    assert q["sampling"]["max_tokens"] == 65536 and q["config"]["limit"] >= 65536 + 1161
    assert q["full_plan_sha256"] == hashlib.sha256(PROMPTS.read_bytes()).hexdigest()
    assert (x["phase"][~x["decode"]] == 0).all()
    assert q["checks"]["router_rows"] == np.minimum(np.diff(x["offsets"]), 64).sum() * L
    assert len(plan) == len(q["requests"])
    clean = ~x["repeat"]
    for j, (p, r) in enumerate(zip(plan, q["requests"])):
        assert p["uid"] == r["uid"] and p["seed"] == r["seed"]
        take = np.flatnonzero((x["req"] == j) & clean)
        full = x["tok"][take]
        n = r["prompt_tokens"]
        assert len(full) == n + r["output_tokens"] - 1
        assert np.array_equal(x["pos"][take], np.arange(len(take)))
        assert np.array_equal(full[:n], p["input_ids"])
        assert hashlib.sha256(full.tobytes()).hexdigest() == r["input_sha256"]
        output = np.r_[full[n:], r["last_token"]]
        assert (r["finish"] == "stop" and output[-1] in (248044, 248046)) or (
            r["finish"] == "length" and len(output) == 65536
        )
        cut = np.flatnonzero(output == 248069)
        phases = x["phase"][take][n:]
        if len(cut):
            assert cut[0] == r["close_index"] and len(cut) == r["close_count"]
            assert (phases[: cut[0]] == 1).all() and (
                phases[cut[0] : cut[0] + 1] == 2
            ).all()
            assert (phases[cut[0] + 1 :] == 3).all()
        else:
            assert (phases == 4).all()
    assert np.array_equal(
        np.bincount(x["phase"][clean], minlength=5),
        [q["phase_counts"][k] for k in NAMES],
    )
    assert int((~clean).sum()) == q["repeated_inputs"]


def accumulate(totals, q, x):
    rows = []
    for j, r in enumerate(q["requests"]):
        domain = r["domain"]
        idx = np.flatnonzero((x["req"] == j) & ~x["repeat"])
        item = {
            k: r[k]
            for k in (
                "uid",
                "domain",
                "subtype",
                "finish",
                "prompt_tokens",
                "output_tokens",
                "close_count",
                "close_index",
                "answer_inputs",
                "reasoning_inputs",
                "seed",
            )
        }
        rows.append(dict(tag=q["tag"], request=j, **item))
        for code, phase in enumerate(NAMES):
            sl = idx[x["phase"][idx] == code]
            if not len(sl):
                continue
            assert len(sl) == 1 or np.all(np.diff(x["pos"][sl]) == 1)
            common = np.zeros(L, np.int64)
            c = np.zeros((L, E), np.int64)
            w = np.zeros_like(c, dtype=np.float64)
            for start in range(0, len(sl), 4096):
                ix = sl[start : start + 4096]
                ids = x["ids"][ix]
                weights = x["weights"][ix]
                assert (np.diff(np.sort(ids, axis=2), axis=2) > 0).all()
                assert np.isfinite(weights).all() and np.allclose(
                    weights.sum(2), 1, atol=1e-5
                )
                c += histogram(ids)
                w += histogram(ids, weights)
                pair_slice = sl[max(0, start - 1) : start + 4096]
                a = x["ids"][pair_slice]
                common += overlap(a[:-1], a[1:]).sum(0, dtype=np.int64)
            for d in (domain, "all"):
                ti = totals["full", d, phase]
                ti["count"] += c
                ti["weight"] += w
                ti["tokens"] += len(sl)
                ti["pairs"] += len(sl) - 1
                ti["overlap"] += common
    return rows


def per_launch(q, x):
    df, counts = launches(q, x)
    starts = x["offsets"][:-1]
    n = np.diff(x["offsets"])
    role_counts = np.stack(
        [np.add.reduceat((x["phase"] == i).astype(np.int64), starts) for i in range(5)],
        axis=1,
    )
    re = np.add.reduceat(x["repeat"].astype(np.int64), starts)
    assert np.array_equal(role_counts.sum(1), n)
    assert counts.max() <= 65535
    for i, phase in enumerate(NAMES):
        df[phase + "_rows"] = np.repeat(role_counts[:, i], L)
    domains = np.stack(
        [np.add.reduceat((x["domain"] == d).astype(np.int64), starts) for d in DOMAINS],
        axis=1,
    )
    assert np.array_equal(domains.sum(1), n)
    for i, domain in enumerate(DOMAINS):
        df[domain + "_rows"] = np.repeat(domains[:, i], L)
    df["repeat_rows"] = np.repeat(re, L)
    # Split queue startup from ongoing replacement of finished requests.
    # Use first observed input positions so ordering within a step is immaterial.
    size = len(q["requests"])
    limit = q["config"]["seqs"]
    first = np.full(size, len(n), np.int64)
    np.minimum.at(first, x["req"], np.repeat(np.arange(len(n)), n))
    assert first.max() < len(n)
    begun = np.bincount(first, minlength=len(n)).cumsum()
    df["begun"] = np.repeat(begun, L)
    stage = np.select(
        [size <= limit, begun <= limit, begun < size],
        ["single", "initial", "rolling"],
        default="all_admitted",
    )
    df["queue_stage"] = np.repeat(stage, L)
    desc = np.select(
        [
            role_counts[:, 0] == n,
            role_counts[:, 0] > 0,
            role_counts[:, 1] == n,
            role_counts[:, 3] == n,
            role_counts[:, 4] > 0,
            role_counts[:, 2] > 0,
        ],
        [
            "prompt",
            "prompt+decode",
            "reasoning",
            "answer",
            "unclassified",
            "transition",
        ],
        default="reasoning+answer",
    )
    df["contents"] = np.repeat(desc, L)
    df["hot_branch"] = (df.m > 2048) & (df.hot128_layer)
    # Check sums independently in each layer. IDs are local to that layer.
    for i in range(L):
        assert np.array_equal(
            np.bincount(x["ids"][:, i].ravel(), minlength=E),
            counts[:, i, :].sum(axis=0),
        )
    return df, counts.astype(np.uint16, copy=False)


def queue_summary(calls):
    """Compare the same decode M before and after the queue begins to refill."""
    pure = calls[
        (calls.phase == "decode") & (calls.queue_stage != "single") & (calls.m <= 128)
    ]
    if pure.empty:
        return pd.DataFrame()
    records = []
    for key in (["queue_stage", "m"], ["tag", "queue_stage", "m"]):
        for parts, g in pure.groupby(key):
            entry = {"tag": "all", **dict(zip(key, parts))}
            assert len(g) % L == 0
            total = g.m.sum()
            entry.update(
                {d + "_fraction": g[d + "_rows"].sum() / total for d in DOMAINS}
            )
            entry.update(
                steps=len(g) // L,
                tokens=total // L,
                requests_seen_min=g.begun.min(),
                requests_seen_max=g.begun.max(),
                reasoning_fraction=g.reasoning_rows.sum() / total,
                answer_fraction=g.answer_rows.sum() / total,
                active_p50=g.active.median(),
                active_p05=g.active.quantile(0.05),
                active_p95=g.active.quantile(0.95),
                peak_p50=g.peak.median(),
                peak_p95=g.peak.quantile(0.95),
                peak_p99=g.peak.quantile(0.99),
                singleton_fraction=g.singletons.sum() / g.active.sum(),
                top8_p50=g.top8_share.median(),
                calls_with_multiple_batches=(g.max_tiles > 1).mean(),
                additional_batch_fraction=1 - g.active.sum() / g.tiles.sum(),
            )
            records.append(entry)
    return pd.DataFrame(records)


def compare_phases(experts):
    rows = []
    for d in ("all", *DOMAINS):
        s = experts[experts.domain == d]
        for layer in range(L):
            z = s[s.layer == layer]
            vals = {phase: g.sort_values("expert") for phase, g in z.groupby("phase")}
            if not {"reasoning", "answer"} <= set(vals):
                continue
            a = vals["reasoning"]
            b = vals["answer"]
            u = a.route_share.to_numpy()
            v = b.route_share.to_numpy()
            common = len(set(a[a["rank"] <= 8].expert) & set(b[b["rank"] <= 8].expert))
            rows.append(
                {
                    "domain": d,
                    "layer": layer,
                    "shared_top8": common,
                    "total_variation": abs(u - v).sum() / 2,
                    "same_top1": int(u.argmax() == v.argmax()),
                    "reasoning_top1": u.argmax(),
                    "answer_top1": v.argmax(),
                    "reasoning_top1_rate": u.max() * K,
                    "answer_top1_rate": v.max() * K,
                }
            )
    return pd.DataFrame(rows)


def prefix_coverage(requests):
    """Count phase inputs retained by cutting the saved histories at a token cap."""
    rows = []
    for domain in ("all", *DOMAINS):
        r = requests if domain == "all" else requests[requests.domain == domain]
        if r.empty:
            continue
        n = r.output_tokens.to_numpy()
        cut = r.close_index.fillna(-1).to_numpy(dtype=int)
        for cap in (192, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536):
            fed = np.minimum(n, cap) - 1
            ans = np.where(cut >= 0, np.maximum(0, fed - cut - 1), 0)
            thought = np.where(cut >= 0, np.minimum(fed, cut), 0)
            if cap == 65536:
                assert np.array_equal(ans, r.answer_inputs)
                assert np.array_equal(thought, r.reasoning_inputs)
            rows.append(
                {
                    "domain": domain,
                    "cap": cap,
                    "requests": len(r),
                    "eos": ((r.finish == "stop") & (n <= cap)).sum(),
                    "close_sampled": ((cut >= 0) & (cut < cap)).sum(),
                    "answer_observed": (ans > 0).sum(),
                    "reasoning_inputs": thought.sum(),
                    "answer_inputs": ans.sum(),
                    "all_decode_inputs": fed.sum(),
                    "answer_retained": ans.sum() / max(r.answer_inputs.sum(), 1),
                    "reasoning_retained": thought.sum()
                    / max(r.reasoning_inputs.sum(), 1),
                    "decode_retained": fed.sum() / max((n - 1).sum(), 1),
                }
            )
    return pd.DataFrame(rows)


def process(root, out, partial=False, tags=None):
    plans = json.loads(PROMPTS.read_text())
    if tags is not None:
        assert not partial
        plans = [c for c in plans if c["tag"] in tags]
        assert set(tags) == {c["tag"] for c in plans}
    totals = defaultdict(blank)
    tables = []
    requests = []
    checks = []
    counts = {}
    for c in plans:
        tag = c["tag"]
        if partial and not (root / (tag + ".json")).exists():
            continue
        q, x = read(root, tag)
        verify(tag, q, x, c["prompts"])
        requests.extend(accumulate(totals, q, x))
        df, raw = per_launch(q, x)
        tables.append(df)
        counts[tag] = raw
        checks.append(
            dict(
                tag=tag,
                steps=q["steps"],
                requests=len(q["requests"]),
                evaluated=q["tokens"],
                repeat=q["repeated_inputs"],
                **q["phase_counts"],
                **q["checks"],
            )
        )
        print("Checked", tag, q["tokens"], q["phase_counts"], flush=True)
        del x, raw
    assert tables
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / "counts.npz", **counts)
    calls = pd.concat(tables, ignore_index=True)
    index_columns = [
        "tag",
        "step",
        "queue_stage",
        "begun",
        "phase",
        "contents",
        "m",
        "requests",
        "domain",
        "branch",
        *[name + "_rows" for name in NAMES],
        *[name + "_rows" for name in DOMAINS],
        "repeat_rows",
    ]
    index = calls.loc[calls.layer == 0, index_columns].reset_index(drop=True)
    assert len(index) * L == len(calls)
    assert not index.duplicated(["tag", "step"]).any()
    write(index, out / "steps.csv.gz")
    stages = queue_summary(calls)
    if not stages.empty:
        write(stages, out / "queue_by_m.csv")
    req = pd.DataFrame(requests)
    checks = pd.DataFrame(checks)
    assert req.uid.nunique() == len(req)
    if tags is not None:
        assert set(req.uid) == {p["uid"] for case in plans for p in case["prompts"]}
    elif not partial:
        assert len(req) == 408 and (req.domain.value_counts() == 136).all()
    assert (
        req.output_tokens + req.prompt_tokens - 1
    ).sum() == checks.evaluated.sum() - checks["repeat"].sum()
    write(req, out / "requests.csv")
    write(prefix_coverage(req), out / "cap_coverage.csv")
    write(checks, out / "audit.csv")
    experts, layers, summary = flat_summary(totals)
    write(experts, out / "experts.csv.gz")
    write(layers, out / "layers.csv")
    write(summary, out / "domains.csv")
    write(compare_phases(experts), out / "reasoning_vs_answer.csv")
    write(calls, out / "calls.csv.gz")
    for k, group in (
        ("by_m", ["phase", "m"]),
        ("by_size", ["phase", "bucket"]),
        ("by_branch", ["phase", "branch"]),
        ("by_contents", ["contents", "bucket"]),
        ("by_cohort", ["phase", "tag"]),
        ("phases", ["phase"]),
    ):
        write(aggregate(calls, group), out / (k + ".csv"))
    write(aggregate(calls[calls.m > 1], ["phase", "branch"]), out / "nonsingleton.csv")
    print(
        "Full output",
        req.groupby("domain")
        .agg(
            requests=("uid", "size"),
            max_output=("output_tokens", "max"),
            median_output=("output_tokens", "median"),
            answer_inputs=("answer_inputs", "sum"),
            reasoning_inputs=("reasoning_inputs", "sum"),
        )
        .to_string(),
    )
    print(req.groupby(["domain", "finish"]).size().to_string())
    print(
        summary.query("phase in ('prefill','reasoning','answer')")[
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
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    process(Path("runs/full"), Path("results/full"), args.partial)
