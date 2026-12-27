"""CPU checks for workload-specific and local routing structure in saved vLLM traces."""

import hashlib
from collections import Counter
from itertools import chain, product
from pathlib import Path

import numpy as np
import pandas as pd
from analyze import write
from distribution import DOMAINS, E, K, L, histogram, overlap, read

ROOT = Path("results")
GROUPS = ("queue1", "small")
OUT = ROOT / "patterns"


def answers(group):
    directory = ROOT / group
    audit = pd.read_csv(directory / "audit.csv")
    result = {d: [] for d in DOMAINS}
    for tag in audit.tag:
        meta, x = read(Path("runs/full"), tag, weights=False)
        for j, r in enumerate(meta["requests"]):
            rows = (x["req"] == j) & ~x["repeat"]
            prefix = x["tok"][rows & (x["phase"] == 0)]
            p = hashlib.sha256(prefix.tobytes()).hexdigest()
            answer = rows & (x["phase"] == 3)
            tokens = x["tok"][answer]
            ids = x["ids"][answer]
            assert len(tokens) == r["answer_inputs"] and len(ids) >= 2
            assert (np.diff(x["pos"][answer]) == 1).all()
            result[r["domain"]].append(((p, r["uid"]), tokens, ids))
    assert sum(map(len, result.values())) == audit.requests.sum()
    return result


def stage_profiles(group):
    f = pd.read_csv(ROOT / group / "activation_counts.csv")
    keys = [f"E{i:03d}" for i in range(E)]
    data = {}
    for (phase, domain), g in f.groupby(["phase", "domain"]):
        c = g.sort_values("layer")[keys].to_numpy(np.int64)
        assert c.shape == (L, E) and np.array_equal(c.sum(1), K * g.tokens.to_numpy())
        data[phase, domain] = c
    return data


def top_sets(c):
    return np.argsort(-c, axis=1, kind="stable")[:, :K]


def profile_scores(ids, profiles):
    """Score a single answer using only the layer and expert IDs it selected."""
    c = histogram(ids)
    hits = np.take_along_axis(c[None], profiles, axis=2).sum(axis=(1, 2))
    return hits / c.sum()


def profile_matches(queue, other):
    profiles = np.stack([top_sets(queue["answer", d]) for d in DOMAINS])
    rows = []
    for d, cases in other.items():
        for (_, uid), _, ids in cases:
            assert len(ids) >= 32
            row = {
                "uid": uid,
                "domain": d,
                "tokens": len(ids),
            }
            for n in (1, 8, 32, None):
                scores = profile_scores(ids[:n], profiles)
                key = "match" if n is None else f"first_{n}_match"
                row[key] = (
                    DOMAINS[int(scores.argmax())]
                    if (scores == scores.max()).sum() == 1
                    else "tie"
                )
                if n is None:
                    row.update(
                        {
                            k + "_fraction": v
                            for k, v in zip(DOMAINS, scores, strict=True)
                        }
                    )
            rows.append(row)
    out = pd.DataFrame(rows)
    write(out, OUT / "answer_matches.csv")
    print(
        "Matching answers",
        {k: int((out.domain == out[k]).sum()) for k in out if k.endswith("match")},
    )
    print(pd.crosstab(out.domain, out.match).to_string())


def transfer(a, b):
    """Rank experts on the queue. Score those same IDs on the separate submissions."""
    rows = []
    for phase, dst, src in product(
        ("prefill", "reasoning", "answer"), DOMAINS, (*DOMAINS, "all")
    ):
        c = a[phase, src]
        y = b[phase, dst]
        top = top_sets(c)
        held = top_sets(y)
        same = (top[:, :, None] == held[:, None, :]).any(axis=2).sum(1)
        covered = np.take_along_axis(y, top, axis=1).sum(1) / y.sum(1)
        rank = np.sort(c, axis=1)
        for l in range(L):
            rows.append(
                {
                    "phase": phase,
                    "queue_domain": src,
                    "other_domain": dst,
                    "layer": l,
                    "same_busiest": int(top[l, 0] == held[l, 0]),
                    "shared_busiest_eight": same[l],
                    "other_route_fraction": covered[l],
                    "queue_boundary_tie": int(rank[l, -K] == rank[l, -K - 1]),
                }
            )
    detail = pd.DataFrame(rows)
    write(detail, OUT / "rank_transfer_by_layer.csv")
    summary = detail.groupby(
        ["phase", "queue_domain", "other_domain"], as_index=False
    ).agg(
        same_busiest_layers=("same_busiest", "sum"),
        shared_busiest_eight=("shared_busiest_eight", "mean"),
        other_route_fraction=("other_route_fraction", "mean"),
        queue_boundary_ties=("queue_boundary_tie", "sum"),
    )
    write(summary, OUT / "rank_transfer.csv")
    view = summary[(summary.phase == "answer") & (summary.queue_domain != "all")]
    print("Answer shared busiest IDs per layer")
    print(
        view.pivot(
            index="other_domain", columns="queue_domain", values="shared_busiest_eight"
        ).to_string()
    )
    print(
        "Same vs different workloads",
        view.groupby(view.queue_domain == view.other_domain)
        .shared_busiest_eight.mean()
        .to_dict(),
    )


def shuffled_mean(c, n):
    """Expected set intersection of two different positions from the same answer."""
    assert n > 1 and np.all(c.sum(1) == K * n)
    x = c.astype(np.int64)
    return (x * (x - 1)).sum(1) / (n * (n - 1))


def temporal(groups, profiles):
    rows = []
    by_request = []
    for name, answers_by_domain in groups.items():
        for d in (*DOMAINS, "all"):
            cases = (
                answers_by_domain[d]
                if d != "all"
                else list(chain.from_iterable(answers_by_domain.values()))
            )
            total = np.zeros((L, E), np.int64)
            observed = np.zeros(L, np.int64)
            shuffled = np.zeros(L, np.float64)
            pairs = 0
            for (_, uid), _, ids in cases:
                c = histogram(ids)
                total += c
                n = len(ids)
                if d != "all":
                    peaks = c.max(axis=1) / n
                    by_request.append(
                        {
                            "cohort": name,
                            "uid": uid,
                            "domain": d,
                            "answer_inputs": n,
                            "median_layer_peak_token_fraction": np.median(peaks),
                            "layers_peak_over_quarter": int((peaks > 0.25).sum()),
                            "median_layer_top8_route_fraction": np.median(
                                np.sort(c, axis=1)[:, -K:].sum(axis=1) / (K * n)
                            ),
                        }
                    )
                observed += overlap(ids[:-1], ids[1:]).sum(axis=0, dtype=np.int64)
                shuffled += shuffled_mean(c, n) * (n - 1)
                pairs += n - 1
            assert np.array_equal(total, profiles[name]["answer", d])
            for i in range(L):
                rows.append(
                    {
                        "cohort": name,
                        "domain": d,
                        "layer": i,
                        "token_pairs": pairs,
                        "adjacent": observed[i] / pairs,
                        "random_order_same_answer": shuffled[i] / pairs,
                        "independent_uniform": K * K / E,
                    }
                )
    requests = pd.DataFrame(by_request)
    assert not requests.duplicated(["cohort", "uid"]).any()
    write(requests, OUT / "request_skew.csv")
    frame = pd.DataFrame(rows)
    write(frame, OUT / "adjacency_by_layer.csv")
    means = (
        frame.drop(columns="layer").groupby(["cohort", "domain"], as_index=False).mean()
    )
    write(means, OUT / "adjacency.csv")
    print(means.round(4).to_string(index=False))


def shared_vocabulary(cohorts, limits, trim):
    common = None
    for by_domain, n in zip(cohorts.values(), limits, strict=True):
        for cases in by_domain.values():
            support = Counter()
            for _, tokens, _ in cases:
                support.update(set(tokens[trim : len(tokens) - trim].tolist()))
            keep = {t for t, c in support.items() if c >= n}
            common = keep if common is None else common & keep
    return sorted(common)


def same_token(groups, limits=(5, 3), trim=0):
    """Expected overlap for an identical vocabulary ID in independent requests.

    Give every common token, layer and task pair equal weight. Inside a group
    choose uniformly among requests containing that ID, then among occurrences.
    """
    vocab = shared_vocabulary(groups, limits, trim)
    assert vocab
    by_pair = {(d, e): np.zeros(L, np.float64) for d, e in product(DOMAINS, repeat=2)}
    for t in vocab:
        rates = {}
        for cohort, by_domain in groups.items():
            for d, cases in by_domain.items():
                s = np.zeros((L, E), np.float64)
                n = 0
                for _, tokens, ids in cases:
                    at = np.flatnonzero(tokens[trim : len(tokens) - trim] == t) + trim
                    if len(at):
                        s += histogram(ids[at]) / len(at)
                        n += 1
                rates[cohort, d] = s / n
                assert np.allclose((s / n).sum(1), K)
        for d, e in by_pair:
            by_pair[d, e] += (rates[GROUPS[0], d] * rates[GROUPS[1], e]).sum(1)
    rows = []
    for (d, e), s in by_pair.items():
        assert np.all(s <= K * len(vocab))
        for i in range(L):
            rows.append(
                {
                    "min_queue_requests": limits[0],
                    "min_other_requests": limits[1],
                    "trim_each_end": trim,
                    "distinct_token_ids": len(vocab),
                    "queue_domain": d,
                    "other_domain": e,
                    "same_task": int(d == e),
                    "layer": i,
                    "same_id_intersection": s[i] / len(vocab),
                }
            )
    return pd.DataFrame(rows)


def examples(groups):
    rows = []
    for cohort, tasks in groups.items():
        for d, cases in tasks.items():
            for layer, expert in ((24, 112), (16, 76), (3, 158)):
                a = np.array(
                    [
                        [(ids[:, layer, :] == expert).any(1).sum(), len(ids)]
                        for _, _, ids in cases
                    ]
                )
                x = a[:, 0] / a[:, 1]
                hits, n = a.sum(0)
                rows.append(
                    {
                        "cohort": cohort,
                        "domain": d,
                        "layer": layer,
                        "expert": expert,
                        "requests": len(a),
                        "tokens": n,
                        "selections": hits,
                        "token_fraction": hits / n,
                        "mean_per_request": x.mean(),
                        "median_per_request": np.median(x),
                        "requests_above_half": (x > 0.5).sum(),
                        "requests_above_ninety_pct": (x > 0.9).sum(),
                    }
                )
    f = pd.DataFrame(rows)
    write(f, OUT / "example_experts.csv")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    groups = {name: answers(name) for name in GROUPS}
    hashes = [
        p for d in groups.values() for cases in d.values() for (p, _), _, _ in cases
    ]
    assert len(hashes) == len(set(hashes)) == 232
    profiles = {name: stage_profiles(name) for name in GROUPS}
    profile_matches(profiles["queue1"], groups["small"])
    transfer(profiles["queue1"], profiles["small"])
    examples(groups)
    temporal(groups, profiles)
    results = pd.concat(
        [
            same_token(groups, (5, 3)),
            same_token(groups, (5, 3), trim=8),
            same_token(groups, (10, 5)),
        ],
        ignore_index=True,
    )
    write(results, OUT / "same_token_by_layer.csv")
    keys = [
        "min_queue_requests",
        "min_other_requests",
        "trim_each_end",
        "distinct_token_ids",
    ]
    summary = results.groupby(
        keys + ["same_task"], as_index=False
    ).same_id_intersection.mean()
    write(summary, OUT / "same_token.csv")
    print(summary.round(4).to_string(index=False))
    print(
        results.query("min_queue_requests==5 and trim_each_end==0")
        .groupby(["layer", "same_task"])
        .same_id_intersection.mean()
        .unstack()
        .iloc[[0, 1, 3, 10, 16, 24, 30, 39]]
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
