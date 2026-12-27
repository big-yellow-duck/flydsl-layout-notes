"""Compare phases at fixed request mix and M. All inputs are traced token routes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from analyze import write
from distribution import DOMAINS, E, K, L, histogram, read
from profiles import agreement

SEED = 20261222
PHASES = {0: "prefill", 1: "reasoning", 3: "answer"}


def histories(root, tags):
    for tag in sorted(tags):
        meta, x = read(root, tag, weights=False)
        for j, req in enumerate(meta["requests"]):
            idx = np.flatnonzero((x["req"] == j) & ~x["repeat"])
            a = x["ids"][idx]
            phase = x["phase"][idx]
            assert len(a) == req["prompt_tokens"] + req["output_tokens"] - 1
            parts = {name: a[phase == code] for code, name in PHASES.items()}
            parts["decode"] = a[phase != 0]
            yield req, parts


def decode_by_cap(traces, out):
    """A prefix of the same generated histories isolates the effect of truncation."""
    caps = pd.read_csv(out / "cap_coverage.csv")
    records = []
    for domain in ("all", *DOMAINS):
        block = caps[caps.domain == domain].sort_values("cap")
        if block.empty:
            continue
        edges = block.cap.to_numpy() - 1
        partial = np.zeros((len(block), L, E), np.int64)
        by_request = np.zeros_like(partial, dtype=np.float64)
        requests = 0
        for p, d in traces:
            if domain != "all" and p["domain"] != domain:
                continue
            seq = d["decode"]
            if not len(seq):
                continue
            requests += 1
            single = np.zeros((L, E), np.int64)
            low = 0
            for i, high in enumerate(edges):
                for start in range(low, min(high, len(seq)), 4096):
                    inc = histogram(seq[start : min(high, start + 4096)])
                    partial[i] += inc
                    single += inc
                if len(seq) <= high:
                    by_request[i:] += single / (len(seq) * K)
                    break
                by_request[i] += single / (high * K)
                low = high
        counts = np.cumsum(partial, axis=0)
        assert np.all(counts.sum(2) == K * block.all_decode_inputs.to_numpy()[:, None])
        if not counts[-1].any():
            continue
        final = counts[-1] / counts[-1, 0].sum()
        by_request /= requests
        assert np.allclose(by_request.sum(2), 1)
        for row, c, balanced in zip(block.itertuples(), counts, by_request):
            p = c / c[0].sum()
            tv = np.abs(p - final).sum(1) / 2
            records.append(
                {
                    "domain": domain,
                    "cap": row.cap,
                    "inputs": row.all_decode_inputs,
                    "answer_fraction": row.answer_inputs / row.all_decode_inputs,
                    "reasoning_fraction": row.reasoning_inputs / row.all_decode_inputs,
                    "peak_rate_p50": np.median(p.max(1) * K),
                    "top8_p50": np.median(np.sort(p, axis=1)[:, -K:].sum(1)),
                    "effective_p50": np.median(1 / np.sum(p * p, axis=1)),
                    "tv_from_full_p50": np.median(tv),
                    "tv_from_full_p95": np.quantile(tv, 0.95),
                    "same_top1_layers": (p.argmax(1) == final.argmax(1)).sum(),
                    "equal_request_tv_p50": np.median(
                        np.abs(balanced - by_request[-1]).sum(1) / 2
                    ),
                    "equal_request_same_top1_layers": (
                        balanced.argmax(1) == by_request[-1].argmax(1)
                    ).sum(),
                }
            )
    write(pd.DataFrame(records), out / "decode_by_cap.csv")


def select_positions(traces, phase, which, u):
    """Sample a uniform fractional position inside the chosen part of each chat."""
    seqs = [t[phase] for _, t in traces]
    lengths = np.array([len(t) for t in seqs], dtype=np.int64)
    assert lengths.min() >= 1
    starts = np.cumsum(lengths) - lengths
    offsets = starts[which] + (lengths[which] * u).astype(np.int64)
    return np.concatenate(seqs)[offsets]


def longest_sensitivity(traces, out):
    """Remove the single longest generation from the population, keeping full contexts."""
    req, _ = max(traces, key=lambda t: t[0]["output_tokens"])
    rows = []
    for domain in ("all", req["domain"]):
        for role in ("decode", "reasoning", "answer"):
            weighted = np.zeros((2, L, E), np.int64)
            equal = np.zeros((2, L, E), np.float64)
            n = np.zeros(2, np.int64)
            for r, parts in traces:
                if domain != "all" and r["domain"] != domain:
                    continue
                ids = parts[role]
                if not len(ids):
                    continue
                i = int(r["uid"] == req["uid"])
                c = np.zeros((L, E), np.int64)
                for j in range(0, len(ids), 4096):
                    c += histogram(ids[j : j + 4096])
                weighted[i] += c
                equal[i] += c / (K * len(ids))
                n[i] += 1
            if not n[0]:
                continue
            total = weighted[:, 0].sum() // K
            largest = weighted[1, 0].sum() // K
            for weighting, group in (("token", weighted), ("request", equal)):
                p = group.sum(0) / group[:, 0].sum()
                q = group[0] / group[0, 0].sum()
                assert np.allclose(p.sum(1), 1) and np.allclose(q.sum(1), 1)
                row = {
                    "domain": domain,
                    "phase": role,
                    "weighting": weighting,
                    "requests": n.sum(),
                    "uid": req["uid"],
                    "output_tokens": req["output_tokens"],
                    "tokens": total,
                    "longest_inputs": largest,
                    "longest_input_fraction": largest / total,
                    "tv_median": np.median(abs(p - q).sum(1) / 2),
                    "changed_top1_layers": (p.argmax(1) != q.argmax(1)).sum(),
                }
                for label, z in (("all", p), ("without_longest", q)):
                    row["peak_" + label] = np.median(z.max(1) * K)
                    row["top8_" + label] = np.median(np.sort(z, axis=1)[:, -K:].sum(1))
                    row["effective_" + label] = np.median(1 / (z * z).sum(1))
                rows.append(row)
    write(pd.DataFrame(rows), out / "longest_request.csv")


def decode_sample(traces, m, domain, rng, draws):
    """Pair the requests, layers and within-phase percentiles, never the token IDs."""
    # Every reconstructed step has m different requests. Subsequent draws
    # can sample the same request again. These are descriptive windows.
    which = np.argsort(rng.random((draws, len(traces))), axis=1)[:, :m]
    assert (np.diff(np.sort(which), axis=1) > 0).all()
    quantiles = rng.random((draws, m))
    for phase in ("reasoning", "answer"):
        obs = select_positions(traces, phase, which, quantiles)
        c = np.stack([histogram(row) for row in obs]).reshape(-1, E)
        assert c.shape == (draws * L, E) and np.all(c.sum(1) == m * K)
        active = np.count_nonzero(c, axis=1)
        peak = c.max(1)
        rows = 8 if m <= 16 else 16
        t = (c + rows - 1) // rows
        yield {
            "domain": domain,
            "phase": phase,
            "m": m,
            "eligible_requests": len(traces),
            "draws": draws,
            "layer_calls": len(peak),
            "active_mean": active.mean(),
            "active_p50": np.median(active),
            "active_p95": np.quantile(active, 0.95),
            "peak_p50": np.median(peak),
            "peak_p95": np.quantile(peak, 0.95),
            "peak_p99": np.quantile(peak, 0.99),
            "peak_mean": peak.mean(),
            "top8_p50": np.median(np.sort(c, axis=1)[:, -K:].sum(1) / (m * K)),
            "singleton_fraction": (c == 1).sum() / active.sum(),
            "routes_shared": 1 - (c == 1).sum() / c.sum(),
            "row_batches_p50": np.median(t.sum(1)),
            "two_or_more_batches": (t >= 2).sum() / active.sum(),
            "row_batch_fill": c.sum() / (t.sum() * rows),
            "uniform_expected_active": E * (1 - (1 - K / E) ** m),
        }


def equal_request(traces, domain, rng, boots):
    """Sensitivity to long generations. Resample chats, keeping all 40 layers."""
    rows = []
    draws = rng.multinomial(
        len(traces), np.full(len(traces), 1 / len(traces)), size=boots
    )
    for phase in ("prefill", "reasoning", "answer"):
        counts = []
        for _, parts in traces:
            a = parts[phase]
            if not len(a):
                continue
            c = np.zeros((L, E), np.int64)
            for start in range(0, len(a), 4096):
                c += histogram(a[start : start + 4096])
            counts.append(c / (len(a) * K))
        assert len(counts) == len(traces)
        counts = np.array(counts)
        assert np.allclose(counts.sum(2), 1.0)
        weights = np.vstack((np.ones(len(traces)), draws)) / len(traces)
        # Bootstrap at request level. Pool equal shares inside each layer,
        # and take the median across those 40 layers inside each replicate.
        all_metrics = []
        for start in range(0, len(weights), 32):
            x = (weights[start : start + 32] @ counts.reshape(len(counts), -1)).reshape(
                -1, L, E
            )
            top = np.partition(x, -K, axis=-1)[:, :, -K:]
            all_metrics.append(
                np.stack(
                    (
                        np.median(top.max(2) * K, axis=1),
                        np.median(top.sum(2), axis=1),
                        np.median(1 / (x * x).sum(2), axis=1),
                    ),
                    axis=-1,
                )
            )
        estimates = np.concatenate(all_metrics, axis=0)
        for j, stat in enumerate(("peak_rate_p50", "top8_p50", "effective_p50")):
            lo, hi = np.quantile(estimates[1:, j], [0.025, 0.975])
            rows.append(
                {
                    "domain": domain,
                    "phase": phase,
                    "requests": len(traces),
                    "resamples": boots,
                    "metric": stat,
                    "estimate": estimates[0, j],
                    "bootstrap_p025": lo,
                    "bootstrap_p975": hi,
                }
            )
    return rows


def wide_counts(out):
    df = pd.read_csv(out / "experts.csv.gz")
    df = df[df.phase.isin(PHASES.values())]
    wide = df.pivot(
        index=["domain", "phase", "layer", "tokens"],
        columns="expert",
        values="assignments",
    )
    assert list(wide.columns) == list(range(E))
    assert (wide.sum(axis=1) == wide.index.get_level_values("tokens") * K).all()
    wide.columns = [f"E{e:03d}" for e in wide.columns]
    write(wide.reset_index(), out / "activation_counts.csv")


def build(root, out, draws=256, boots=512):
    audit = pd.read_csv(out / "audit.csv")
    traces = list(histories(root, audit.tag))
    assert len(traces) == audit.requests.sum()
    assert len(traces) == len({p["uid"] for p, _ in traces})
    decode_by_cap(traces, out)
    longest_sensitivity(traces, out)
    n = sum(len(q["answer"]) > 0 for p, q in traces)
    print("Post-marker input rows present on", n, "of", len(traces), "requests")
    matched = [(p, q) for p, q in traces if all(len(a) > 0 for a in q.values())]
    rows, intervals = [], []
    for i, domain in enumerate(("all", *DOMAINS)):
        sub = [(p, q) for p, q in matched if domain == "all" or p["domain"] == domain]
        if not sub:
            continue
        intervals.extend(
            equal_request(sub, domain, np.random.default_rng(SEED + i), boots)
        )
        for m in (8, 16, 32, 64):
            if len(sub) >= m:
                rng = np.random.default_rng(SEED + 100 * i + m)
                rows.extend(decode_sample(sub, m, domain, rng, draws))
    if rows:
        f = pd.DataFrame(rows)
        write(f, out / "matched_phases.csv")
        show = [
            "domain",
            "phase",
            "m",
            "active_p50",
            "peak_p50",
            "peak_p95",
            "singleton_fraction",
        ]
        print(f.loc[(f.domain == "all") | (f.m == 32), show].to_string(index=False))
    write(pd.DataFrame(intervals), out / "equal_request.csv")
    wide_counts(out)
    agreement(out, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=256)
    parser.add_argument("--boots", type=int, default=512)
    args = parser.parse_args()
    build(Path("runs/full"), Path("results/full"), args.draws, args.boots)
