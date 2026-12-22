"""Condition scheduling statistics on live M. Also form matched-size route panels.

Windows reuse the captured top-k rows. No model forward or timing is involved.
Decode panels draw different requests at the same generated-token position.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from analyze import write
from distribution import DOMAINS, E, K, L, aggregate, features, histogram, read, summary


def add_selected(groups, stage, domain, phase, size, ids):
    count = histogram(ids)
    stats = features(count, size)
    entry = {"m": size, "domain": domain, "phase": phase, "kind": stage}
    groups[stage, domain, phase, size].append((entry, stats))


def windows(root, out):
    prefill = defaultdict(list)
    decode = defaultdict(list)
    long = defaultdict(list)
    groups = defaultdict(list)
    for path in sorted(root.glob("*.json")):
        meta, x = read(root, path.stem, False)
        if meta["kind"] not in ("main", "long"):
            continue
        for j, p in enumerate(meta["requests"]):
            q = x["ids"][x["req"] == j]
            n = p["prompt_tokens"]
            if meta["kind"] == "main":
                for name in (p["domain"], "all"):
                    prefill[name].append(q[:n])
                    decode[name].append(q[n:])
            else:
                long[p["domain"]].append(q[:n])
    rng = np.random.default_rng(141)
    for domain, reqs in prefill.items():
        rng.shuffle(reqs)
        x = np.concatenate(reqs, axis=0)
        for m in (128, 256, 512, 1024, 2048, 4096, 8192):
            for i in range(0, len(x) - m + 1, m):
                add_selected(groups, "packed", domain, "prefill", m, x[i : i + m])
    for domain, reqs in long.items():
        for seq in reqs:
            for m in (512, 1024, 2048, 4096, 7168):
                for i in range(0, len(seq) - m + 1, m):
                    add_selected(groups, "long", domain, "prefill", m, seq[i : i + m])
    for domain, reqs in decode.items():
        # One row per independent request. Equal position prevents adjacent
        # tokens from one answer landing in a decode batch together.
        for j in range(max(map(len, reqs))):
            live = [seq[j] for seq in reqs if len(seq) > j]
            rng.shuffle(live)
            x = np.stack(live)
            for m in (8, 16, 32, 64, 128):
                for i in range(0, len(x) - m + 1, m):
                    add_selected(groups, "aligned", domain, "decode", m, x[i : i + m])
    panels = []
    for items in groups.values():
        record = items[0][0]
        frames = [x[1] for x in items]
        t = pd.DataFrame(
            {
                k: np.concatenate([f[k] for f in frames])
                if isinstance(frames[0][k], np.ndarray)
                else np.repeat([f[k] for f in frames], L)
                for k in frames[0]
            }
        )
        m = record["m"]
        t["m"] = m
        row = summary(t)
        panels.append(
            dict(**record, **row, uniform_expected=E * (1 - (1 - K / E) ** m))
        )
    write(pd.DataFrame(panels), out / "matched_windows.csv")


def age_profile(root, out):
    rows = []
    for path in sorted(root.glob("*.json")):
        a, x = read(root, path.stem, False)
        if a["kind"] != "main":
            continue
        prompt = np.array([r["prompt_tokens"] for r in a["requests"]])
        for step, (i, j) in enumerate(zip(x["offsets"], x["offsets"][1:])):
            if not x["decode"][i:j].all():
                continue
            ages = x["pos"][i:j] - prompt[x["req"][i:j]]
            m = j - i
            c = histogram(x["ids"][i:j])
            assert len(np.unique(x["req"][i:j])) == m
            assert ages.min() >= 0
            rows.append(
                {
                    "m": m,
                    "tag": path.stem,
                    "step": step,
                    "age": "first 8"
                    if ages.max() < 8
                    else ("later" if ages.min() >= 8 else "mixed"),
                    "act": (c > 0).sum(1),
                    "peak": c.max(1),
                }
            )
    full = pd.DataFrame(
        {
            k: np.concatenate([s[k] for s in rows])
            if isinstance(rows[0][k], np.ndarray)
            else np.repeat([s[k] for s in rows], L)
            for k in rows[0]
        }
    )
    f = full.groupby(["m", "age"]).agg(
        layer_calls=("m", "size"),
        active_mean=("act", "mean"),
        active_median=("act", "median"),
        peak_mean=("peak", "mean"),
        peak_median=("peak", "median"),
        peak_max=("peak", "max"),
    )
    write(f.reset_index(), out / "decode_age.csv")


def tail_profile(stats, out):
    df = pd.read_csv(stats / "calls.csv.gz", dtype={"bucket": str})
    rows = []
    key = ["kind", "phase", "bucket"]
    with np.load(stats / "counts.npz") as w:
        for tag in w.files:
            hist = w[tag].astype(np.int32)
            s = df[df.tag == tag].query("layer==0").sort_values("step")
            for group, g in s.groupby(key, sort=False):
                c = hist[g.step.to_numpy()]
                b = np.where(g.m.to_numpy() <= 2048, 64, 128)[:, None, None]
                t = (c + b - 1) // b
                base = dict(zip(key, group))
                for cut in (1, 2, 4, 8, 16, 32):
                    use = t >= cut
                    rows.append(
                        dict(
                            **base,
                            at_least_tiles=cut,
                            calls=use.shape[0] * L,
                            calls_touched=use.any(-1).sum(),
                            active=(c > 0).sum(),
                            experts=use.sum(),
                            rows=c.sum(),
                            hot_rows=c[use].sum(),
                            tiles=t.sum(),
                            hot_tiles=t[use].sum(),
                        )
                    )
    g = (
        pd.DataFrame(rows)
        .groupby(key + ["at_least_tiles"], sort=False, as_index=False)
        .sum()
    )
    g["call_share"] = g.calls_touched / g.calls
    g["active_share"] = g.experts / g.active
    g["route_share"] = g.hot_rows / g.rows
    g["tile_share"] = g.hot_tiles / g.tiles
    # Grouped prefill starts at 513 tokens. Ignore detailed burst/medium rows.
    write(
        g[g.bucket.isin(["513-1023", "1024-2048", "2049-4096", "4097-8192"])],
        out / "prefill_tails.csv",
    )
    s = []
    groups = [("short 2K", 2049, 3000), ("4K", 3001, 6000), ("8K", 6001, 8192)]
    for label, lo, hi in groups:
        for kind in ("long", "main"):
            block = df[df.m.between(lo, hi) & (df.kind == kind)]
            for domain in ("all", *DOMAINS):
                v = block if domain == "all" else block[block.domain == domain]
                if len(v):
                    s.append(dict(kind=kind, size=label, domain=domain, **summary(v)))
    write(pd.DataFrame(s), out / "prefill_sizes.csv")
    # An all-hot launch at M=1 is forced by top-k routing and carries no
    # evidence about skew. Count it separately.
    q = df[(df.m > 1) & (df.kind == "main")]
    write(aggregate(q, ["phase", "branch"]), out / "nonsingleton.csv")


def agreement(stats, out):
    f = pd.read_csv(stats / "experts.csv.gz")
    layers = []
    for (kind, phase, l), q in f.groupby(["kind", "phase", "layer"]):
        d = {k: v.sort_values("expert") for k, v in q.groupby("domain")}
        for a, b in [("coding", "gsm8k"), ("coding", "general"), ("general", "gsm8k")]:
            if a not in d or b not in d:
                continue
            aa = d[a]
            bb = d[b]
            ia = set(aa.loc[aa["rank"] <= 8, "expert"])
            ib = set(bb.loc[bb["rank"] <= 8, "expert"])
            l1 = aa.route_share.to_numpy() - bb.route_share.to_numpy()
            layers.append(
                {
                    "kind": kind,
                    "phase": phase,
                    "layer": l,
                    "domain_a": a,
                    "domain_b": b,
                    "tv": 0.5 * abs(l1).sum(),
                    "shared_top8": len(ia & ib),
                    "same_top1": int(
                        aa.token_rate.to_numpy().argmax()
                        == bb.token_rate.to_numpy().argmax()
                    ),
                }
            )
    write(pd.DataFrame(layers), out / "domain_overlap.csv")


if __name__ == "__main__":
    out = Path("results/int4")
    windows(Path("runs/int4"), out)
    age_profile(Path("runs/int4"), out)
    tail_profile(out, out)
    agreement(out, out)
