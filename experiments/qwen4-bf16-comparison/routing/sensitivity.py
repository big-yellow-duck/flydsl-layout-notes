"""Robustness checks on chat templates, reasoning and fresh BF16 generation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from analyze import write
from distribution import K, L, histogram, launches, overlap, read


def sequences(path, kind=None, tags=None):
    out = {}
    for f in sorted(Path(path).glob("*.json")):
        if tags is not None and f.stem not in tags:
            continue
        if kind and json.loads(f.read_text())["kind"] != kind:
            continue
        meta, x = read(path, f.stem, False)
        assert meta["kind"] != "pair"
        for j, r in enumerate(meta["requests"]):
            assert r["uid"] not in out
            keep = x["req"] == j
            if "repeat" in x:
                keep &= ~x["repeat"]
            n = r["prompt_tokens"]
            tok = x["tok"][keep]
            ids = x["ids"][keep]
            assert n + r["output_tokens"] == len(tok) + 1
            out[r["uid"]] = {
                "tag": f.stem,
                "domain": r["domain"],
                "prompt": tok[:n],
                "prefill": ids[:n],
                "generated": np.append(tok[n:], r["last_token"]),
                "decode": ids[n:],
                "finish": r["finish"],
            }
            if "phase" in x:
                phase = x["phase"][keep]
                for label, code in [("reasoning", 1), ("answer", 3)]:
                    out[r["uid"]][label] = ids[phase == code]
    return out


def describe(q, phase, a=0, b=None):
    rows = []
    for domain in ("all", "coding", "gsm8k", "general"):
        arrays = [s[phase][a:b] for s in q if s["domain"] == domain or domain == "all"]
        arrays = [x for x in arrays if len(x)]
        if not arrays:
            continue
        n = sum(map(len, arrays))
        c = histogram(np.concatenate(arrays))
        t = np.sort(c, axis=1)
        common = sum(overlap(x[1:], x[:-1]).sum() for x in arrays if len(x) > 1)
        rows.append(
            {
                "domain": domain,
                "requests": len(arrays),
                "tokens": n,
                "peak_p50": np.median(t[:, -1] / n),
                "peak_p95": np.quantile(t[:, -1] / n, 0.95),
                "top8_p50": np.median(t[:, -8:].sum(1) / (K * n)),
                "adjacent_shared": common / ((n - len(arrays)) * L)
                if n > len(arrays)
                else np.nan,
                "effective_p50": np.median(
                    (K * n) ** 2 / (t.astype(np.float64) ** 2).sum(1)
                ),
            }
        )
    return rows


def add_summary(rows, study, arm, *args):
    for item in describe(*args):
        rows.append(dict(study=study, arm=arm, **item))


def agreement(a, b, name):
    rows = []
    for k, r in b.items():
        src = a[k]
        assert np.array_equal(r["prompt"], src["prompt"])
        n = min(len(r["generated"]), len(src["generated"]))
        mismatch = np.flatnonzero(r["generated"][:n] != src["generated"][:n])
        prefix = int(mismatch[0]) if len(mismatch) else n
        length = min(prefix, len(r["decode"]), len(src["decode"]))
        p = overlap(src["prefill"], r["prefill"])
        common = overlap(src["decode"][:length], r["decode"][:length])
        rows.append(
            {
                "study": name,
                "uid": k,
                "tag": r["tag"],
                "domain": r["domain"],
                "first_equal": bool(prefix),
                "common_output_prefix": prefix,
                "compared_outputs": n,
                "compared_decode_inputs": length,
                "output_prefix_equal": not len(mismatch),
                "prompt_length": len(p),
                "prompt_top8_overlap": p.mean() / K,
                "decode_top8_overlap": common.mean() / K if length else np.nan,
                "output_length": len(r["generated"]),
                "finish": r["finish"],
            }
        )
    return rows


def native_frames(root, orig, out):
    tables = []
    for f in sorted(root.glob("*.json")):
        m, x = read(root, f.stem, False)
        s, y = read(orig, f.stem, False)
        assert [p["uid"] for p in m["requests"]] == [p["uid"] for p in s["requests"]]
        # These are naturally generated independent decodes. Compare only
        # iterations with identical request composition and query lengths.
        a, ca = launches(m, x)
        b, cb = launches(s, y)
        for idx in range(min(m["steps"], s["steps"])):
            i, j = x["offsets"][idx : idx + 2]
            k, l = y["offsets"][idx : idx + 2]
            if not np.array_equal(x["req"][i:j], y["req"][k:l]):
                continue
            if not np.array_equal(x["pos"][i:j], y["pos"][k:l]):
                continue
            r = a.iloc[idx * L : (idx + 1) * L]
            q = b.iloc[idx * L : (idx + 1) * L]
            tables.append(
                pd.DataFrame(
                    {
                        "tag": f.stem,
                        "step": idx,
                        "phase": r.phase.iat[0],
                        "m": r.m.iat[0],
                        "layer": np.arange(L),
                        "bf16_active": r.active.to_numpy(),
                        "int4_active": q.active.to_numpy(),
                        "bf16_peak": r.peak.to_numpy(),
                        "int4_peak": q.peak.to_numpy(),
                        "bf16_top8": r.top8_share.to_numpy(),
                        "int4_top8": q.top8_share.to_numpy(),
                        "bf16_hot": touched(ca[idx]),
                        "int4_hot": touched(cb[idx]),
                    }
                )
            )
    if not tables:
        return
    full = pd.concat(tables)
    write(full, out / "native_same_batches.csv.gz")
    g = full.groupby(["tag", "phase", "m"]).agg(
        layer_calls=("layer", "size"),
        bf16_active=("bf16_active", "mean"),
        int4_active=("int4_active", "mean"),
        bf16_peak=("bf16_peak", "median"),
        int4_peak=("int4_peak", "median"),
        bf16_top8=("bf16_top8", "median"),
        int4_top8=("int4_top8", "median"),
        bf16_hot=("bf16_hot", "sum"),
        int4_hot=("int4_hot", "sum"),
    )
    write(g.reset_index(), out / "native_batches.csv")


def touched(c):
    return np.max(c, axis=-1) > 896


def process(root, out):
    q = sequences(root / "int4", "main")
    thinking = sequences(root / "int4", "sensitivity")
    rows = []
    checks = []
    if thinking:
        add_summary(rows, "thinking", "off", [q[k] for k in thinking], "decode")
        add_summary(rows, "thinking", "high", thinking.values(), "decode")
        # Restrict both to identical generated-input counts within each request.
        lengths = {
            k: min(len(q[k]["decode"]), len(v["decode"])) for k, v in thinking.items()
        }
        for name, cohort in [("off", q), ("high", thinking)]:
            args = [
                dict(cohort[k], decode=cohort[k]["decode"][:n])
                for k, n in lengths.items()
            ]
            add_summary(rows, "thinking_equal_length", name, args, "decode")
    add_summary(rows, "template", "all", q.values(), "prefill")
    qs = list(q.values())
    start = next(
        i for i, x in enumerate(zip(*(r["prompt"] for r in qs))) if len(set(x)) > 1
    )
    end = next(
        i
        for i, x in enumerate(zip(*(r["prompt"][::-1] for r in qs)))
        if len(set(x)) > 1
    )
    assert (start, end) == (16, 7)
    add_summary(rows, "template", "exclude_common_16_and_7", qs, "prefill", start, -end)
    bf_root = root / "full-bf16"
    tags = [f.stem for f in bf_root.glob("full-*.json")]
    if tags:
        quant = sequences(root / "full", tags=tags)
        bf = sequences(bf_root, tags=tags)
        assert set(bf) == set(quant)
        checks += agreement(quant, bf, "full_bf16")
        for label, data in [("int4", quant), ("bf16", bf)]:
            for phase in ("prefill", "reasoning", "answer", "decode"):
                add_summary(rows, "fresh_" + phase, label, data.values(), phase)
        native_frames(bf_root, root / "full", out)
    write(pd.DataFrame(rows), out / "sensitivity.csv")
    if checks:
        write(pd.DataFrame(checks), out / "paired_requests.csv")


if __name__ == "__main__":
    process(Path("runs"), Path("results/controls"))
