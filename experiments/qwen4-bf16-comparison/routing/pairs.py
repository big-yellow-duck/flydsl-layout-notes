"""Separate the effect of weight precision from replaying histories as prompts.

Every forced ID must have been produced on the very same input token history.
Rebin only after validating the full token sequence and all positions. These
rebinned step counts are estimates of what the original scheduler would see.
"""

import argparse
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from analyze import write
from distribution import LAYERS, E, K, L, bin_name, histogram, overlap, read, schedule


def read_replay(root, source):
    mapping = {}
    for path in sorted(root.glob("pair-*.json")):
        meta, x = read(root, path.stem, False)
        assert (
            meta["kind"] == "pair" and meta["steps"] >= 1 and meta["decode_tokens"] == 0
        )
        if "weight_checks" in meta:
            if root.name.endswith("bf16"):
                assert meta["mode"] == "bf16"
                assert meta["weight_checks"]["bf16_staged_tensors_sampled"] == 80
            else:
                assert meta["mode"] == "int4"
                assert meta["weight_checks"]["w4_expert_matrices"] == 30720
        for j, p in enumerate(meta["requests"]):
            tag, k = p["source"], p["source_request"]
            src, ref = source[tag]
            q = src["requests"][k]
            mask = x["req"] == j
            idx = np.flatnonzero(ref["req"] == k)
            assert p["uid"] == q["uid"] and p["input_sha256"] == q["input_sha256"]
            positions = ref["pos"][idx]
            assert np.array_equal(x["pos"][mask], np.arange(positions.max() + 1))
            assert np.array_equal(x["tok"][mask][positions], ref["tok"][idx])
            assert (tag, k) not in mapping
            mapping[tag, k] = (path.stem, j)
            if "paired" not in ref:
                ref["paired"] = np.empty_like(ref["ids"])
            ref["paired"][idx] = x["ids"][mask][positions]
    assert len(mapping) == sum(len(m["requests"]) for m, x in source.values())
    for m, x in source.values():
        x[root.name] = x.pop("paired")
    return mapping


def phase_masks(data):
    keep = ~data["repeat"] if "repeat" in data else np.ones(len(data["req"]), bool)
    yield "prefill", (~data["decode"]) & keep
    yield "decode", data["decode"] & keep
    if "phase" in data:
        for i, name in enumerate(
            ("reasoning", "delimiter", "answer", "no_delimiter"), 1
        ):
            yield name, (data["phase"] == i) & keep


def pooled_rows(pooled):
    """Compare normalized layer histograms, independently of batch sizes."""
    for key, (a, b) in pooled.items():
        name, kind, phase, domain = key
        denom = a.sum(1, keepdims=True)
        assert np.array_equal(denom, b.sum(1, keepdims=True))
        p = a / denom
        q = b / denom
        layer = pd.DataFrame(
            {
                "comparison": name,
                "kind": kind,
                "phase": phase,
                "domain": domain,
                "layer": LAYERS,
                "tokens": denom[:, 0] // K,
                "total_variation": np.abs(p - q).sum(1) / 2,
                "same_top1": p.argmax(1) == q.argmax(1),
            }
        )
        for suffix, v in [("a", p), ("b", q)]:
            layer["peak_rate_" + suffix] = v.max(1) * K
            layer["top8_share_" + suffix] = np.sort(v, axis=1)[:, -K:].sum(1)
            layer["effective_" + suffix] = 1 / np.sum(v * v, axis=1)
        yield layer


def export_counts(pooled, out):
    """Give both precisions the same layer-by-ID layout as observed generation."""
    for index, precision in enumerate(("int4", "bf16")):
        wide = []
        for (comparison, kind, phase, domain), pair in sorted(pooled.items()):
            if comparison != "precision":
                continue
            counts = pair[index]
            assert np.all(counts.sum(1) == counts[0].sum()) and counts[0].sum() % K == 0
            info = pd.DataFrame(
                {
                    "kind": kind,
                    "domain": domain,
                    "phase": phase,
                    "layer": LAYERS,
                    "tokens": counts[0].sum() // K,
                }
            )
            wide.append(
                pd.concat(
                    [
                        info,
                        pd.DataFrame(counts, columns=[f"E{i:03d}" for i in range(E)]),
                    ],
                    axis=1,
                )
            )
        write(
            pd.concat(wide, ignore_index=True),
            out / (precision + "_activation_counts.csv"),
        )


def step_keys(meta, data):
    offsets = data["offsets"]
    m = np.diff(offsets)
    dec = np.add.reduceat(data["decode"].astype(np.int64), offsets[:-1])
    table = pd.DataFrame(
        {
            "kind": meta["kind"],
            "tag": meta["tag"],
            "phase": np.where(
                dec == m, "decode", np.where(dec == 0, "prefill", "mixed")
            ),
            "step": np.arange(len(m)),
            "m": m,
            "branch": [schedule(n)[0] for n in m],
            "bucket": [bin_name(n) for n in m],
        }
    )
    return table


def step_counts(ids, offsets):
    # Keep the signed type for subtraction. The maximum count is bounded
    # by the 8,192-token step, so signed 16-bit counts and deltas are exact.
    assert max(np.diff(offsets)) <= 8192
    return np.stack(
        [histogram(ids[a:b]) for a, b in itertools.pairwise(offsets)]
    ).astype(np.int16)


def compare_calls(keys, ca, cb, name):
    na = ca.reshape(-1, E)
    nb = cb.reshape(-1, E)
    df = keys.loc[keys.index.repeat(L)].reset_index(drop=True)
    df["layer"] = np.tile(LAYERS, len(keys))
    df["comparison"] = name
    df["tv"] = np.abs(na - nb).sum(1) / (2 * K * df.m)
    df["peak_a"] = na.max(1)
    df["peak_b"] = nb.max(1)
    df["active_a"] = (na > 0).sum(1)
    df["active_b"] = (nb > 0).sum(1)
    df["top8_a"] = np.sort(na, axis=1)[:, -K:].sum(1) / (K * df.m)
    df["top8_b"] = np.sort(nb, axis=1)[:, -K:].sum(1) / (K * df.m)
    for suffix, c in [("a", na), ("b", nb)]:
        t = (c + 127) // 128
        df["tiles_" + suffix] = t.sum(1)
        df["hot_tiles_" + suffix] = np.where(c > 896, t, 0).sum(1)
        df["has_hot_" + suffix] = c.max(1) > 896
    df["flipped_hot_experts"] = np.logical_xor(na > 896, nb > 896).sum(1)
    df["either_hot_experts"] = ((na > 896) | (nb > 896)).sum(1)
    return df


def produce(orig, quant, base, out):
    source = {p.stem: read(orig, p.stem, False) for p in sorted(orig.glob("*.json"))}
    qmap = read_replay(quant, source)
    bmap = read_replay(base, source)
    assert qmap == bmap
    matches = defaultdict(lambda: np.zeros((L, K + 1), np.int64))
    pooled = defaultdict(lambda: np.zeros((2, L, E), np.int64))
    hist = {}
    long_quant = {}
    comparisons = []
    for tag, (meta, data) in source.items():
        assert np.array_equal(data[base.name][:, 0, :], data[quant.name][:, 0, :]), tag
        for name, a, b in (
            ("precision", data[quant.name], data[base.name]),
            ("replay", data["ids"], data[quant.name]),
            ("combined", data["ids"], data[base.name]),
        ):
            same = overlap(a, b)
            for domain in ("all", *np.unique(data["domain"])):
                for phase, mask in phase_masks(data):
                    if domain != "all":
                        mask &= data["domain"] == domain
                    if not mask.any():
                        continue
                    freq = np.bincount(
                        (same[mask] + LAYERS * (K + 1)).ravel(), minlength=L * (K + 1)
                    )
                    key = (name, meta["kind"], phase, domain)
                    matches[key] += freq.reshape(L, K + 1)
                    idx = np.flatnonzero(mask)
                    for start in range(0, len(idx), 8192):
                        ix = idx[start : start + 8192]
                        pooled[key][0] += histogram(a[ix])
                        pooled[key][1] += histogram(b[ix])
        # Compute launch-level deltas in bounded blocks without retaining
        # all three [steps, layers, experts] matrices at the same time.
        keys = step_keys(meta, data)
        hist[tag] = np.empty((len(keys), L, E), np.uint16)
        if meta["kind"] == "long":
            long_quant[tag] = np.empty_like(hist[tag])
        for start in range(0, len(keys), 256):
            end = min(start + 256, len(keys))
            offsets = data["offsets"][start : end + 1]
            observed, w4, bf = (
                step_counts(data[k], offsets) for k in ("ids", quant.name, base.name)
            )
            hist[tag][start:end] = bf
            if meta["kind"] == "long":
                long_quant[tag][start:end] = w4
            for name, ca, cb in (
                ("precision", w4, bf),
                ("replay", observed, w4),
                ("combined", observed, bf),
            ):
                comparisons.append(compare_calls(keys.iloc[start:end], ca, cb, name))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "rebinned_bf16.npz", **hist)
    if long_quant:
        np.savez_compressed(out / "long_int4.npz", **long_quant)
    export_counts(pooled, out)
    layer_groups = pd.concat(pooled_rows(pooled), ignore_index=True)
    write(layer_groups, out / "pooled_by_layer.csv")
    fields = ["comparison", "kind", "phase", "domain"]
    write(
        layer_groups.drop(columns="layer").groupby(fields, as_index=False).median(),
        out / "pooled_medians.csv",
    )
    layers = []
    for key, h in matches.items():
        name, kind, phase, domain = key
        nt = h.sum(axis=1)
        assert np.all(nt == nt[0])
        row = pd.DataFrame(
            dict(
                comparison=name,
                kind=kind,
                phase=phase,
                domain=domain,
                layer=LAYERS,
                tokens=nt,
                same_set=h[:, 8] / nt,
                top8_overlap=h.dot(np.arange(K + 1)) / (nt * K),
                **{f"match{k}": h[:, k] for k in range(K + 1)},
            )
        )
        layers.append(row)
    perlayer = pd.concat(layers, ignore_index=True)
    write(perlayer, out / "overlap_by_layer.csv")
    overall = perlayer.groupby(
        ["comparison", "kind", "phase", "domain"], as_index=False
    )[["tokens", "top8_overlap", "same_set"]].mean()
    write(overall, out / "overlap.csv")
    allrows = pd.concat(comparisons, ignore_index=True)
    del comparisons
    write(allrows, out / "comparisons.csv.gz")
    tables = []
    for group in (
        ["comparison", "kind", "phase", "branch"],
        ["comparison", "kind", "phase"],
        ["comparison", "kind", "phase", "bucket"],
    ):
        rows = []
        for key, g in allrows.groupby(group, sort=False):
            row = dict(zip(group, key))
            row.update(
                layer_calls=len(g),
                tokens=g.m.sum() // L,
                mean_tv=g.tv.mean(),
                same_trigger=(g.has_hot_a == g.has_hot_b).mean(),
                flipped_experts=g.flipped_hot_experts.sum(),
                either_hot=g.either_hot_experts.sum(),
                peak_rate_mae=((g.peak_a - g.peak_b).abs() / g.m).mean(),
            )
            for side in ("a", "b"):
                row["active_mean_" + side] = g["active_" + side].mean()
                row["peak_rate_mean_" + side] = (g["peak_" + side] / g.m).mean()
                row["top8_mean_" + side] = g["top8_" + side].mean()
                row["hot_call_fraction_" + side] = g["has_hot_" + side].mean()
                row["hot_tile_fraction_" + side] = (
                    g["hot_tiles_" + side].sum() / g["tiles_" + side].sum()
                )
            rows.append(row)
        tables.append(pd.DataFrame(rows))
    for name, t in zip(("branch", "phase", "size"), tables):
        write(t, out / (name + ".csv"))
    print(overall.query("domain=='all'").to_string(index=False))
    print(tables[0].query("branch=='valid128'").to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--from-full", action="store_true")
    args = cli.parse_args()
    prefix = "full-" if args.from_full else ""
    produce(
        Path("runs/full" if args.from_full else "runs/int4"),
        Path("runs") / (prefix + "pair-int4"),
        Path("runs") / (prefix + "pair-bf16"),
        Path("results") / (prefix + "paired"),
    )
