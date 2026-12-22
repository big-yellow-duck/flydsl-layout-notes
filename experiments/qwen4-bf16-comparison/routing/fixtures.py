"""Small real route tensors for graph-benchmark inputs. Does not run benchmarks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from distribution import E, K, read


def actual_cases(df):
    # Choose the nearest observed layer to a quantile of per-layer peak rows.
    # Tie-break by distance to typical active count and stable trace order.
    def choose(g, label, quantiles=(0.5, 0.95)):
        if g.empty:
            return
        g = g.copy()
        refs = g.peak / g.m
        for q in quantiles:
            g["err"] = (refs - refs.quantile(q)).abs()
            g["active_gap"] = (g.active - g.active.median()).abs()
            g["len_gap"] = (g.m - g.m.median()).abs()
            r = g.sort_values(
                ["err", "active_gap", "len_gap", "tag", "step", "layer"]
            ).iloc[0]
            yield f"{label}-p{round(q * 100)}", r

    main = df[df.kind.isin(["main", "full"])]
    decode = main.query("phase=='decode'")
    for m in (1, 2, 4, 8, 16, 32, 62, 64):
        g = decode[decode.m == m]
        yield from choose(g, f"decode-m{m}", (0.5,) if m == 1 else (0.5, 0.95))
    if "answer_rows" in decode:
        for stage in ("initial", "rolling"):
            at_capacity = decode[(decode.m == 64) & (decode.queue_stage == stage)]
            yield from choose(at_capacity, f"decode-m64-{stage}")
        for name in ("reasoning", "answer"):
            majority = decode[decode[name + "_rows"] * 2 > decode.m]
            for low, high in ((2, 8), (9, 16), (17, 32), (33, 64)):
                g = majority[majority.m.between(low, high)]
                yield from choose(g, f"{name}-majority-{low}-{high}")
    for phase in ("prefill", "mixed"):
        group = main[main.phase == phase]
        for low, high in (
            (1, 128),
            (129, 512),
            (513, 1023),
            (1024, 2048),
            (2049, 4096),
            (4097, 8192),
        ):
            g = group[group.m.between(low, high)]
            yield from choose(g, f"{phase}-{low}-{high}")
    for domain in ("coding", "gsm8k", "general"):
        for low, high in ((2049, 3000), (3001, 6000), (6001, 8192)):
            g = df[
                (df.kind == "long") & (df.domain == domain) & df.m.between(low, high)
            ]
            yield from choose(g, f"{domain}-long-{high}")


def save_cases(root, stats, out):
    cols = {
        "tag",
        "step",
        "layer",
        "phase",
        "domain",
        "kind",
        "m",
        "active",
        "peak",
        "top8_share",
        "hot128_experts",
        "hot128_tile_share",
        "contents",
        "reasoning_rows",
        "answer_rows",
        "prefill_rows",
        "delimiter_rows",
        "repeat_rows",
        "no_delimiter_rows",
        "queue_stage",
        "coding_rows",
        "gsm8k_rows",
        "general_rows",
    }
    df = pd.read_csv(Path(stats) / "calls.csv.gz", usecols=lambda k: k in cols)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    selected = list(actual_cases(df))
    for tag in sorted({r.tag for _, r in selected}):
        meta, data = read(root, tag)
        for label, r in selected:
            if r.tag != tag:
                continue
            i = int(r.step)
            l = int(r.layer)
            a, b = data["offsets"][i : i + 2]
            ix = np.ascontiguousarray(data["ids"][a:b, l], np.int32)
            w = np.ascontiguousarray(data["weights"][a:b, l], np.float32)
            count = np.bincount(ix.flatten(), minlength=E)
            assert ix.shape == w.shape == (r.m, K) and np.allclose(w.sum(1), 1)
            assert count.max() == r.peak and np.count_nonzero(count) == r.active
            assert int((count >= 897).sum()) == r.hot128_experts
            assert np.isfinite(w).all() and (np.diff(np.sort(ix, axis=1)) > 0).all()
            f = out / (label + ".npz")
            np.savez_compressed(f, topk_ids=ix, topk_weights=w)
            with np.load(f) as z:
                assert np.array_equal(z["topk_ids"], data["ids"][a:b, l])
                assert np.array_equal(z["topk_weights"], data["weights"][a:b, l])
            cases.append(
                {
                    "case": label,
                    "mode": meta["mode"],
                    "tag": tag,
                    "step": i,
                    "layer": l,
                    "phase": r.phase,
                    "domain": r.domain,
                    "m": int(r.m),
                    "active": int(r.active),
                    "peak": int(r.peak),
                    "top8_share": r.top8_share,
                    "hot128_experts": int(r.hot128_experts),
                    "hot128_tile_share": r.hot128_tile_share,
                    **{
                        k: r[k]
                        for k in r.index
                        if k.endswith("_rows") or k in ("contents", "queue_stage")
                    },
                }
            )
    df = pd.DataFrame(cases).sort_values(["m", "phase", "case"])
    df.to_csv(out / "manifest.csv", index=False)
    print(len(df), "verified fixtures saved to", out)


def load(path, device="cuda"):
    """Return contiguous (topk_weights, topk_ids) in vLLM's argument order."""
    import torch

    with np.load(path) as z:
        return tuple(
            torch.from_numpy(z[k]).to(device) for k in ("topk_weights", "topk_ids")
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/int4")
    p.add_argument("--stats", default="results/int4")
    p.add_argument("--out", default="replays/int4")
    opt = p.parse_args()
    save_cases(opt.root, opt.stats, opt.out)
