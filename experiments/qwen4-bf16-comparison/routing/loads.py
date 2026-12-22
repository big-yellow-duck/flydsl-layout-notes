"""How many assignments did each expert see in one actual layer call?"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from analyze import write
from distribution import E, K, L, schedule

EDGES = np.array(
    [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 448, 512, 896, 1024, 2048, 4096, 8192]
)
KEY = ["kind", "phase", "bucket", "rows"]


def compact(hist):
    """Convert counts to fractions with distinct denominators for ownership and work."""
    bands = []
    for key, g in hist.groupby(KEY, sort=False):
        base = dict(zip(KEY, key))
        upper = EDGES[np.searchsorted(EDGES, g.activations)]
        counts = g.cells.to_numpy()
        route = counts * g.activations
        b = base["rows"]
        tiles = counts * ((g.activations + b - 1) // b)
        assert counts.sum() % (L * E) == 0
        assert route.sum() % (L * K) == 0
        active = counts[g.activations > 0].sum()
        for hi in np.unique(upper):
            sel = upper == hi
            lo = EDGES[np.searchsorted(EDGES, hi) - 1] + 1 if hi > 0 else 0
            bands.append(
                {
                    **base,
                    "assignments_min": lo,
                    "assignments_max": hi,
                    "steps": counts.sum() // (L * E),
                    "tokens": route.sum() // (L * K),
                    "cells": counts[sel].sum(),
                    "routes": route[sel].sum(),
                    "tiles": tiles[sel].sum(),
                    "all_expert_share": counts[sel].sum() / counts.sum(),
                    "active_expert_share": (
                        counts[sel].sum() / active if hi > 0 else 0
                    ),
                    "route_share": route[sel].sum() / route.sum(),
                    "tile_share": tiles[sel].sum() / tiles.sum(),
                }
            )
    result = pd.DataFrame(bands)
    for k in ("all_expert_share", "active_expert_share", "route_share", "tile_share"):
        assert np.allclose(result.groupby(KEY)[k].sum(), 1)
    return result


def selector(calls):
    """Use M to select the lesson, then apply the experiment's eight-tile condition."""
    records = []
    for kind, frame in calls.groupby("kind"):
        # Combine pure and mixed prompt steps for the totals. Keep phase
        # subgroups as well, with their own denominators.
        for phase, g in [("all", frame), *frame.groupby("phase")]:
            for branch, s in g.groupby("branch"):
                eligible = s.m.gt(2048)
                touched = eligible & s.hot128_layer
                ok = s.m.gt(1)
                medium = s.m.between(129, 512)
                assert (eligible == (s.branch == "valid128")).all()
                assert (medium == (s.branch == "medium")).all()
                assert (s.loc[eligible, "tiles"] == s.loc[eligible, "tiles128"]).all()
                assert len(s) % L == 0
                records.append(
                    {
                        "kind": kind,
                        "phase": phase,
                        "branch": branch,
                        "m_min": s.m.min(),
                        "m_max": s.m.max(),
                        "layer_calls": len(s),
                        "steps": len(s) // L,
                        "step_share": len(s) / len(g),
                        "tokens": s.m.sum() // L,
                        "token_share": s.m.sum() / g.m.sum(),
                        "active_p50": s.active.median(),
                        "peak_p50": s.peak.median(),
                        "all_same_eight_m_gt_one": s.loc[ok, "all_hot"].sum(),
                        "medium_short_tile_share": s[medium].le16_tiles.sum()
                        / s.tiles.sum(),
                        "medium_short_route_share": s[medium].le16_routes.sum()
                        / (K * s.m.sum()),
                        "triggered_calls": touched.sum(),
                        "triggered_experts": s.loc[eligible, "hot128_experts"].sum(),
                        "triggered_tiles": s.loc[eligible, "hot128_tiles"].sum(),
                        "triggered_routes": s.loc[eligible, "hot128_routes"].sum(),
                        "triggered_call_share": touched.mean(),
                        "triggered_tile_share": s.loc[eligible, "hot128_tiles"].sum()
                        / s.tiles.sum(),
                        "triggered_route_share": s.loc[eligible, "hot128_routes"].sum()
                        / (K * s.m.sum()),
                        "fraction_of_phase_routes_affected": s.loc[
                            eligible, "hot128_routes"
                        ].sum()
                        / (K * g.m.sum()),
                    }
                )
    result = pd.DataFrame(records)
    assert np.allclose(
        result.groupby(["kind", "phase"])[["step_share", "token_share"]].sum(), 1
    )
    return result.sort_values(["kind", "phase", "m_min"])


def actual(out):
    # Counts in the saved tensors include every repeated position the GPU saw.
    cols = [
        "tag",
        "kind",
        "step",
        "phase",
        "bucket",
        "layer",
        "m",
        "rows",
        "tiles",
        "active",
        "max_tiles",
        "requests",
        "peak",
        "branch",
        "all_hot",
        "hot128_layer",
        "hot128_tiles",
        "hot128_experts",
        "hot128_routes",
        "tiles128",
        "le16_tiles",
        "le16_routes",
    ]
    calls = pd.read_csv(out / "calls.csv.gz", usecols=cols, dtype={"bucket": str})
    s = calls[calls.layer == 0]
    accumulate = defaultdict(lambda: np.zeros(8193, np.int64))
    decode_freq = defaultdict(lambda: np.zeros(129, np.int64))
    with np.load(out / "counts.npz") as raw:
        for tag in raw.files:
            counts = raw[tag]
            full = s[s.tag == tag].sort_values("step")
            assert counts.shape == (len(full), L, E)
            assert np.array_equal(np.arange(len(full)), full.step)
            for key, g in full.groupby(KEY, sort=False):
                for start in range(0, len(g), 128):
                    v = g.iloc[start : start + 128]
                    x = counts[v.step.to_numpy()]
                    assert np.all(x.sum(2) == v.m.to_numpy()[:, None] * K)
                    assert all(schedule(m)[1] == key[-1] for m in v.m.unique())
                    accumulate[key] += np.bincount(x.ravel(), minlength=8193)
                    if key[1] == "decode" and v.m.max() <= 128:
                        for m in v.m.unique():
                            x_m = x if (v.m == m).all() else x[v.m.to_numpy() == m]
                            decode_freq[key[0], m] += np.bincount(
                                x_m.ravel(), minlength=129
                            )
    h = pd.concat(
        [
            pd.DataFrame(
                {
                    **dict(zip(KEY, key)),
                    "activations": np.flatnonzero(freq),
                    "cells": freq[freq > 0],
                }
            )
            for key, freq in accumulate.items()
        ],
        ignore_index=True,
    )
    assert h.cells.sum() == len(calls) * E
    assert (h.cells * h.activations).sum() == calls.m.sum() * K
    write(h, out / "step_histogram.csv")
    write(compact(h), out / "load_bands.csv")
    write(selector(calls), out / "selector.csv")

    # O07 uses a 1/8/16-row batch, one routing window, and eight stripes
    # per expert for this shape. At M<=128 every stripe takes at most
    # one batch. The tile count therefore counts workgroups with math.
    small = calls[(calls.m <= 128) & (calls.phase == "decode")].copy()
    assert (small.max_tiles <= 8).all()
    records = []
    by_count = []
    for (kind, m), g in small.groupby(["kind", "m"]):
        assert len(g) % L == 0
        n = g.tiles
        assert (n >= g.active).all() and (n <= 8 * E).all()
        rows = schedule(m)[1]
        freq = decode_freq[kind, m]
        values = np.arange(len(freq))
        busy = values > rows
        assert freq.sum() == E * len(g) and freq[1:].sum() == g.active.sum()
        assert freq @ values == K * m * len(g)
        assert freq @ ((values + rows - 1) // rows) == n.sum()
        for count in np.flatnonzero(freq):
            by_count.append(
                {
                    "kind": kind,
                    "m": m,
                    "assignments": count,
                    "expert_layer_calls": freq[count],
                    "all_expert_share": freq[count] / freq.sum(),
                    "active_expert_share": freq[count] / freq[1:].sum() if count else 0,
                    "route_share": freq[count] * count / (m * K * len(g)),
                }
            )
        records.append(
            {
                "kind": kind,
                "m": m,
                "steps": len(g) // L,
                "single_token_per_request": int((g.m == g.requests).all()),
                "rows_per_batch": rows,
                "launched": E * 8,
                "math_groups_p50": n.median(),
                "math_groups_p95": n.quantile(0.95),
                "math_share": n.mean() / (E * 8),
                "batches_per_active": n.sum() / g.active.sum(),
                "extra_batches_fraction": 1 - g.active.sum() / n.sum(),
                "active_experts_with_extra_batches": freq[busy].sum() / freq[1:].sum(),
                "experts_with_extra_batches_per_layer": freq[busy].sum() / len(g),
                "routes_to_multibatch_experts": (freq[busy] @ values[busy])
                / (m * K * len(g)),
                "routes_beyond_first_batch": (freq @ np.maximum(0, values - rows))
                / (m * K * len(g)),
                "two_or_more_call_share": (g.max_tiles >= 2).mean(),
                "three_or_more_call_share": (g.max_tiles >= 3).mean(),
                "rows_utilized": m * K * len(g) / (n.sum() * rows),
                "peak_p50": g.peak.median(),
                "peak_p95": g.peak.quantile(0.95),
                "active_p50": g.active.median(),
                "uniform_active_mean": E * (1 - (1 - K / E) ** m),
            }
        )
    write(pd.DataFrame(records), out / "route_rank_work.csv")
    write(pd.DataFrame(by_count), out / "decode_histogram.csv")
    print(out, len(calls), "layer calls", len(h), "histogram bins")


if __name__ == "__main__":
    for folder in ("int4", "full"):
        root = Path("results") / folder
        if (root / "counts.npz").exists():
            actual(root)
