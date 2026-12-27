"""Load generator captures and compute per-layer, per-expert scheduling features."""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

L, E, K = 40, 256, 8
DOMAINS = ("coding", "gsm8k", "general")
LAYERS = np.arange(L, dtype=np.int32)
BINS = (0, 1, 4, 8, 16, 32, 64, 128, 256, 512, 1023, 2048, 4096, 8192)
BIN_NAMES = [
    "1" if hi == 1 else f"{lo + 1}-{hi}" for lo, hi in itertools.pairwise(BINS)
]


def bin_name(m):
    return BIN_NAMES[np.searchsorted(BINS, m) - 1]


def schedule(m):
    if m <= 128:
        return "route-ranks", 1 if m == 1 else 8 if m <= 16 else 16
    if m <= 512:
        return "medium", 64
    if m < 1024:
        return "sorted", 64
    if m <= 2048:
        return "valid64", 64
    return "valid128", 128


def read(root, tag, weights=True):
    path = Path(root) / tag
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz")) as z:
        data = {k: z[k] for k in z.files if weights or k != "weights"}
    assert data["ids"].shape == (meta["tokens"], L, K) and data["ids"].dtype == np.uint8
    assert data["offsets"][0] == 0 and data["offsets"][-1] == len(data["ids"])
    assert np.all(np.diff(data["offsets"]) > 0)
    assert meta["steps"] == len(data["offsets"]) - 1
    data["domain"] = np.array([p["domain"] for p in meta["requests"]])[data["req"]]
    return meta, data


def histogram(ids, weights=None):
    assert ids.ndim == 3 and ids.shape[1:] == (L, K)
    bins = ids + LAYERS[:, None] * E
    w = weights.ravel() if weights is not None else None
    x = np.bincount(bins.ravel(), weights=w, minlength=L * E).reshape(L, E)
    if w is None:
        assert np.all(x.sum(1) == len(ids) * K)
        if ids.size:
            assert x.max() <= len(ids)
        return x.astype(np.int32)
    assert np.allclose(x.sum(1), len(ids), atol=0.001)
    return x


def overlap(a, b):
    assert a.shape == b.shape
    n = len(a)
    found = np.empty((n, L), np.uint8)
    for i in range(0, n, 2048):
        x = a[i : i + 2048]
        y = b[i : i + 2048]
        found[i : i + len(x)] = (x[:, :, :, None] == y[:, :, None, :]).any(-1).sum(-1)
    return found


def features(c, m):
    """One row for each layer of ONE kernel invocation. Use integer counts."""
    assert c.shape == (L, E) and np.all(c.sum(1) == m * K)
    branch, b = schedule(m)
    sorted_counts = np.sort(c, axis=1)
    live = (c > 0).sum(1)
    peak = sorted_counts[:, -1]
    routes = m * K
    tiles = (c + b - 1) // b
    n = tiles.sum(1)
    rem = c % b
    hot128 = c > 7 * 128
    large = (c + 127) // 128
    work = large.sum(1)
    hot128_tiles = (large * hot128).sum(1)
    top8 = sorted_counts[:, -K:].sum(1)
    small_tail = (rem > 0) & (rem <= 16)
    partial = (rem > 0) & (rem <= b // 2)
    return {
        "layer": LAYERS,
        "active": live,
        "peak": peak,
        "top8": top8,
        "p50_count": sorted_counts[:, 127],
        "p95_count": sorted_counts[:, 243],
        "p99_count": sorted_counts[:, 253],
        "peak_over_uniform": peak * (E / routes),
        "eff_experts": routes**2 / (c.astype(np.float64) ** 2).sum(1),
        "top8_share": top8 / routes,
        "all_hot": top8 == routes,
        "expert_ge2": (c >= 2).sum(1),
        "singletons": (c == 1).sum(1),
        "routes_shared": np.where(c > 1, c, 0).sum(1),
        "tiles": n,
        "max_tiles": tiles.max(1),
        "last_half": partial.sum(1),
        "le16_tiles": small_tail.sum(1) if b > 16 else n,
        "le16_routes": (rem * small_tail).sum(1) if b > 16 else np.full(L, routes),
        "tile_fill": routes / (b * n),
        "tiles128": work,
        "hot128_experts": hot128.sum(1),
        "hot128_routes": (c * hot128).sum(1),
        "hot128_tiles": hot128_tiles,
        "hot128_tile_share": hot128_tiles / work,
        "hot64_experts": (c > 448).sum(1),
        "hot64_routes": (c * (c > 448)).sum(1),
        "hot128_layer": peak > 896,
        "hot64_layer": peak > 448,
        "branch": branch,
        "rows": b,
    }


def launches(meta, data, ids=None):
    ids = data["ids"] if ids is None else ids
    offsets = data["offsets"]
    assert np.diff(offsets).max() <= 8192
    mats = np.empty((len(offsets) - 1, L, E), dtype=np.uint16)
    block = {}
    for j, (a, b) in enumerate(itertools.pairwise(offsets)):
        m = int(b - a)
        d = int(data["decode"][a:b].sum())
        phase = "decode" if d == m else ("prefill" if not d else "mixed")
        ds = np.unique(data["domain"][a:b])
        domain = ds[0] if len(ds) == 1 else "mixed"
        count = histogram(ids[a:b])
        mats[j] = count
        row = features(count, m)
        row.update(
            tag=meta["tag"],
            kind=meta["kind"],
            step=j,
            phase=phase,
            domain=domain,
            m=m,
            decode_tokens=d,
            requests=len(np.unique(data["req"][a:b])),
            bucket=bin_name(m),
        )
        if j == 0:
            for key, value in row.items():
                dtype = object if isinstance(value, str) else np.asarray(value).dtype
                block[key] = np.empty(len(mats) * L, dtype=dtype)
        for key, value in row.items():
            block[key][j * L : (j + 1) * L] = value
    return pd.DataFrame(block), mats


def summary(g):
    n = g.shape[0]
    assert n % L == 0
    routes = int(g.m.sum() * K)
    p = lambda arr, q: float(np.quantile(arr, q))
    return {
        "steps": n // L,
        "layer_calls": n,
        "tokens": int(g.m.sum() // L),
        "m_min": int(g.m.min()),
        "m_max": int(g.m.max()),
        "active_mean": g.active.mean(),
        "active_p50": p(g.active, 0.5),
        "active_p05": p(g.active, 0.05),
        "active_p95": p(g.active, 0.95),
        "mean_peak": g.peak.mean(),
        "peak_p50": p(g.peak, 0.5),
        "peak_p95": p(g.peak, 0.95),
        "peak_p99": p(g.peak, 0.99),
        "peak_max": int(g.peak.max()),
        "peak_rate_p50": p(g.peak / g.m, 0.5),
        "peak_rate_p95": p(g.peak / g.m, 0.95),
        "top8_p50": p(g.top8_share, 0.5),
        "top8_p95": p(g.top8_share, 0.95),
        "all_hot": int(g.all_hot.sum()),
        "hot128_calls": int(g.hot128_layer.sum()),
        "hot128_experts": int(g.hot128_experts.sum()),
        "hot128_call_rate": g.hot128_layer.mean(),
        "hot128_route_fraction": g.hot128_routes.sum() / routes,
        "hot128_tile_fraction": g.hot128_tiles.sum() / g.tiles128.sum(),
        "hot128_expert_fraction": g.hot128_experts.sum() / g.active.sum(),
        "hot64_calls": int(g.hot64_layer.sum()),
        "hot64_route_fraction": g.hot64_routes.sum() / routes,
        "avg_effective": g.eff_experts.mean(),
        "routes_shared": g.routes_shared.sum() / routes,
        "singleton_fraction": g.singletons.sum() / g.active.sum(),
        "tail_half_fraction": g.last_half.sum() / g.tiles.sum(),
        "short_tile_fraction": g.le16_tiles.sum() / g.tiles.sum(),
        "short_route_fraction": g.le16_routes.sum() / routes,
        "avg_fill": routes / (g.rows * g.tiles).sum(),
    }


def aggregate(frame, keys):
    rows = []
    for values, g in frame.groupby(keys, sort=False, observed=True):
        if not isinstance(values, tuple):
            values = (values,)
        row = dict(zip(keys, values))
        rows.append(dict(**row, **summary(g)))
    return pd.DataFrame(rows)
