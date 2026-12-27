"""Choose a single physical FP8 layout before inference. No per-forward tuning."""

import json
import math
from functools import lru_cache
from pathlib import Path

import torch
from adaptive import ALL_LAYOUTS, LAYOUTS, prepare

# Counts are example call frequencies. They do not weight by M a second time.
MIXES = {
    "decode": {1: 4, 8: 1},
    "medium": {32: 1, 64: 1},
    "mixed": {1: 8, 8: 4, 32: 2, 64: 1, 256: 1},
}


def select_panel(n, k):
    """Choose a physical panel from the logical K before any padding."""
    if k % 512 == 0:
        return 32, 128
    if k % 256 == 0:
        return 32, 64
    return 64, 64


def prepare_panel(b):
    """Apply the K divisibility rule once and keep the same pack for all M."""
    rows, width = select_panel(*b.shape)
    return prepare(b, f"{rows}x{width}")


def unique_layouts(n, k):
    """Collapse equivalent physical buffers before compiling any kernels."""
    unique = {}
    for name, spec in LAYOUTS.items():
        pn, pk = spec.shape(n, k)
        signature = (spec.rows, spec.width, pn, pk)
        if pn * pk < 2**31:
            unique.setdefault(signature, name)
    return list(unique.values())


@lru_cache(maxsize=1)
def _profiles():
    path = Path(__file__).with_name("profiles.json")
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def select_layout(n, k, counts, *, profile=None, max_bytes=None):
    """Score a deployment's expected calls. Match all M values or use the shape rule."""
    if (
        min(n, k) < 1
        or not counts
        or any(
            not isinstance(m, int) or m < 1 or not math.isfinite(count) or count <= 0
            for m, count in counts.items()
        )
    ):
        raise ValueError("require positive N, K and positive call frequencies by M")
    sizes = {v: math.prod(LAYOUTS[v].shape(n, k)) for v in unique_layouts(n, k)}
    # An explicit sweep profile may include additional panel widths.
    if profile is not None:
        for name in profile.get("layouts", {}):
            if name in ALL_LAYOUTS:
                size = math.prod(ALL_LAYOUTS[name].shape(n, k))
                if size < 2**31:
                    sizes[name] = size
    if max_bytes is not None:
        sizes = {v: sz for v, sz in sizes.items() if sz <= max_bytes}
    if not sizes:
        raise ValueError("the minimum N16/K16 buffer exceeds the storage budget")
    if profile is not None:
        if tuple(profile["shape"]) != (n, k):
            raise ValueError("calibration dimensions must match the weights")
        times = {int(m): record["us"] for m, record in profile["cases"].items()}
        if counts.keys() <= times.keys():
            costs = {
                v: sum(freq * times[m][v] for m, freq in counts.items())
                for v in sizes
                if all(v in times[m] for m in counts)
            }
            if costs:
                # Avoid buying extra storage for a small predicted improvement.
                limit = min(costs.values()) * 1.02
                return min(
                    (v for v in costs if costs[v] <= limit),
                    key=lambda v: (sizes[v], v != "rows", costs[v]),
                )

    # Unmeasured shape. Bound optional padding relative to the mandatory
    # N16 x K16 buffer. Prefer intact rows for small M, panels for medium M.
    pn, pk = LAYOUTS["rows"].shape(n, k)
    available = [v for v in sizes if sizes[v] <= 1.05 * sizes["rows"]]
    medium = sum(freq for m, freq in counts.items() if 17 <= m <= 64)
    other = sum(counts.values()) - medium
    if medium > other:
        for v in ("wide", "panel", "strip"):
            if v in available and LAYOUTS[v].shape(n, k)[1] % 128 == 0:
                return v
    if max(counts) > 32 and (pn % 128 or pk % 128):
        for v in ("aligned", "pitch"):
            if v in available and LAYOUTS[v].shape(n, k)[1] % 128 == 0:
                return v
    if pk % 128 and "pitch" in available:
        return "pitch"
    return "rows"


def prepare_adaptive(b, counts, *, max_bytes=None, profile=None):
    """Pick once, return only the winning weight buffer and its logical shape."""
    if not isinstance(b, torch.Tensor) or not b.is_cuda or b.ndim != 2:
        raise ValueError("expected a GPU matrix [N,K]")
    n, k = b.shape
    arch = torch.cuda.get_device_properties(b.device).gcnArchName.split(":")[0]
    if profile is None:
        profile = _profiles().get(f"{arch}/{n}/{k}")
    elif profile.get("arch", arch).split(":")[0] != arch:
        raise ValueError("wrong GPU architecture for profile")
    layout = select_layout(n, k, counts, profile=profile, max_bytes=max_bytes)
    return prepare(b, layout)
