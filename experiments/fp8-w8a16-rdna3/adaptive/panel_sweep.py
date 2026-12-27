"""Compare panel widths at fixed launch geometry and physical extent."""

import argparse
import json

import flydsl
import torch
from adaptive import ALL_LAYOUTS, PANEL_LAYOUTS
from bench import HERE, REVISION, ROTATION, SEEDS, SNAPSHOT, calibrate, projection
from policy import select_panel

# Hold N constant across all three branches using cropped output projections.
CASES = {
    "out": ("out", 5120, 6144),
    "k512": ("out", 5120, 4608),
    "k256": ("out", 5120, 4864),
    "other": ("out", 5120, 4992),
    "tail": ("out", 5120, 5100),
    "qkv": ("qkv", 14336, 5120),
}
SIZES = (1, 8, 16, 32, 64, 128, 256)
RESULTS = HERE / "results" / "panel_k"


def candidates(n, k):
    r, w = select_panel(n, k)
    chosen = f"{r}x{w}"
    shape = ALL_LAYOUTS[chosen].shape(n, k)
    # Compare equal physical shapes. Widths that would change the schedule
    # or storage size are a different experiment.
    layouts = [
        v
        for v in ("rows", "aligned", "panel", "strip", *PANEL_LAYOUTS)
        if ALL_LAYOUTS[v].shape(n, k) == shape
    ]
    if "rows" in layouts and "aligned" in layouts:
        layouts.remove("aligned")
    return chosen, layouts


def weights_for_case(key):
    source, n, k = CASES[key]
    weights = []
    for i in range(ROTATION):
        b, s = projection(source, SNAPSHOT, i)
        weights.append((b[:n, :k].contiguous(), s))
    return weights


def sweep(key):
    source, n, k = CASES[key]
    weights = weights_for_case(key)
    selected, layouts = candidates(n, k)
    result = calibrate(weights, SIZES, key, layouts=layouts)
    assert len(set(map(tuple, result["layouts"].values()))) == 1
    for row in result["cases"].values():
        assert len(set(row["schedules"].values())) == 1
    result.update(
        source=source,
        selected=selected,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        hip=torch.version.hip,
        flydsl=flydsl.__version__,
        revision=REVISION,
        seeds=SEEDS,
        replays=2,
        rotation=ROTATION,
    )
    RESULTS.mkdir(exist_ok=True, parents=True)
    (RESULTS / f"{key}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args()
    torch.set_num_threads(4)
    for name in args.cases:
        sweep(name)
