"""Inspect the BF16 library comparison at a cancellation point in channel 3994."""

import argparse
import json
import runpy
import sys
from pathlib import Path

import torch

LESSON = (
    Path(__file__).resolve().parents[2]
    / "lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16"
)
sys.path.insert(0, str(LESSON))
from fixtures import SNAPSHOT, activations, inventory, projection
from separate import matmul_fp8


def channel_norms(snapshot):
    """Rank the BF16 weight row by its L2 norm in every FP8 output projection."""
    from all_projections import plan

    records = []
    torch.set_num_threads(4)
    for i, (layer, name, idx) in enumerate(plan(inventory(snapshot))):
        if name not in ("out", "linear-out"):
            continue
        b, s = projection(name, snapshot, idx)
        norms = (b.float() * s).bfloat16().float().norm(dim=1)
        value = float(norms[3994])
        median = float(norms.median())
        records.append(
            {
                "layer": layer,
                "projection": name,
                "index": i,
                "rank": int((norms > value).sum().item()) + 1,
                "norm": value,
                "median": median,
                "ratio": value / median,
            }
        )
    return records


def probe(snapshot):
    fused = runpy.run_path(str(LESSON / "03-dispatch/solution.py"))["matmul_fp8"]
    torch.set_num_threads(4)
    w, s = projection("out", snapshot, 2)
    row, col = 1137, 3994
    dense = (w.float() * s).bfloat16()
    results = []
    for seed in (619, 2501, 5393):
        a = activations(2048, 6144, seed + 2)
        buf = torch.empty((2048, 5120), device="cuda", dtype=a.dtype)
        separate = matmul_fp8(a, w, s, out=buf)
        resident = torch.mm(a, dense.T)
        ref = a.float() @ dense.float().T
        y = fused(a, w, s)
        # Check all elements before examining the single affected dot product.
        torch.testing.assert_close(separate, resident, atol=0, rtol=0)
        torch.testing.assert_close(
            y.float(), (a.float() @ w.float().T) * s, atol=0.0001, rtol=0.004
        )
        isbad = (separate.float() - ref).abs() > (0.0001 + 0.004 * ref.abs())
        results.append(
            {
                "seed": seed,
                "mismatched": int((separate != resident).sum().item()),
                "resident": float(resident[row, col]),
                "separate": float(separate[row, col]),
                "fp32": float(ref[row, col]),
                "fp64": float(a[row].double().dot(dense[col].double())),
                "fused": float(y[row, col]),
                "fused_fp64": float(a[row].double().dot(w[col].double()) * s.double()),
                "bad_indices": isbad.nonzero().tolist(),
            }
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, nargs="?", default=SNAPSHOT)
    parser.add_argument(
        "--channel-norms", action="store_true", help=channel_norms.__doc__
    )
    args = parser.parse_args()
    check = channel_norms if args.channel_norms else probe
    print(json.dumps(check(args.snapshot), indent=2, allow_nan=False))
