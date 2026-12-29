"""Timing controls for the two independent weight streams of a one-token call."""

import argparse
import math
from pathlib import Path
from statistics import median

import torch
from calibrate import _stream_read
from common import SHAPES, append, capture, device, digest, measure


def probe(model):
    h, i, _, top = SHAPES[model]
    size = top * h * i * 9 // 16
    banks = math.ceil(256 * 2**20 / (3 * size))
    words = size // 4
    data = torch.randn((banks, 3 * words), device="cuda")
    output = torch.empty((banks, 3 * words // 512), device="cuda")
    graphs = {}
    for block in (512, 1024, 2048, 4096, 8192):
        if words % block:
            continue
        for warps in (4, 8):
            for mode in ("one", "two"):

                def run(mode=mode, block=block, warps=warps):
                    for bank in range(banks):
                        x, y = data[bank], output[bank]
                        n = words // block
                        if mode == "one":
                            _stream_read[(3 * n,)](x, y, block, num_warps=warps)
                        else:
                            _stream_read[(2 * n,)](x, y, block, num_warps=warps)
                            _stream_read[(n,)](
                                x[2 * words :], y[2 * n :], block, num_warps=warps
                            )

                graphs[f"{mode}_{block}_{warps}"] = capture(run)
                torch.testing.assert_close(
                    output[0, : 3 * words // block],
                    data[0].view(-1, block).sum(-1),
                    atol=0.0002,
                    rtol=1e-4,
                )
    times = measure(graphs, 24, copies=banks, target_us=5000, warmup_us=20000)
    fastest = {
        mode: min(
            (k for k in times if k.startswith(mode)), key=lambda k: median(times[k])
        )
        for mode in ("one", "two")
    }
    return {
        "model": model,
        "m": 1,
        "bytes": 3 * size,
        "copies": banks,
        "us": times,
        "best": fastest,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Choose a new file for the control")
    torch.manual_seed(1228)
    append(
        args.out,
        {"device": device(), "source": digest(__file__), "rounds": 24, "mib": 256},
    )
    for model in SHAPES:
        row = probe(model)
        append(args.out, row)
        print(
            model,
            row["bytes"],
            {k: median(row["us"][v]) for k, v in row["best"].items()},
            flush=True,
        )


if __name__ == "__main__":
    main()
