"""Check paired token reads at every partial row count against the scalar kernel."""

import argparse
import json
from pathlib import Path

import benchmark as b
import torch
from catalog import PROJECTIONS
from previous import config, wmma


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()

    torch.manual_seed(3408)
    with torch.inference_mode(), (args.folder / "vectors.jsonl").open("w") as out:
        kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
        for n, k in PROJECTIONS:
            tile = b.select_schedule(64, n, k)
            if tile.group_tile_m != 64 or tile.split_k != 2:
                continue
            layers, _, _ = b.prepare(kernel, args.weights, n, k)
            layer = layers[0]
            del layers
            x = torch.randn(64, k, device="cuda", dtype=b.BF16)
            a, _ = b.ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
            for m in range(33, 65):
                previous = config.select_schedule(m, n, k)
                assert b.select_schedule(m, n, k) == tile
                for offset in (0, 1):
                    scales = torch.empty(m + offset, device="cuda")[offset:]
                    scales.copy_(torch.linspace(0.001, 0.05, m, device="cuda"))
                    scales[::8] = 0
                    scales[-1] = 0.125
                    inputs = (
                        a[:m],
                        layer.weight,
                        layer.weight_scale,
                        layer.weight_global_scale.reshape(1),
                        scales,
                    )
                    ys = torch.empty(2, m, n, device="cuda", dtype=b.BF16)
                    wmma.packed_wmma(*inputs, ys[0], previous)
                    b.packed_wmma(*inputs, ys[1], tile)
                    assert torch.isfinite(ys).all() and torch.count_nonzero(ys[0, -1])
                    assert torch.equal(
                        ys[0].view(torch.int16), ys[1].view(torch.int16)
                    ), (m, n, k, offset)
                    print(
                        json.dumps({"m": m, "n": n, "k": k, "offset": offset}), file=out
                    )
            print(n, k, "all token scales matched", flush=True)


if __name__ == "__main__":
    main()
