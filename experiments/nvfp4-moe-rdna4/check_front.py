"""Check the packed prefix, descriptor bounds and inverse permutation on replay."""

import argparse
from pathlib import Path

import torch
from common import SHAPES, append, capture, device, digest, load
from compact import fits


def descriptors(counts, height):
    offset = 0
    result = []
    for expert, count in enumerate(counts):
        for j in range(0, count, height):
            result.append([expert, offset + j, min(count - j, height)])
        offset += count
    return result


def verify(ids, order, gt, dt, totals, reverse, experts, gm, dm):
    ids, order, reverse = ids.cpu(), order.cpu(), reverse.cpu()
    valid = (ids >= 0) & (ids < experts)
    live = int(valid.sum())
    count = torch.bincount(ids[valid], minlength=experts)
    gate, down = (descriptors(count.tolist(), size) for size in (gm, dm))
    assert totals.tolist() == [len(gate), len(down), live]
    assert gt[: len(gate)].tolist() == gate and dt[: len(down)].tolist() == down
    assert torch.equal(torch.sort(order[:live]).values, torch.where(valid)[0].int())
    assert torch.equal(
        ids[order[:live]], torch.arange(experts).repeat_interleave(count)
    )
    assert torch.equal(reverse[order[:live]], torch.arange(live))
    assert torch.all(reverse[~valid] == -1)
    return live


def test(mod, model, m, gm, dm, strategy, retained):
    h, _, e, top = SHAPES[model]
    r, nt = m * top, 512
    assert e <= nt and max(r, e) < 2**30
    g = torch.Generator(device="cuda").manual_seed(1131 + m)

    def tmp(*shape):
        return torch.empty(shape, dtype=torch.int32, device="cuda")

    x = torch.randn((m, h), device="cuda", generator=g, dtype=torch.bfloat16)
    x[0].zero_()
    codes = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = x.new_empty(m, dtype=torch.float32)
    reference, factors = torch.empty_like(codes), torch.empty_like(scales)
    mod._launch_quantize_impl(
        x, reference, factors, h, True, mod.fx.Stream(torch.cuda.current_stream())
    )
    ids = torch.randint(-3, e + 3, (r,), device="cuda", dtype=torch.int32, generator=g)
    ids[::7] = -1
    ids[1::5] = e + 1
    ids[2::8] = e // 2
    order, total, reverse = tmp(r), tmp(3), tmp(r)
    gate = tmp(mod.tile_capacity(r, e, gm), 3)
    down = gate if gm == dm else tmp(mod.tile_capacity(r, e, dm), 3)
    retained = retained and r <= nt * 32

    def call():
        mod._launch_front_impl(
            x,
            codes,
            scales,
            ids,
            order,
            gate,
            down,
            total,
            reverse,
            r,
            e,
            gm,
            dm,
            h,
            32 * strategy + 8,
            nt,
            retained,
            True,
            True,
            mod.fx.Stream(torch.cuda.current_stream()),
        )

    graph = capture(call)
    checks = {}
    for case in ("mixed", "all_valid", "one", "empty"):
        if case == "all_valid":
            # Approach the upper bound by placing one slot at every expert
            # and all remaining slots at the final expert.
            ids.fill_(e - 1)
            ids[:e].copy_(torch.arange(min(e, r), device="cuda"))
        elif case == "one":
            ids.fill_(0)
        elif case == "empty":
            ids.fill_(-1)
        for target in (order, total, gate, down, reverse):
            target.fill_(-1111)
        codes.view(torch.uint8).fill_(255)
        scales.fill_(float("nan"))
        graph.replay()
        checks[case] = verify(ids, order, gate, down, total, reverse, e, gm, dm)
        assert torch.equal(codes.view(torch.uint8), reference.view(torch.uint8))
        assert torch.equal(scales, factors)
    return {
        "model": model,
        "m": m,
        "gm": gm,
        "dm": dm,
        "strategy": strategy,
        "compact": bool(strategy & 1 and fits(r, e, gm, dm)),
        "retained": retained,
        "valid_routes": checks,
        "encoding_equal": True,
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise ValueError("Use a new output file")
    mod = load(args.source)
    append(
        args.out,
        {"device": device(), "driver": digest(__file__), "source": digest(args.source)},
    )
    for model, m, gm, dm in (
        ("Qwen3.8", 33, 16, 48),
        ("Qwen4", 257, 96, 48),
        ("Qwen3", 512, 64, 48),
        ("Inkling", 1024, 64, 64),
        ("Gemma4", 2047, 64, 128),
        ("Qwen3.8", 8192, 16, 16),
    ):
        for mode in (1, 2, 4, 7, 8, 15):
            row = test(mod, model, m, gm, dm, mode, mode not in (2, 4, 8))
            append(args.out, row)
            print(model, m, mode, row["compact"], flush=True)


if __name__ == "__main__":
    main()
