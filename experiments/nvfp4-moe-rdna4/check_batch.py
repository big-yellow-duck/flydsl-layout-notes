"""Check both FP8 byte orders and peak reductions against the earlier encoder."""

import argparse
from pathlib import Path

import torch
from common import SHAPES, append, capture, device, digest, load


def test(mod, width, wide, style):
    gen = torch.Generator(device="cuda").manual_seed(width * 126)
    row = torch.randn((137, width), dtype=torch.bfloat16, generator=gen, device="cuda")
    row[::11].zero_()
    row[5::7, -1] = -197
    codes = torch.empty_like(row, dtype=torch.float8_e4m3fn)
    scales = row.new_empty(len(row), dtype=torch.float32)
    expected = torch.empty_like(codes)
    reference = torch.empty_like(scales)

    def call():
        mod._launch_batch_impl(
            row,
            codes,
            scales,
            width,
            style,
            wide,
            mod.fx.Stream(torch.cuda.current_stream()),
        )

    graph = capture(call)
    for step in range(2):
        if step:
            row.neg_()
            row[::13].fill_(3.5)
            row[7::13, -17] = -89
        mod._launch_quantize_impl(
            row,
            expected,
            reference,
            width,
            True,
            mod.fx.Stream(torch.cuda.current_stream()),
        )
        codes.view(torch.uint8).fill_(255)
        scales.fill_(float("nan"))
        graph.replay()
        want = expected.view(torch.uint8)
        if wide:
            want = want.reshape(len(row), -1, 4, 2, 8).transpose(2, 3).reshape_as(want)
        assert torch.equal(codes.view(torch.uint8), want), (width, wide, style, step)
        assert torch.equal(scales, reference), (width, wide, style, step)
    return {"width": width, "wide": wide, "style": style, "matches": 2}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise ValueError("Choose a new output path.")
    mod = load(args.source)
    append(
        args.out,
        {"device": device(), "driver": digest(__file__), "source": digest(args.source)},
    )
    for width in sorted({k for shape in SHAPES.values() for k in shape[:2]}):
        for wide in (False, True):
            for style in range(1, 16):
                append(args.out, test(mod, width, wide, style))
        print("pass", width, flush=True)


if __name__ == "__main__":
    main()
