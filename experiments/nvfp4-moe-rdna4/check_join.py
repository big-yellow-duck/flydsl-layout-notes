"""Check slot reads with invalid IDs, sorted rows, column stripes and paired stores."""

import argparse
from pathlib import Path

import torch
from common import append, capture, device, digest, load


def trial(mod, h, top, order, mode, vec, nt):
    m, e = 37, 128
    r = m * top
    gen = torch.Generator(device="cuda").manual_seed(7 * h + top)
    source = torch.randn((r, h), device="cuda", dtype=torch.bfloat16, generator=gen)
    target = torch.empty((m, 2 * h), device="cuda", dtype=torch.bfloat16)
    out = target[:, h:]
    stripe = (0, 32, 64, 128, 256)[order // 2 % 8]
    parts = torch.empty_like(source).view(-1, stripe or h)
    loc = torch.empty(r, dtype=torch.int32, device="cuda")
    style = (mode << 13) + (order << 8) + 16 * (nt // 32).bit_length() - 16 + vec
    assert h % (nt * vec) == 0 or mode not in (2, 3, 9)
    if mode >= 21:
        style |= 64

    counted = mode >= 10
    counts = torch.empty(3, device="cuda", dtype=torch.int32)

    def call():
        mod._launch_finish_impl(
            parts,
            loc,
            *((counts,) if counted else ()),
            out,
            e,
            h,
            top,
            style,
            mod.fx.Stream(torch.cuda.current_stream()),
        )

    def inputs(empty):
        ids = torch.randint(
            -7, e + 7, (r,), generator=gen, device="cuda", dtype=torch.int32
        )
        ids[1::7] = -1
        ids[4::5] = e
        if empty == "full":
            ids.remainder_(e)
        elif empty:
            ids.fill_(-1)
        keep = (ids >= 0) & (ids < e)
        valid = torch.where(keep)[0]
        counts[2] = len(valid)
        active = source.clone()
        active[~keep] = float("nan")
        across = active
        if order & 1:
            live = valid[ids[valid].argsort()]
            loc.fill_(-1)
            loc[live] = torch.arange(len(live), device="cuda", dtype=torch.int32)
            across = torch.full_like(active, float("nan"))
            across[: len(live)] = active[live]
        else:
            loc.copy_(ids)
        if order & 16:
            across = across.reshape(r, -1, 2, 16).transpose(2, 3).reshape(r, h)
        if stripe:
            across = across.reshape(r, -1, stripe).transpose(0, 1)
        parts.copy_(across.reshape_as(parts))
        expected = torch.zeros((m, h), device="cuda", dtype=torch.float32)
        active[~keep] = 0
        for slot in range(top):
            expected.add_(active[slot::top].float())
        return expected.bfloat16()

    inputs(False)
    graph = capture(call)
    cases = ("full", False, True, "full", False) if counted else (False, True, False)
    for empty in cases:
        expected = inputs(empty)
        target.fill_(131)
        graph.replay()
        assert torch.equal(out, expected), (h, top, order, mode, vec, nt, empty)
        assert (target[:, :h] == 131).all()
    return {
        "width": h,
        "top": top,
        "order": order,
        "mode": mode,
        "vector": vec,
        "nt": nt,
        "matches": len(cases),
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--counted", action="store_true")
    group.add_argument("--zero", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise ValueError("Choose a new output path.")
    mod = load(args.source)
    append(
        args.out,
        {"device": device(), "driver": digest(__file__), "source": digest(args.source)},
    )
    for h, top, order in ((384, 8, 1), (2560, 10, 0), (512, 8, 16), (256, 8, 21)):
        if args.counted or args.zero:
            if args.zero:
                from zero import reduction

                codes = [r for r in range(128, 256) if 9 <= r % 16 <= 14]
            else:
                from valid import reduction

                codes = range(117, 128)
            for red in codes:
                vec, nt, _, mode = reduction(red, h)
                assert (
                    mod._join_style(red, h)
                    == (mode << 13)
                    + 16 * ((nt // 32).bit_length() - 1)
                    + vec
                    + 64 * args.zero
                )
                append(args.out, trial(mod, h, top, order, mode, vec, nt))
            print("pass", h, flush=True)
            continue
        for mode in range(1, 10):
            for vec in (2, 4, 8):
                if h % (32 * vec) == 0:
                    nt = 64 if (h % (64 * vec) == 0 or mode not in (2, 3, 9)) else 32
                    append(args.out, trial(mod, h, top, order, mode, vec, nt))
        print("pass", h, flush=True)


if __name__ == "__main__":
    main()
