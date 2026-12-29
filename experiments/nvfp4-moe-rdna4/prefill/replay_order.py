"""Explain repeated output differences with four fixed K-panel orders."""

import argparse
from pathlib import Path

import torch
from common import MOE, SHAPES, append, capture, device, digest, error, inputs, lesson
from edges import poison

MODEL = "Qwen4"
PRESET = "Qwen4-m1024"
M = 1025


@torch.inference_mode()
def measure(selector, oracle, repeats):
    h, i, e, slots = SHAPES[MODEL]
    shape = M, h, e, i, slots
    gate, down, post = selector._PRESETS[PRESET]
    kind, layout = gate
    assert layout.bm == 64 and layout.bk == 128 and h // layout.bk == 16
    assert layout.stagger == 11 and down[1].stagger == 0 and down[1].sorted_rows
    x, banks, wt, ids, act, _, seed = inputs(MODEL, M, mib=1, offset=200000)
    x[-1].zero_()
    x.neg_()
    wt[::3, 1].neg_()
    args = (x, *banks[0], wt, ids)
    out = torch.empty_like(x)
    ws = {
        key: torch.empty(dims, device=x.device, dtype=dt)
        for key, dims, dt in selector._workspace_spec(shape)
    }

    def run():
        return selector.moe_nvfp4(*args, activation=act, workspace=ws, out=out)

    def graph(code):
        selector._PRESETS[PRESET] = ((kind, layout._replace(stagger=code)), down, post)
        try:
            return capture(run)
        finally:
            selector._PRESETS[PRESET] = (gate, down, post)

    # Tile t and column block q start at (q + t) * 4 modulo 16.
    # Replace t with a constant using a multiple of the sole expert ID.
    # Both tested IDs are odd, so all four shifts are reachable.
    ids.fill_(e - 1)
    fixed = {dy: graph(32 + 256 + 4 + 16 * dy) for dy in (0, 4, 8, 12)}
    original = graph(11)
    for tag, expert, total in (
        ("one_expert", e - 1, M * slots),
        ("one_live_slot", 1, M),
    ):
        if total == M:
            ids.fill_(e)
            ids[:, ::2] = -1
            ids[:, 0] = expert
        expected = oracle.reference(*args, activation=act)
        valid = torch.where((ids.flatten() >= 0) & (ids.flatten() < e))[0]
        assert valid.numel() == total
        rank = torch.arange(total, device=x.device)
        starts = rank // layout.bm % 4
        library = {}
        changes = 0
        for dy, g in fixed.items():
            poison(ws)
            g.replay()
            error(out, expected)
            rows = ws["order"][:total].long()
            assert torch.equal(rows.sort().values, valid)
            ref = out.clone()
            positions = torch.argsort(rows)
            library[expert * dy // 4 % 4] = (
                ws["mid"][positions],
                ws["parts"][positions],
            )
            moved = False
            for _ in range(3):
                poison(ws)
                g.replay()
                assert torch.equal(ref, out)
                moved |= not torch.equal(rows, ws["order"][:total].long())
            changes += int(moved)
        assert len(library) == 4
        mid, parts = (
            torch.stack(q) for q in zip(*(library[j] for j in range(4)), strict=True)
        )
        different = moved = 0
        worst = max_abs = 0.0
        first = base = None
        for _ in range(repeats):
            poison(ws)
            original.replay()
            check = error(out, expected)
            worst = max(worst, check["relative_l2"])
            max_abs = max(max_abs, check["max_abs"])
            rows = ws["order"][:total].long()
            if first is None:
                first = out.clone()
                base = rows
            different += int(not torch.equal(first, out))
            moved += int(not torch.equal(base, rows))
            assert torch.equal(rows.sort().values, valid)
            logical = rows if total != M else rows // slots
            assert torch.equal(ws["mid"][:total], mid[starts, logical])
            assert torch.equal(ws["parts"][:total], parts[starts, logical])
        yield {
            "model": MODEL,
            "preset": PRESET,
            "m": M,
            "seed": seed,
            "case": tag,
            "rows": total,
            "stable_orders": len(fixed),
            "fixed_with_motion": changes,
            "variable_order": moved,
            "changed": different,
            "matched_rows": repeats * total,
            "relative_l2": worst,
            "max_abs": max_abs,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lessons", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--repeats", type=int, default=32)
    args = p.parse_args()
    assert not args.out.exists()
    selector = lesson(args.lessons, 8)
    oracle = lesson(MOE, 4)
    results = list(measure(selector, oracle, args.repeats))
    append(
        args.out,
        {
            "device": device(),
            "selector": digest(selector.__file__),
            "oracle": digest(oracle.__file__),
            "driver": digest(__file__),
            "repeats": args.repeats,
        },
    )
    for r in results:
        append(args.out, r)
        print(r)


if __name__ == "__main__":
    main()
