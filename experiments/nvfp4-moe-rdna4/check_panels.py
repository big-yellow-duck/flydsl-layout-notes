"""Exercise the experimental panels with partial tiles and changed GPU worklists."""

import argparse
from pathlib import Path

import torch
from common import (
    MOE,
    SHAPES,
    append,
    capture,
    device,
    digest,
    error,
    lesson,
    load,
    matched_inputs,
)
from compare import reference, replay_inputs
from edges import poison


def trimming_plans(model):
    from trimming import probes, tile

    yield from probes(model)
    for gm in (80, 96):
        yield (
            "trim wide down",
            tile(True, 64, 64, 64, 5, 0),
            tile(False, gm, gm, 64, gm // 16 + 1, 1),
        )


def proposals(model):
    for j in (1, 2, 3, 7, 10, 13, 15):
        mode = 1 | (j << 54) | ((16 - j) << 58)
        yield "placement", mode, mode
    for j in (1, 3, 6, 9, 17, 25, 31):
        mode = 1 | (j << 49)
        yield "pieces", mode, mode
    for j in (1, 2, 3, 5, 9, 13, 20, 24):
        mode = 1 | (j << 39)
        yield "rotation", mode, mode
    h, i = SHAPES[model][:2]
    for code in range(8):
        span = (1, 2, 4, 1)[code % 4]
        mode = 1 | (code << 11) | (1 << 62)
        yield (
            "scales",
            mode if h % (64 * span) == 0 else 1,
            mode if i % (64 * span) == 0 else 1,
        )


def plans(model):
    for study, left, right in proposals(model):
        if left == right == 1:
            continue
        gate = (64, 64, 64, 32, 16, 4612, left)
        down = (64, 128, 64, 32, 32, 4868, right)
        yield study, gate, down


def wave_plans(model):
    gate = (64, 64, 64, 32, 16, 4612, 1 | (1 << 63))
    down = (64, 128, 64, 32, 32, 4868, 1 | (1 << 63))
    yield "paired conversion", gate, down
    for n in range(1, 8):
        left = 16, 24862 + (n << 16), False, 8
        right = 48, 28317 + (n << 16), False, 2
        yield "K64 loop", left, right
    for mode in (1, 2, 3):
        # Every active size in the 32-row gate uses at least four
        # outputs per receiving wave, including the last 16-row group.
        left = 32, 28287 + (mode << 19), False, 4
        right = 48, 28317 + (mode << 19), False, 2
        yield "LDS partials", left, right
    for front, back in ((1, 1), (2, 8), (14, 9), (16, 16), (17, 17), (31, 25)):
        left = 32, 28287 + (front << 21), False, 4
        right = 48, 28317 + (back << 21), False, 2
        yield "wave output", left, right


def held_plans(model):
    h, i = SHAPES[model][:2]
    gate = 64, 64, 128, 16, 16, 4612, 1
    for j, mode in enumerate((1, 2, 3, 4, 5, 7, 9, 13, 17, 19, 33, 35, 39, 45, 59)):
        bm, bn = (32, 64) if i > 768 else (48, 64)
        gm = 16 if j % 2 else bm
        gn = 16 if gm == bm else 32
        bk = 128 if i % 128 == 0 and j % 3 else 64
        blocks = 1 << (mode // 2 % 4)
        while h % (bn * blocks):
            mode -= 2
            blocks //= 2
        flags = (4612 if j % 2 else 4868) | int(j % 3 == 0)
        if j % 4 == 0:
            flags |= 131072
        if j % 3 == 2 and h % (2 * bn * blocks) == 0:
            flags |= 2 << 21
        down = bm, bn, bk, gm, gn, flags, 1 + (mode << 64)
        yield "complete activation tile", gate, down


def peel_plans(model):
    from peel import packets

    gate = 64, 64, 128, 16, 16, 4612, 1
    for bk, unroll in packets(SHAPES[model][1]):
        for windows in (1, 2, 4):
            for sorted_rows, paired in ((False, False), (True, False), (True, True)):
                columns = 64 if (SHAPES[model][0] // windows) % 128 else 128
                f = 4612 | (1 << 49) | (5 << 30)
                f |= (int(sorted_rows) << 17) | ((windows if windows > 1 else 0) << 21)
                code = unroll | (1 << 28) | (int(paired) << 27)
                yield "prefix", gate, (64, columns, bk, 32, 32, f, code)


def store_plans(model):
    h, i = SHAPES[model][:2]
    for mode in (1, 2, 3):
        for j in range(5):
            flags = 4612 | (256 if j in (0, 1, 4) else 0)
            if j == 2:
                flags |= 7 << 47
            elif j == 3:
                flags |= 68 << 47
            if j >= 3:
                flags |= 1 << 51
            opt = 1 | (mode << 73)
            if j in (1, 2):
                opt |= j << 14
            if j == 4:
                opt |= 1 << 16
            store = ((j % 2) << 17) | ((2 << 21) if j == 3 else 0)
            if j == 4:
                store |= 2 << 18
            gate = 64, 64, 128, 32, 16, flags, opt
            down = 64, 128, 64, 32, 32, flags | store, opt
            assert h % 256 == i % 64 == 0
            yield "adjacent BF16", gate, down


def tail_plans(model):
    for code in range(1, 6):
        left = code if model in ("Inkling", "Gemma4") else code & 1
        right = (code - 1) % 4 + 1
        gate = 64, 64, 128, 32, 16, 4612, 1 | (left << 76)
        down = 64, 128, 64, 32, 32, 4868, 1 | (right << 76)
        yield "rescale and cap", gate, down
        gate = 16, 24862 + (left << 29), False, 8
        down = 48, 28317 + (right << 29), False, 2
        yield "rescale split", gate, down


def dispatch_plans(model):
    from visit import columns, encode, patterns

    for gate, down in (
        ((64, 64, 128, 32, 16, 4612, 1), (64, 128, 64, 32, 32, 4868, 1)),
        ((16, 24862, False, 8), (48, 28317, False, 2)),
    ):
        first = list(patterns(columns(gate, SHAPES[model], True)))
        second = list(patterns(columns(down, SHAPES[model], False)))
        for index in range(max(len(first), len(second))):
            left = encode(gate, first[index % len(first)])
            right = encode(down, second[index % len(second)])
            yield "workgroup order", left, right


def halves_plans(model):
    for level in (64, 128):
        for code in range(1, (4 if level == 64 else 8)):
            for pair in (0, 1):
                layout = 1 | (code << 84) | (pair << 63)
                gate = 64, 64, level, 32, 16, 4612, layout
                down = 64, 128, level, 32, 32, 4868, layout
                yield "half-wave scales", gate, down


def row_plans(model):
    """Test partial activation groups and both locations of the down factor."""
    from slab import WIDTHS

    h, i = SHAPES[model][:2]
    for mode in range(1, 16):
        span = WIDTHS[(mode - 1) % 5]
        left = mode if h % span == 0 else 1
        right = mode if i % span == 0 else 1
        gate = 64, 64, 128, 32, 16, 4612, 1 | (left << 87)
        down = 64, 128, 64, 32, 32, 4868, 1 | (right << 87)
        yield "activation slabs", gate, down
    for mode in (1, 2, 3):
        for sorted_rows in (0, 1):
            for paired in (0, 1):
                f = 4868 | (1 << 62) | (sorted_rows << 17) | (paired << 51)
                gate = 64, 64, 128, 32, 16, 4612, 1
                down = 64, 128, 64, 32, 32, f, 1 | (paired << 27) | (mode << 91)
                yield "combined scale", gate, down


def channel_plans(model):
    from channels import layouts

    def select(gate):
        choices = {}
        for tile in layouts(SHAPES[model], gate, ()):
            mode = ((tile[1] - 100) // 4) >> 35
            choices.setdefault(mode, []).append(tile)
        return choices

    gate, down = select(True), select(False)
    for j in range(4):
        for n, group in sorted(gate.items()):
            candidates = down[n if n % 2 else n - 1]
            left = group[(j * len(group) // 4 + n) % len(group)]
            right = candidates[(j * len(candidates) // 4 + 7 * n) % len(candidates)]
            yield "shared activation fragments", left, right


def pipeline_plans(model):
    from ldswrite import layouts

    def select(gate):
        choices = {}
        for t in layouts(SHAPES[model], gate, ()):
            mode = t[6] >> 102
            kind = (t[6] >> 28) & 3
            choices.setdefault((mode, kind), []).append(t)
        return choices

    gate, down = select(True), select(False)
    for key in sorted(gate):
        mode, kind = key
        left = gate[key]
        right = down.get(key, down[mode, kind & 2])
        yield (
            "spare LDS panel",
            left[(mode * 9 + kind) % len(left)],
            right[(mode * 13 + kind) % len(right)],
        )


def lookahead_plans(model):
    for step, span in ((64, 2), (64, 4), (128, 2)):
        for distance in (1, 2, 3):
            if any(length % (step * span) for length in SHAPES[model][:2]):
                continue
            for variant in (0, 1, 2):
                shift = 1 << 51 if variant == 1 else 0
                mode = span | (1 << 28) | (distance << 29)
                gate = (64, 64, step, 16, 16, 4612 | shift, mode)
                down = (
                    48,
                    128,
                    step,
                    16,
                    32,
                    4868 | shift,
                    mode | ((variant == 2) << 27),
                )
                yield "multi-panel scale loads", gate, down


def cohort_plans(model):
    from cohort import layouts

    def choose(gate):
        families = {}
        for layout in layouts(SHAPES[model], gate, ()):
            key = layout[6] >> 98
            families.setdefault(key, []).append(layout)
        return families

    left, right = choose(True), choose(False)
    for repeat in range(2):
        for key, options in sorted(left.items()):
            down = right[key if key in right else 9 + (key - 1) % 2]
            a = (key * 11 + 3 + repeat * (len(options) // 2)) % len(options)
            b = (key * 7 + 1 + repeat * (len(down) // 2)) % len(down)
            yield "split K in LDS", options[a], down[b]


def dual_plans(model):
    """Check both fixed register locations and all issue orders."""
    for mode in range(1, 9):
        for offset in (0, 16):
            u = 1 | ((mode + offset) << 93)
            gate = 128, 64, 64, 64, 16, 4612, u
            down = 128, 128, 64, 64, 32, 4868, u
            yield "explicit VOPD", gate, down


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="+", default=["Qwen3", "Gemma4"])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--waves", action="store_true")
    group.add_argument("--hold", action="store_true")
    group.add_argument("--route-cache", action="store_true")
    group.add_argument("--transition", action="store_true")
    group.add_argument("--trimming", action="store_true")
    group.add_argument("--phase", action="store_true")
    group.add_argument("--fringe", action="store_true")
    group.add_argument("--offset", action="store_true")
    group.add_argument("--peel", action="store_true")
    group.add_argument("--vectors", action="store_true")
    group.add_argument("--tail", action="store_true")
    group.add_argument("--visit", action="store_true")
    group.add_argument("--halves", action="store_true")
    group.add_argument("--rows", action="store_true")
    group.add_argument("--channels", action="store_true")
    group.add_argument("--pipeline", action="store_true")
    group.add_argument("--lookahead", action="store_true")
    group.add_argument("--cohort", action="store_true")
    group.add_argument("--dual", action="store_true")
    args = parser.parse_args()
    mod, oracle = load(args.source), lesson(MOE, 4)
    if args.out.exists():
        raise ValueError("Pick a fresh log.")
    append(
        args.out,
        {
            "driver": digest(__file__),
            "source": digest(args.source),
            "oracle": digest(oracle.__file__),
            "device": device(),
            "waves": args.waves,
            "hold": args.hold,
            "route_cache": args.route_cache,
            "transition": args.transition,
            "trimming": args.trimming,
            "phase": args.phase,
            "fringe": args.fringe,
            "offset": args.offset,
            "peel": args.peel,
            "vectors": args.vectors,
            "tail": args.tail,
            "visit": args.visit,
            "halves": args.halves,
            "rows": args.rows,
            "dual": args.dual,
            "cohort": args.cohort,
            "lookahead": args.lookahead,
            "pipeline": args.pipeline,
            "channels": args.channels,
        },
    )
    m = 259
    for name in args.models:
        case = matched_inputs(name, m, offset=28001)
        x, banks, wt, ids, _, _, seed = case
        h, i, e, top = SHAPES[name]
        x[0].zero_()
        ids[::4, 0] = e + 1
        ids[:, 2] = ids[:, 1]
        wt[::3, 1].neg_()
        if args.trimming:
            # Hit both sides of every short-wave cutoff, plus full descriptors.
            sizes = [16, 17, 32, 33, 48, 49, 64, 65, 80, 81, 96, 97, 127, 193]
            ids.fill_(-1)
            start = 0
            for expert, count in enumerate(sizes):
                ids.view(-1)[start : start + count] = expert
                start += count
        expected = reference(case, oracle)
        changed = replay_inputs(case)
        alternate = reference(changed, oracle)
        original = wt.clone(), ids.clone()
        out = torch.empty_like(x)
        generate = wave_plans if args.waves else held_plans if args.hold else plans
        if args.vectors:
            generate = store_plans
        if args.tail:
            generate = tail_plans
        if args.visit:
            generate = dispatch_plans
        if args.halves:
            generate = halves_plans
        if args.rows:
            generate = row_plans
        if args.dual:
            generate = dual_plans
        if args.cohort:
            generate = cohort_plans
        if args.lookahead:
            generate = lookahead_plans
        if args.pipeline:
            generate = pipeline_plans
        if args.channels:
            generate = channel_plans
        if args.peel:
            generate = peel_plans
        if args.offset:
            from offset import probes

            generate = probes
        if args.fringe:
            from fringe import probes

            generate = probes
        if args.route_cache:
            from route_cache import probes

            generate = probes
        if args.transition:
            from transition import probes

            generate = probes
        if args.trimming:
            generate = trimming_plans
        if args.phase:
            from phase import probes

            generate = probes
        for study, g, d in generate(name):
            finish = (
                130 | (8 << 8) | (8 << 13) if args.rows or args.route_cache else 130
            )
            plan = mod.Plan(g, d, False, finish)
            spec = mod._workspace_spec((m, h, e, i, top), plan)
            ws = {
                key: torch.empty(size, device=x.device, dtype=dt)
                for key, size, dt in spec
            }

            def call(plan=plan, ws=ws, case=case, out=out):
                x, banks, wt, ids, act, _, _ = case
                mod.moe_nvfp4(
                    x,
                    *banks[0],
                    wt,
                    ids,
                    activation=act,
                    out=out,
                    workspace=ws,
                    config=plan,
                )

            graph = capture(call)
            checks = {}
            for kind, tensors, answer in (
                ("changed", changed[2:4], alternate),
                ("restored", original, expected),
            ):
                wt.copy_(tensors[0])
                ids.copy_(tensors[1])
                poison(ws)
                out.fill_(float("nan"))
                graph.replay()
                checks[kind] = error(out, answer)
            append(
                args.out,
                {
                    "model": name,
                    "m": m,
                    "study": study,
                    "gate": g,
                    "down": d,
                    "seed": seed,
                    "finish": finish,
                    "checks": checks,
                },
            )
            print(name, study, g[-1], d[-1], flush=True)
            del graph
        del case, banks


if __name__ == "__main__":
    main()
