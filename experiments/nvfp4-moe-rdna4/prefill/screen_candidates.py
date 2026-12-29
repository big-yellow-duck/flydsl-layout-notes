"""Time a proposal set after excluding variants with compiler spills."""

import argparse
import random
from pathlib import Path
from statistics import median

import torch
from common import SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from confirm import decisions
from lane_grid import trial
from positions import control
from rank import canonical
from tune import best, incompatible, restore, rows, variants


def clean(isa, source, sweep, base, *, unique_groups=False, trials=None):
    data = rows(isa)
    header = next(data)
    assert header["source"] == digest(source)
    assert header["sweep"] == digest(sweep)
    assert header["base"] == digest(base)
    assert header.get("trials", []) == [digest(path) for path in trials or ()]
    allowed = set()
    seen = set()
    actual = 0
    for r in data:
        actual += 1
        if r["kind"] in ("_launch_armed_impl", "_launch_front_impl"):
            assert not (r["scratch"] or r["spill"]), r
            continue
        if r["scratch"] or r["spill"]:
            continue
        tile = tuple(r["tile"])
        if r["kind"] == "_launch_commit_impl":
            tile = (tuple(tile[0]), *tile[1:])
        for model, m in r["cases"]:
            if unique_groups and len(tile) == 7 and tile[6] >> 188:
                # Only these bits change the placement of scheduler hints.
                # Key on identical instructions, launch geometry, occupancy
                # hints, model, M and all non-scheduler configuration fields.
                assert tile[6] >> 195 == 0 and r["kind"] == "_launch_panel_impl"
                plain = (*tile[:6], tile[6] & ((1 << 188) - 1))
                key = (
                    model,
                    m,
                    r["gate"],
                    plain,
                    tuple(map(tuple, r["hints"])),
                    r["instruction_sha256"],
                    r["vgpr"],
                    r["lds"],
                )
                if key in seen:
                    continue
                seen.add(key)
            allowed.add((model, r["gate"], tile))
    assert actual == header["kernels"]
    return allowed


def normalized(p):
    return canonical(control(p) or p)


def specialization(tile, down):
    """Match _dispatch_panel and _commit_panel in the kernel source."""
    if len(tile) != 7:
        return tile
    mode = (tile[6] >> 144) & 15
    if not mode:
        # The conversion kernel consumes the row hints. The matmul
        # launcher strips those bits before compiling its specialization.
        return *tile[:6], tile[6] & ~(127 << 117)
    bare = (*tile[:6], tile[6] & ~(15 << 144))
    flags = down[5] if len(down) == 7 else 0
    wide = bool((flags >> 59) & 1 or (flags >> 61) & 1 and not flags & 128)
    if len(down) == 7 and (slab := down[6] >> 87 & 15):
        wide = int(wide) + 2 * slab
    return bare, mode, wide, bool(flags >> 62)


def compiled(allowed, model, gate, tile, down):
    """A descriptor split is eligible only if both producers are spill-free."""
    if len(tile) == 7 and tile[6] >> 171 & 1:
        base = (*tile[:6], tile[6] & ~(1 << 171))
        if (model, gate, specialization(base, down)) not in allowed:
            return False
    if len(tile) == 7 and tile[6] >> 144 & 15 and tile[6] >> 162 & 7:
        base = (*tile[:6], tile[6] & ~(7 << 162))
        if (model, gate, specialization(base, down)) not in allowed:
            return False
    if len(tile) == 7 and tile[6] >> 260:
        from tail_tiles import partitions

        main = (*tile[:6], tile[6] & ((1 << 260) - 1))
        return all(
            (model, gate, specialization(t, down)) in allowed
            for t in (main, *partitions(tile, gate))
        )
    return (model, gate, specialization(tile, down)) in allowed


def choose(table, model, m, sweep, allowed, *ranked):
    base = normalized(table[model, m][1])
    yield base
    for p in sweep.options(table, model, m, *ranked):
        p = normalized(p)
        if incompatible(SHAPES[model], p):
            continue
        if all(
            specialization(t, p[1]) == specialization(base[j], base[1])
            or compiled(allowed, model, j == 0, t, p[1])
            for j, t in enumerate(p[:2])
        ):
            yield p


def nominations(top, screen, model, m, packed, sweep, table):
    group = min(
        (r for r in screen if r["model"] == model),
        key=lambda r: abs(r["m"].bit_length() - m.bit_length()),
    )
    scores = [
        r for r in group["runs"] if (r["kind"] == "panels") == packed and "us" in r
    ]
    anchor = list(sweep.anchor(table, model, m)[:2])
    source = sweep.anchor(table, model, group["m"])
    if packed:
        from locked_layout import RULES
        from repack import prepare

        anchor = list(prepare((*anchor, True, 0), *RULES[model])[:2])
        source = prepare(source, *RULES[model])
    choices = [[a] for a in anchor]
    for r in sorted(scores, key=lambda r: median(r["us"])):
        t = restore(r["plan"])
        if not t[2] or t[0][3] >= 0 or t[1][0] != 0:
            continue
        for j in (0, 1):
            if (
                t[1 - j] == source[1 - j]
                and len(choices[j]) <= top
                and t[j] not in choices[j]
            ):
                choices[j].append(t[j])
    for g in choices[0]:
        for d in choices[1]:
            yield (g, d, True, 0)


def duo(table, model, m, sweep, allowed, screen, top):
    from locked_layout import RULES
    from repack import prepare

    base = table[model, m][1]
    yield "raw", base
    yield "panels", prepare(base, *RULES[model])
    for packed, label in ((False, "raw"), (True, "panels")):
        if screen:
            for cfg in nominations(top, screen, model, m, packed, sweep, table):
                yield label, cfg
            continue
        for p in sweep.single(table, model, m, packed):
            if all(
                abs(t[-1]) < (1 << 48) or (model, j == 0, t) in allowed
                for j, t in enumerate(p[:2])
            ):
                yield label, p


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "sweep", "base", "isa", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--panels", action="store_true")
    parser.add_argument("--unique-groups", action="store_true")
    parser.add_argument("--screen", type=Path)
    parser.add_argument(
        "--trials",
        type=Path,
        nargs="+",
        help="Same ranked screens as in the compiler pass",
    )
    parser.add_argument("--top", type=int, default=6)
    parser.add_argument("--ms", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    parser.add_argument("--models", choices=SHAPES, nargs="+", default=list(SHAPES))
    parser.add_argument("--time-us", type=int, default=5900)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--mib", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=12)
    args = parser.parse_args()
    assert not args.screen or args.panels
    assert not args.trials or not args.panels
    assert not args.unique_groups or args.sweep.stem == "groups"
    allowed = clean(
        args.isa,
        args.source,
        args.sweep,
        args.base,
        unique_groups=args.unique_groups,
        trials=args.trials,
    )
    header = {
        "driver": digest(__file__),
        "device": device(),
        "trials": [digest(path) for path in args.trials or ()],
        **{
            k: digest(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k not in ("out", "trials")
        },
    }
    module = load(args.source)
    sweep = load(args.sweep)
    table = decisions(args.base)
    ranked = [best([path]) for path in args.trials or ()]
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, header)
    screen = list(rows(args.screen))[1:] if args.screen else None
    for model in args.models:
        for m in args.ms:
            if (model, m) in done:
                continue
            choices = (
                duo(table, model, m, sweep, allowed, screen, args.top)
                if args.panels
                else choose(table, model, m, sweep, allowed, *ranked)
            )
            candidates = list(dict.fromkeys(choices))
            if len(candidates) < 2:
                continue
            case = matched_inputs(model, m, mib=args.mib, offset=args.offset)
            if not args.offset:
                assert samples(model, m)["counts"] == case[-2]
            if args.panels:
                result = trial(module, model, m, case, candidates, args)
                scores = [median(result["runs"][0]["us"])]
                for kind in ("raw", "panels"):
                    scores.append(
                        min(
                            median(r["us"]) for r in result["runs"] if r["kind"] == kind
                        )
                    )
                print(
                    model, m, len(candidates), [round(v, 2) for v in scores], flush=True
                )
            else:
                random.Random(case[-1]).shuffle(candidates)
                result = variants(
                    module, model, m, case, candidates, args.rounds, args.time_us
                )
            append(args.out, result)
            del case
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
