"""Combine fast projection schedules, then rank complete layers on the matched routes."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import torch
from common import (
    RESULTS,
    SHAPES,
    append,
    capture,
    device,
    digest,
    error,
    load,
    matched_inputs,
    measure,
)
from compare import samples


def rows(path):
    with Path(path).open() as file:
        for line in file:
            yield json.loads(line)


def screens(paths):
    data = defaultdict(lambda: defaultdict(list))
    for path in paths:
        for record in rows(path):
            if "device" in record:
                kind = record["kind"]
                continue
            for trial in record["runs"]:
                key = (kind, record["model"], record["m"], record["stage"])
                data[key][tuple(trial["config"])].extend(trial["us"])
    return {key: sorted(d, key=lambda v: median(d[v])) for key, d in data.items()}


def candidates(screen, model, m, kind):
    """Shortlist without using projection time as a full-layer result."""

    def fast(name, stage, take=3):
        return screen.get((name, model, m, stage), [])[:take]

    def pairs(g, d):
        for i, j in ((0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (2, 2)):
            if i < len(g) and j < len(d):
                yield g[i], d[j]

    def direct():
        gates = fast("direct", "gate", 4)
        downs = fast("direct", "down", 4)
        if m == 1:
            for g in gates:
                for d in downs:
                    yield g, d, True, 0
        else:
            for g, d in pairs(gates, downs):
                yield g, d, True, 0
                for span in [16, 64]:
                    yield (*g[:3], span), (*d[:3], span), True, 0

    if kind in ("decode", "all") and m <= 32:
        yield from direct()
    if kind in ("decode", "all") and m <= 512 and m >= 8:
        for g, d in pairs(fast("dots", "gate"), fast("dots", "down")):
            yield g, d, False, 0
    if kind in ("decode", "prefill", "all") and 32 <= m <= 2048:
        for g, d in pairs(fast("split", "gate"), fast("split", "down")):
            yield g, d, False, 0
        for g in fast("split", "gate", 2):
            for d in fast("dots", "down", 2):
                yield g, d, False, 0
        for g in fast("dots", "gate", 2):
            for d in fast("split", "down", 2):
                yield g, d, False, 0
    if kind in ("prefill", "all") and m >= 256:
        for gm in ("wave", "coop"):
            for dm in ("wave", "coop"):
                for g, d in pairs(fast(gm, "gate"), fast(dm, "down")):
                    yield g, d, False, 0
            for g in fast("split", "gate", 2):
                for d in fast(gm, "down", 2):
                    yield g, d, False, 0
            for d in fast("split", "down", 2):
                for g in fast(gm, "gate", 2):
                    yield g, d, False, 0


def restore(plan):
    g, d, direct, red = plan
    return tuple(g), tuple(d), direct, red


def winner(record):
    valid = [c for c in record["runs"] if "us" in c]
    return restore(min(valid, key=lambda c: median(c["us"]))["plan"])


def best(paths):
    group = defaultdict(dict)
    for p in paths:
        for r in rows(p):
            if "runs" in r:
                group[r["model"], r["m"]].update(
                    {
                        restore(run["plan"]): median(run["us"])
                        for run in r["runs"]
                        if "us" in run
                    }
                )
    return {k: sorted(v, key=v.get) for k, v in group.items()}


def down_exclusion(shape, tile):
    """Quarantine two timeouts and the matching masked loop on this build."""
    if len(tile) != 7 or tuple(tile[:5]) != (64, 128, 64, 32, 32):
        return None
    flags, mode = tile[5:]
    if (
        tuple(shape) == SHAPES["Qwen3"]
        and flags in (261771771290587652, 264023534597047044)
        and mode == 180143985094819841
    ):
        return "stalled capture"
    # In the disassembly of both refit and hybrid, the single-stage loop
    # with skipped LDS writes and a shortened tail can branch past a
    # workgroup barrier. Keep the separately unrolled candidates in play.
    if flags >> 55 & 3 == 3 and flags >> 57 & 3 and mode & 7 == 1:
        return "masked single-stage loop with conditional barrier"
    return None


def incompatible(shape, plan):
    """Reject combinations whose buffer or row order disagrees before launch."""
    h, i, e, _ = shape
    gate, down, direct, post = plan
    if reason := down_exclusion(shape, down):
        return reason
    f, u = gate[5:] if len(gate) == 7 else (0, 0)
    flags, modes = down[5:] if len(down) == 7 else (0, 0)
    band = (f >> 36) & 2047
    overlap = (u >> 47) & 3
    tail = (flags >> 36) & 2047
    parts = ((flags >> 21) & 63) or 1
    window = h // parts
    stripe = (0, 32, 64, 128, 256, 512, 1024, 2048)[(flags >> 18) & 7]
    if (gate[0] == 1) != (down[0] <= 1):
        tile = down if gate[0] == 1 else gate
        if len(tile) != 4 or (tile[0] >= 16 and tile[1] < 100):
            return "original slot layout"
    if post >> 18 and not direct and (128 << (((post >> 18) - 1) % 4)) < e:
        return "workgroup smaller than expert count"
    if (u | modes) >> 87 & 15:
        from slab import WIDTHS

        for bits, layout, width, shift in ((u, f, h, 13), (modes, flags, i, 8)):
            mode = bits >> 87 & 15
            if not mode:
                continue
            if width % WIDTHS[(mode - 1) % 5] or not 1 <= (post >> shift & 31) <= 16:
                return "incomplete activation slabs"
            if bits & ((511 << 17) | (63 << 64)) or layout & (1 << 61):
                return "activation slabs require shared rows"
        if u >> 87 & 15 and post >> 18 and ((post >> 18) - 1) & 8:
            return "merged token conversion uses linear rows"
        if modes >> 87 & 15 and (flags >> 62 or band or f & 32 or u & (1 << 31)):
            return "down slabs require separate conversion"
    if overlap and not band:
        return "extra gate buffer without bands"
    if (modes >> 47) & 3 and (parts == 1 or flags & (1 << 54)):
        return "extra down buffer without matching windows"
    if tail and (tail != band or gate[0] != down[0] or parts > 1 or overlap):
        return "inconsistent shared tile ranges"
    if flags >> 62 and (band or modes & (3 << 14)):
        return "incompatible scale and route metadata"
    if u & (1 << 31):
        wide = (
            len(down) == 4
            and down[0] >= 16
            and down[1] >= 100
            and (down[1] - 100) // 4 & 1
        ) or (
            len(down) == 7
            and (flags & (1 << 59) or (flags & (1 << 61) and not flags & 128))
        )
        if band or gate[1] != i or flags >> 62 or bool(wide) != bool(u & (1 << 32)):
            return "fused gate row requires its matching down order"
    if modes >> 64 & 63:
        if band or u & (1 << 31) or tail or flags & ((1 << 62) | (1 << 54) | 98304):
            return "complete K requires plain down row descriptors"
        if stripe or window % (down[1] << (modes >> 65 & 3)):
            return "incomplete group of down columns"
    if h % parts or (parts > 1 and window % down[1]):
        return "incomplete down window"
    if stripe and (parts > 1 or h % stripe):
        return "incomplete output stripe"
    red = post % 256
    vec = red % 16
    if 117 <= red < 128 or (red >= 128 and 9 <= red % 16 <= 14):
        if direct or down[0] <= 1 or window % 64:
            return "masked reduction needs grouped slots and aligned output"
        vec = 2
    elif 9 <= red < 117:
        mode, rest = divmod(red - 9, 12)
        vec = min(2 << (rest % 3), (window & -window) // 32)
        if (
            vec < 2
            or mode >= 9
            or (mode in (1, 2, 8) and window % (vec * (32 << (rest // 3))))
        ):
            return "incomplete reduction vector"
    if modes & (1 << 27) and (down[4] % 32 or window % 64 or vec == 1):
        return "paired stores require aligned reduction"
    return None


def interleaved_graphs(groups, captures, rounds, batch, copies):
    """Keep every capture position represented in every round and both halves."""
    assert captures >= 1 and rounds >= 1
    order = {
        (k, plan): graphs[k] for k in range(captures) for plan, graphs in groups.items()
    }
    samples = measure(order, rounds, target_us=batch, copies=copies, warmup_us=7500)
    return {
        plan: [samples[j, plan][i] for i in range(rounds) for j in range(captures)]
        for plan in groups
    }


def variants(p, model, m, case, options, rounds, batch, *, captures=1):
    h, i, e, top = SHAPES[model]
    x, banks, wt, ids, act, counts, seed = case
    out = torch.empty_like(x)
    pool = {}
    graphs = {}
    checks = {}
    expected = p.reference(x, *banks[0], wt, ids, activation=act)
    skipped = []
    for plan in dict.fromkeys(options):
        if hasattr(p, "_grids"):
            reason = incompatible(SHAPES[model], plan)
            if reason:
                skipped.append({"plan": plan, "reason": reason})
                continue
        config = p.Plan(*plan)
        spec = p._workspace_spec((m, h, e, i, top), config)
        ws = {}
        for key, shape, dtype in spec:
            if (key, shape, dtype) not in pool:
                pool[key, shape, dtype] = torch.empty(shape, dtype=dtype, device="cuda")
            ws[key] = pool[key, shape, dtype]

        def run(config=config, ws=ws):
            for bank in banks:
                p.moe_nvfp4(
                    x,
                    *bank,
                    wt,
                    ids,
                    activation=act,
                    out=out,
                    config=config,
                    workspace=ws,
                )

        group = []
        results = []
        try:
            for _ in range(captures):
                out.fill_(float("nan"))
                group.append(capture(run))
                results.append(error(out, expected))
        except AssertionError as exc:
            print("reject", plan, str(exc)[:200], flush=True)
            checks[plan] = {"failure": str(exc)[:300]}
            continue
        checks[plan] = {key: max(check[key] for check in results) for key in results[0]}
        graphs[plan] = group
    if not graphs:
        raise RuntimeError("No correct configs")
    timings = interleaved_graphs(graphs, captures, rounds, batch, len(banks))
    trials = [
        {
            "plan": plan,
            "check": check,
            **({"us": timings[plan]} if plan in timings else {}),
        }
        for plan, check in checks.items()
    ]
    fastest = min(timings, key=lambda config: median(timings[config]))
    latency = median(timings[fastest])
    mem = (
        sum(c > 0 for c in counts) * (3 * h * i * 9 / 16 + 8) + 4 * m * h + 8 * m * top
    ) / 631880
    compute = 6 * m * top * h * i / 225100000
    print(
        model,
        m,
        len(timings),
        fastest,
        round(latency, 2),
        round(100 * max(mem, compute) / latency, 2),
        flush=True,
    )
    return {
        "model": model,
        "m": m,
        "seed": seed,
        "copies": len(banks),
        "counts": counts,
        "runs": trials,
        **({"skipped": skipped} if skipped else {}),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("kind", choices=("decode", "prefill", "all"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--time-us", type=int, default=3000)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument("--ms", type=int, nargs="+")
    parser.add_argument("--screens", type=Path, nargs="+")
    args = parser.parse_args()
    screenfiles = args.screens or [
        RESULTS / (s + ".jsonl")
        for s in (
            ["direct", "dots", "split"]
            if args.kind == "decode"
            else ["wave", "coop", "split", "dots"]
        )
    ]
    screen = screens(screenfiles)
    mod = load(args.source)
    header = {
        "device": device(),
        "source": digest(args.source),
        "kind": args.kind,
        "rounds": args.rounds,
        "time_us": args.time_us,
        "screens": [digest(s) for s in screenfiles],
    }
    done = set()
    if args.out.is_file():
        log = rows(args.out)
        assert header == next(log)
        done = {(r["model"], r["m"]) for r in log}
    else:
        append(args.out, header)
    for model in args.models:
        for m in args.ms or [2**j for j in range(14)]:
            opts = list(candidates(screen, model, m, args.kind))
            if not opts or (model, m) in done:
                continue
            case = matched_inputs(model, m)
            assert case[-2] == samples(model, m)["counts"]
            record = variants(mod, model, m, case, opts, args.rounds, args.time_us)
            append(args.out, record)
            del case


if __name__ == "__main__":
    main()
