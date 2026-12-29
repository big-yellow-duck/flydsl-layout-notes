"""Change only the addresses of the E4M3FN scales in a short MoE graph."""

import argparse
import math
from pathlib import Path
from statistics import median

import torch
from common import (
    MOE,
    SHAPES,
    append,
    device,
    digest,
    error,
    lesson,
    matched_inputs,
    measure,
    paired,
)
from compare import reference, samples
from qualify import graph
from tune import rows

MIB = 2**20


def sizes(shape, active, free):
    h, i, experts, _ = shape
    scale = 3 * h * i // 16
    banks = math.ceil(256 * MIB / (active * 9 * scale))
    # Replay the same sequence of packed payloads in both graphs. Expand
    # only the scale working set, counting inactive experts in the cap.
    primary = banks * experts * (9 * scale + 8)
    per_pass = banks * experts * scale
    budget = min(21 * 2**30, int(free * 0.8))
    passes = max(2, math.ceil(128 * MIB / (banks * active * scale)))
    passes = min(passes, 1 + (budget - primary) // per_pass)
    if passes < 2:
        raise RuntimeError("Insufficient room for the matched scale control")
    return banks, passes, banks * active * scale / MIB


def compare(mod, oracle, model, m, rounds, target):
    h, i, e, top = SHAPES[model]
    shape = m, h, e, i, top
    counts = samples(model, m)["counts"]
    active = sum(n > 0 for n in counts)
    torch.cuda.empty_cache()
    n, passes, volume = sizes(SHAPES[model], active, torch.cuda.mem_get_info()[0])
    case = matched_inputs(model, m, mib=256)
    x, banks, *rest = case
    assert len(banks) == n and case[-2] == counts
    expected = reference(case, oracle)
    primary = banks * passes
    spread = list(banks)
    for w1, w2, s1, s2, g1, g2 in primary[n:]:
        spread.append((w1, w2, s1.clone(), s2.clone(), g1, g2))
    for idx in (0, 1, 4, 5):
        assert all(a[idx] is b[idx] for a, b in zip(primary, spread, strict=True))
    for idx in (2, 3):
        assert len({b[idx].data_ptr() for b in spread}) == n * passes
    graphs, outputs, keep, checks = {}, {}, {}, {}
    for name, sequence in (("primary", primary), ("spread", spread)):
        out = torch.full_like(x, float("nan"))
        graphs[name], keep[name] = graph(mod, shape, (x, sequence, *rest), out)
        checks[name] = error(out, expected)
        outputs[name] = out
    assert torch.equal(outputs["primary"], outputs["spread"])
    times = measure(
        graphs, rounds, target_us=target, copies=n * passes, warmup_us=30000
    )
    return {
        "model": model,
        "m": m,
        "seed": case[-1],
        "active": active,
        "passes": passes,
        "copies": n,
        "packed_mib": volume * 8,
        "scale_mib": {"primary": volume, "spread": passes * volume},
        "checks": checks,
        "us": times,
        "change_pct": 100 * (median(times["spread"]) / median(times["primary"]) - 1),
        "reuse": paired(times["spread"], times["primary"]),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lessons", type=Path, default=MOE)
    parser.add_argument("--ms", nargs="+", type=int, default=[1 << j for j in range(8)])
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--time-us", type=int, default=8000)
    args = parser.parse_args()
    mod, oracle = lesson(args.lessons, 8), lesson(MOE, 4)
    header = {
        "device": device(),
        "driver": digest(__file__),
        "source": digest(mod.__file__),
        "oracle": digest(oracle.__file__),
        "rounds": args.rounds,
        "time_us": args.time_us,
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, header)
    for name in SHAPES:
        for m in args.ms:
            if (name, m) in done:
                continue
            result = compare(mod, oracle, name, m, args.rounds, args.time_us)
            append(args.out, result)
            print(
                name, m, result["scale_mib"], round(result["change_pct"], 2), flush=True
            )
            done.add((name, m))


if __name__ == "__main__":
    main()
