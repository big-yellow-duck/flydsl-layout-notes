"""Tune the preceding lesson by specializing its constants in temporary copies."""

import argparse
import math
import time
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from textwrap import indent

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
    measure,
    paired,
)
from compare import check_change, reference, replay_inputs, samples
from early import full


def control(module, folder, index, rows, steps):
    """Adjust the fixed wave height and unroll. Lesson 01 owns one WMMA tile."""
    path = Path(folder) / f"lesson{index}_{rows}_{steps}.py"
    if not path.exists():
        code = Path(module.__file__).read_text()
        if index == 1:
            assert rows == 16
            if steps != 1:
                line = "    for group in range(k // 16):\n"
                prefix, body = code.split(line)
                body, tail = body.split("    store = fx.make_copy_atom", 1)
                code = (
                    prefix + f"    for stage in range(k // (16 * {steps})):\n"
                    f"        for offset in fx.range_constexpr({steps}):\n"
                    f"            group = stage * {steps} + offset\n"
                    + indent(body, "    ")
                    + "    store = fx.make_copy_atom"
                    + tail
                )
        else:
            assert code.count("    STEPS = 4\n") == 1
            code = code.replace("    STEPS = 4\n", f"    STEPS = {steps}\n")
            if index == 2:
                code = (
                    code.replace("    BM = 16\n", f"    BM = {rows}\n")
                    .replace("tile_capacity(r, e, 16)", f"tile_capacity(r, e, {rows})")
                    .replace(
                        "ids.flatten(), e, 16, 16, stream",
                        f"ids.flatten(), e, {rows}, {rows}, stream",
                    )
                )
            else:
                rule = "    return 16 if routes <= 16 * experts else 32 if routes <= 32 * experts else 64"
                assert rule in code
                code = code.replace(rule, f"    return {rows}")
        path.write_text(code)
    return load(path)


def eager_time(functions, banks, rounds, expected):
    checks = {k: error(fn(banks[0]), expected) for k, fn in functions.items()}
    us = {k: [] for k in functions}
    names = list(functions)
    for step in range(rounds + 2):
        j = step % len(names)
        for key in names[j:] + names[:j]:
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            for bank in banks:
                result = functions[key](bank)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e3 / len(banks)
            if step >= 2:
                us[key].append(elapsed)
    error(result, expected)
    return us, checks


def eager(modules, folder, args):
    final = modules[3]
    h, e, i, top = 512, 16, 256, 2
    for m in (1, 32, 257):
        x, w1, w2, s1, s2, g1, g2, wt, ids = final.make_inputs(m, h, e, i, top)
        if m > 1:
            ids[1] = ids[1, 0].item()
            ids[-1] = -1
            x[0] = 0
        active = ids[ids >= 0].unique().numel()
        copies = math.ceil(64 * 2**20 / (active * 3 * h * i * 9 // 16))
        weights = (w1, w2, s1, s2, g1, g2)
        banks = [weights] + [
            tuple(w.clone() for w in weights) for _ in range(copies - 1)
        ]
        for act in ("silu", "gelu_tanh", ("situ", 7.0, 7.0)):
            expected = final.reference(x, *weights, wt, ids, activation=act)
            base = modules[1]
            for level in (1, 2):
                choices = {
                    f"{r}x{s}": control(modules[level], folder, level, r, s)
                    for r in ([16] if level == 1 else [16, 32])
                    for s in (1, 2, 4, 8)
                }

                def call(bank, mod, index, down, x=x, wt=wt, ids=ids, act=act):
                    return full(
                        mod if index == 1 else down,
                        mod if index == 2 else modules[2],
                        final,
                        index,
                        x,
                        *bank,
                        wt,
                        ids,
                        act,
                    )

                candidates = {
                    name: lambda bank, mod=mod, level=level, base=base: call(
                        bank, mod, level, base
                    )
                    for name, mod in choices.items()
                }
                trial, verified = eager_time(candidates, banks, args.screen, expected)
                key = min(trial, key=lambda n: median(trial[n]))
                if level == 1:
                    base = choices[key]
                funcs = {
                    "before": candidates[key],
                    "after": lambda bank, level=level, base=base: call(
                        bank, modules[level + 1], level + 1, base
                    ),
                }
                us, checks = eager_time(funcs, banks, args.rounds, expected)
                record = {
                    "base": level,
                    "m": m,
                    "act": act,
                    "shape": [h, i, e, top],
                    "copies": copies,
                    "trials": trial,
                    "trial_checks": verified,
                    "pick": key,
                    "checks": checks,
                    "us": us,
                    "paired": paired(*us.values()),
                }
                append(args.out, record)
                print(level, m, act, key, record["paired"], flush=True)


def screen(modules, folder, index, model, m, case, rounds):
    """Screen identical layer graphs with the predecessor's own source and shared scratch."""
    h, i, e, top = SHAPES[model]
    x, banks, wt, ids, act, _, _ = case
    # Include the original schedule and alternatives on both sides of its height.
    configs = [
        (r, s)
        for r in (16, 32, 48, 64)
        for s in (1, 2, 4, 8)
        if h % (s * 16) == i % (s * 16) == 0
    ]
    graphs = {}
    pool = {}
    checks = {}
    out = torch.empty_like(x)
    expected = reference(case, modules[index])
    for rows, steps in configs:
        mod = control(modules[index], folder, index, rows, steps)
        ws = {}
        for spec in mod._workspace_spec((m, h, e, i, top)):
            key, shape, dtype = spec
            if spec not in pool:
                pool[spec] = torch.empty(shape, dtype=dtype, device=x.device)
            ws[key] = pool[spec]

        def run(mod=mod, ws=ws):
            for bank in banks:
                mod.moe_nvfp4(x, *bank, wt, ids, activation=act, workspace=ws, out=out)

        key = f"{rows}x{steps}"
        out.fill_(float("nan"))
        graphs[key] = capture(run)
        checks[key] = error(out, expected)
    times = measure(graphs, rounds, copies=len(banks), target_us=3500, warmup_us=6000)
    pick = min(times, key=lambda a: median(times[a]))
    return {"trials": times, "trial_checks": checks, "pick": pick}


def validate(modules, case, rounds, batch=10000):
    x, banks, wt, ids, act, _, _ = case
    graphs = {}
    outputs = {}
    storage = {}
    expected = reference(case, next(iter(modules.values())))
    changed = replay_inputs(case)
    alternate = reference(changed, next(iter(modules.values())))
    for name, mod in modules.items():
        out = torch.empty_like(x)
        outputs[name] = out

        shape = (
            len(x),
            x.shape[-1],
            len(banks[0][0]),
            banks[0][1].shape[2] * 2,
            ids.shape[1],
        )
        storage[name] = {
            k: torch.empty(dims, dtype=dtype, device=x.device)
            for k, dims, dtype in mod._workspace_spec(shape)
        }

        def run(out=out, mod=mod, ws=storage[name]):
            for bank in banks:
                mod.moe_nvfp4(x, *bank, wt, ids, activation=act, out=out, workspace=ws)

        graphs[name] = capture(run)
    checks = check_change(case, graphs, outputs, expected, changed, alternate)
    timings = measure(
        graphs, rounds, target_us=batch, copies=len(banks), warmup_us=40000
    )
    return {"checks": checks, "us": timings, "paired": paired(*timings.values())}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("eager", "packed", "control"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument("--ms", type=int, nargs="+")
    parser.add_argument("--mib", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--screen", type=int, default=8)
    args = parser.parse_args()
    modules = {j: lesson(MOE, j) for j in range(1, 5)}
    header = {
        "device": device(),
        "modules": {str(j): digest(mod.__file__) for j, mod in modules.items()},
        "source": digest(__file__),
        "rounds": args.rounds,
        "screen": args.screen,
        "mib": 64 if args.kind == "eager" else args.mib,
        "kind": args.kind,
    }
    done = set()
    if args.out.is_file():
        import json

        lines = args.out.read_text().splitlines()
        if args.kind == "eager" or header != json.loads(lines[0]):
            raise ValueError("Choose a fresh file for a new study")
        done = {(row["model"], row["m"]) for row in map(json.loads, lines[1:])}
    else:
        append(args.out, header)
    with TemporaryDirectory() as folder:
        if args.kind == "eager":
            eager(modules, folder, args)
            return
        index = 3 if args.kind == "packed" else 4
        default = [1, 128, 8192] if index == 3 else [1 << j for j in range(14)]
        for model in args.models:
            for m in args.ms or default:
                if (model, m) in done:
                    continue
                case = matched_inputs(model, m, mib=args.mib)
                assert case[-2] == samples(model, m)["counts"]
                record = screen(modules, folder, index, model, m, case, args.screen)
                if index == 3:
                    r, s = map(int, record["pick"].split("x"))
                    before = control(modules[3], folder, 3, r, s)
                    record.update(
                        validate(
                            {"before": before, "after": modules[4]}, case, args.rounds
                        )
                    )
                record.update(
                    model=model,
                    m=m,
                    seed=case[-1],
                    counts=case[-2],
                    copies=len(case[1]),
                )
                print(
                    model,
                    m,
                    record["pick"],
                    round(median(record["trials"][record["pick"]]), 2),
                    record.get("paired"),
                    flush=True,
                )
                append(args.out, record)
                del case


if __name__ == "__main__":
    main()
