"""Qualify each standalone specialist and verify the automatic selector on the full grid."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from common import (
    MOE,
    RESULTS,
    SHAPES,
    append,
    capture,
    device,
    digest,
    lesson,
    matched_inputs,
    measure,
    paired,
)
from compare import check_change, reference, replay_inputs, samples
from controls import control
from selection import effective, family
from tune import rows


def graph(module, shape, case, out, *, pool=None, **options):
    """Use separate scratch for replay checks, or share matching buffers for timing."""
    x, banks, weights, ids, act, _, _ = case
    if pool is None:
        pool = {}
    workspace = {}
    for key, dims, dtype in module._workspace_spec(shape, **options):
        slot = key, dims, dtype
        if slot not in pool:
            pool[slot] = torch.empty(dims, dtype=dtype, device=x.device)
        workspace[key] = pool[slot]

    def run():
        for bank in banks:
            module.moe_nvfp4(
                x,
                *bank,
                weights,
                ids,
                out=out,
                workspace=workspace,
                activation=act,
                **options,
            )

    return capture(run), workspace


def trial(modules, model, m, case, rounds, batch):
    h, i, e, top = SHAPES[model]
    shape = m, h, e, i, top
    x, banks, weights, ids, act, _, _ = case
    reference_module = modules["default"]
    candidate = modules["specialist"]
    selector = modules["selector"]
    preset = selector.select_config(*shape)
    assert candidate.select_config(*shape) == preset == f"{model}-m{m}"
    assert selector._preset(shape) == selector._preset(shape, preset)
    scheduled = selector._preset(shape)
    proposed = candidate._preset(shape)
    outputs = {k: torch.full_like(x, float("nan")) for k in modules}
    graphs = {}
    keep = {}
    expected = reference(case, reference_module)
    changed = replay_inputs(case)
    alternate = reference(changed, reference_module)
    for name, mod in modules.items():
        graphs[name], keep[name] = graph(mod, shape, case, outputs[name])
    checks = check_change(case, graphs, outputs, expected, changed, alternate)
    pinned = selector.moe_nvfp4(
        x, *banks[0], weights, ids, activation=act, config=preset
    )
    assert torch.equal(pinned, outputs["selector"]), (
        "automatic and pinned outputs disagree"
    )
    same = effective(shape, scheduled) == effective(shape, proposed)
    if same:
        assert torch.equal(pinned, outputs["specialist"]), "reused preset disagrees"
    timings = measure(
        graphs, rounds, target_us=batch, copies=len(banks), warmup_us=40000
    )
    comparisons = {
        f"{base}_{impl}": paired(timings[base], timings[impl])
        for impl in ("specialist", "selector")
        for base in ("tuned", "default")
    }
    if not same:
        comparisons["specialist_selector"] = paired(
            timings["specialist"], timings["selector"]
        )
    return {
        "label": preset,
        "specialist": proposed,
        "selector": scheduled,
        "family": family(scheduled),
        "same": same,
        "pinned_equal": True,
        "checks": checks,
        "us": timings,
        "versus": comparisons,
        "pass": all(r["pass"] for r in comparisons.values()),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument(
        "--ms", nargs="+", type=int, default=[1 << j for j in range(14)]
    )
    parser.add_argument("--lessons", type=Path, default=MOE)
    parser.add_argument("--control", type=Path, default=RESULTS / "control-tuned.jsonl")
    parser.add_argument("--mib", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--batch", type=int, default=9000)
    args = parser.parse_args()
    before = lesson(MOE, 4)
    modules = {4: before, **{j: lesson(args.lessons, j) for j in (5, 6, 7, 8)}}
    header = {
        "device": device(),
        "source": digest(__file__),
        "control": digest(args.control),
        "modules": {str(k): digest(v.__file__) for k, v in modules.items()},
        "rounds": args.rounds,
        "mib": args.mib,
        "batch": args.batch,
    }
    source = rows(args.control)
    meta = next(source)
    assert meta["modules"]["4"] == header["modules"]["4"]
    assert meta["mib"] == args.mib and meta["device"] == header["device"]
    controls = {(r["model"], r["m"]): r for r in source}
    done = set()
    if args.out.is_file():
        previous = rows(args.out)
        if next(previous) != header:
            raise ValueError("Use a new file for changed sources.")
        done = {(r["model"], r["m"]) for r in previous}
    else:
        append(args.out, header)
    with TemporaryDirectory() as temp:
        for model in args.models:
            for m in args.ms:
                if (model, m) in done:
                    continue
                idx = 5 if m <= 16 else 6 if m <= 128 else 7
                case = matched_inputs(model, m, mib=args.mib)
                spec = controls[model, m]
                original = samples(model, m)
                assert case[-2] == spec["counts"] == original["counts"]
                assert case[-1] == spec["seed"] == original["seed"]
                assert len(case[1]) == spec["copies"]
                r, s = map(int, spec["pick"].split("x"))
                tuned = control(before, temp, 4, r, s)
                comparison = {
                    "default": before,
                    "tuned": tuned,
                    "specialist": modules[idx],
                    "selector": modules[8],
                }
                result = trial(comparison, model, m, case, args.rounds, args.batch)
                result.update(
                    model=model,
                    m=m,
                    lesson=idx,
                    control=spec["pick"],
                    seed=case[-1],
                    counts=case[-2],
                    copies=len(case[1]),
                )
                append(args.out, result)
                pair = result["versus"]["tuned_specialist"]
                print(
                    model,
                    m,
                    idx,
                    result["pass"],
                    result["family"],
                    result["same"],
                    round(pair["saved_pct"], 2),
                    pair["wins"],
                    round(result["versus"]["tuned_selector"]["new_us"], 3),
                    flush=True,
                )
                del case
    if any(not r["pass"] for r in rows(args.out) if "versus" in r):
        raise SystemExit(
            "At least one comparison failed. Keep that trial outside the progression."
        )


if __name__ == "__main__":
    main()
