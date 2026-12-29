"""Check capture, buffer reuse and dependencies in the output-window prototypes."""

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
    measure,
    paired,
)
from compare import check_change, reference, replay_inputs


def run(mod, oracle, model, m, count, choices, rounds, convert):
    case = matched_inputs(model, m, mib=256)
    h, i, e, top = SHAPES[model]
    x, banks, wt, ids, act, counts, seed = case
    expected = reference(case, oracle)
    changed = replay_inputs(case)
    alternate = reference(changed, oracle)
    results, graphs, storage, eager, plans = {}, {}, {}, {}, {}
    for name, bits in choices.items():
        gate = 64, 64, 128, 16, 16, 4612, 1
        down = 64, 128, 64, 32, 32, 4868 | (count << 21) | (1 << 17), 1 | bits
        if convert:
            gate = (*gate[:5], gate[5] | (41 << 36), 1 | bits)
            down = (*down[:6], 1 | (1 << 47) if name == "both" else 1)
        cfg = mod.Plan(gate, down, False, 194)
        plans[name] = (gate, down, False, 194)
        out = torch.full_like(x, float("nan"))
        ws = {
            key: torch.empty(shape, dtype=dtype, device=x.device)
            for key, shape, dtype in mod._workspace_spec((m, h, e, i, top), cfg)
        }
        for buf in ws.values():
            buf.view(torch.uint8).fill_(255)

        def call(cfg=cfg, out=out, ws=ws):
            for weights in banks:
                mod.moe_nvfp4(
                    x,
                    *weights,
                    wt,
                    ids,
                    activation=act,
                    config=cfg,
                    out=out,
                    workspace=ws,
                )

        call()
        eager[name] = error(out, expected)
        results[name] = out
        storage[name] = ws
        graphs[name] = capture(call)

    check = check_change(case, graphs, results, expected, changed, alternate)
    for index in range(4):
        for name, graph in graphs.items():
            results[name].fill_(float("nan"))
            for key, scratch in storage[name].items():
                if key == "parts" or key.startswith(("back", "mid")):
                    scratch.view(torch.uint8).fill_(255)
            graph.replay()
            assert torch.equal(results["serial"], results[name]), (index, name)
    times = measure(graphs, rounds, copies=len(banks), target_us=7000)
    return {
        "model": model,
        "m": m,
        "windows": count,
        "seed": seed,
        "counts": counts,
        "copies": len(banks),
        "configs": plans,
        "eager": eager,
        "checks": check,
        "us": times,
        "versus": {
            key: paired(times["serial"], v)
            for key, v in times.items()
            if key != "serial"
        },
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--streams", action="store_true")
    parser.add_argument("--convert", action="store_true")
    parser.add_argument("--rounds", type=int, default=24)
    args = parser.parse_args()
    assert not args.out.exists() and __debug__
    mod, oracle = load(args.source), lesson(MOE, 4)
    choices = {"serial": 0}
    if args.streams or args.convert:
        choices.update(double=1 << 47, triple=2 << 47)
    if args.convert:
        choices["both"] = 1 << 47
    if len(choices) == 1:
        parser.error("Choose an output method.")
    append(
        args.out,
        {
            "driver": digest(__file__),
            "source": digest(args.source),
            "oracle": digest(oracle.__file__),
            "device": device(),
            "settings": choices,
            "rounds": args.rounds,
            "mib": 256,
        },
    )
    for model, m, count in (
        ("Qwen4", 513, 4),
        ("Qwen3", 1024, 4),
        ("Inkling", 2048, 6),
        ("Qwen4", 8192, 8),
        ("Qwen3.8", 4096, 10),
    ):
        print(model, m, count, flush=True)
        result = run(mod, oracle, model, m, count, choices, args.rounds, args.convert)
        append(args.out, result)
        print(result["versus"], flush=True)


if __name__ == "__main__":
    main()
