"""Replay recorded router decisions with fresh BF16 tokens and NVFP4 test checkpoints."""

import argparse
import csv
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import torch
from common import (
    HERE,
    MOE,
    RESULTS,
    SHAPES,
    append,
    capture,
    device,
    digest,
    error,
    inputs,
    lesson,
    measure,
    paired,
)
from compare import reference
from controls import control
from tune import rows

ROOT = HERE.parent / "qwen4-bf16-comparison/routing/replays"
SUITES = ("queue1", "small", "int4")


def fixtures(suites):
    for suite in suites:
        folder = ROOT / suite
        with (folder / "manifest.csv").open() as f:
            for row in csv.DictReader(f):
                yield suite, row, folder / (row["case"] + ".npz")


def evaluate(case, mod, baseline, rounds, batch):
    h, i, e, k = SHAPES["Qwen4"]
    x, banks, wt, ids, act, counts, seed = case
    shape = len(x), h, e, i, k
    expected = reference(case, baseline)
    preset = mod.select_config(*shape)
    size = int(preset.rsplit("-m", 1)[1])
    graphs = {}
    checks = {}
    keep = {}
    outputs = {}
    options = {"tuned": (baseline, {}), "auto": (mod, {})}
    for other in (size // 2, size * 2):
        if 1 <= other <= 8192:
            name = f"Qwen4-m{other}"
            options[name] = (mod, {"config": name})
    for name, (module, setting) in options.items():
        storage = {
            key: torch.empty(dims, device=x.device, dtype=dtype)
            for key, dims, dtype in module._workspace_spec(shape, **setting)
        }
        keep[name] = storage
        out = torch.full_like(x, float("nan"))
        outputs[name] = out

        def forward(module=module, out=out, setting=setting, storage=storage):
            for bank in banks:
                module.moe_nvfp4(
                    x,
                    *bank,
                    wt,
                    ids,
                    activation=act,
                    out=out,
                    workspace=storage,
                    **setting,
                )

        graphs[name] = capture(forward)
        checks[name] = error(out, expected)
    pinned = mod.moe_nvfp4(x, *banks[0], wt, ids, activation=act, config=preset)
    assert torch.equal(pinned, outputs["auto"])
    times = measure(graphs, rounds, target_us=batch, copies=len(banks), warmup_us=12000)
    best = min((k for k in times if k != "tuned"), key=lambda k: median(times[k]))
    return {
        "label": preset,
        "seed": seed,
        "copies": len(banks),
        "active": sum(c > 0 for c in counts),
        "peak": max(counts),
        "checks": checks,
        "pinned_equal": True,
        "us": times,
        "paired": paired(times["tuned"], times["auto"]),
        "best": best,
        "gap_pct": 100 * (median(times["auto"]) / median(times[best]) - 1),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--lessons", type=Path, default=MOE)
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--batch", type=int, default=4600)
    parser.add_argument("--control", type=Path, default=RESULTS / "control-tuned.jsonl")
    args = parser.parse_args()
    mod = lesson(args.lessons, 8)
    base = lesson(MOE, 4)
    controls = {
        r["m"]: r["pick"] for r in rows(args.control) if r.get("model") == "Qwen4"
    }
    header = {
        "device": device(),
        "source": digest(__file__),
        "control": digest(args.control),
        "modules": {"4": digest(base.__file__), "8": digest(mod.__file__)},
        "mib": 256,
        "rounds": args.rounds,
        "batch": args.batch,
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["suite"], r["case"]) for r in data}
    else:
        append(args.out, header)
    with TemporaryDirectory() as temp:
        for suite, row, path in fixtures(args.suites):
            tag = row["case"]
            if (suite, tag) in done:
                continue
            m = int(row["m"])
            with np.load(path, allow_pickle=False) as data:
                wt = torch.from_numpy(data["topk_weights"]).to("cuda").contiguous()
                ids = torch.from_numpy(data["topk_ids"]).to("cuda").contiguous()
            case = inputs("Qwen4", m, mib=256, offset=100000, routing=(wt, ids))
            selected = mod.select_config(m, 2048, 256, 512, 8)
            pick = controls[int(selected.rsplit("-m", 1)[1])]
            height, step = map(int, pick.split("x"))
            baseline = control(base, temp, 4, height, step)
            result = evaluate(case, mod, baseline, args.rounds, args.batch)
            assert result["active"] == int(row["active"]) and result["peak"] == int(
                row["peak"]
            )
            result.update(suite=suite, case=tag, m=m, control=pick, router=digest(path))
            append(args.out, result)
            print(
                suite,
                tag,
                m,
                selected,
                result["best"],
                round(result["gap_pct"], 2),
                round(result["paired"]["saved_pct"], 2),
                flush=True,
            )
            del case


if __name__ == "__main__":
    main()
