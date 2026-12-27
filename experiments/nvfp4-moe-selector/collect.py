"""Collect selected vLLM calls with rocprofv3, outside the graph timing runs."""

import argparse
import ctypes
import json
from pathlib import Path

from measure import launch
from sweep import HERE, backend, bench, inputs, layout, preset, torch


def control(active):
    lib = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
    toggle = lib.roctxProfilerResume if active else lib.roctxProfilerPause
    assert toggle(ctypes.c_uint64(0)) == 0


@torch.inference_mode()
def capture(case, record, module, label, forced):
    model, m = case["model"], case["m"]
    h, i, e, k = bench.SHAPES[model]
    x, banks, wt, ids, act, counts, seed = inputs(model, m)
    assert seed == case["seed"] and counts == case["counts"]
    out = torch.empty_like(x)
    with preset(module, forced):
        plan = module.workspace_plan(m, k, e, h, i)
        buffers = [x.new_empty(size) for size in plan.shapes]

        def call(weights):
            module.moe_nvfp4(x, *weights, wt, ids, out, *buffers, **act)

        for _ in range(3):
            call(banks[0])
            for weights in banks[1:]:
                call(weights)
            torch.cuda.synchronize()
            control(True)
            try:
                call(banks[0])
                torch.cuda.synchronize()
            finally:
                control(False)
        assert torch.isfinite(out).all()
    print(model, m, label, plan.schedule.name, flush=True)
    gate = layout(module, plan, (m, k, e, h, i))
    record.append(
        [model, m, label, plan.schedule.name, gate["gate_rows"], gate["wave_tail"]]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--grid", action="store_true", help="Force sweep candidates")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--choices", type=Path, help="Case to schedule list as JSON")
    args = parser.parse_args()
    _, *rows = map(json.loads, (HERE / "samples.jsonl").read_text().splitlines())
    choices = json.loads(args.choices.read_text()) if args.choices else None
    module = launch
    if choices or args.grid:
        from reference import baseline

        module = baseline()
    record = []
    for row in rows:
        m = row["m"]
        if args.cases and f"{row['model']}-{m}" not in args.cases:
            continue
        if choices is not None:
            for name in choices.get(f"{row['model']}-{m}", []):
                capture(row, record, module, name, name)
        elif args.grid:
            from sweep import candidates

            for name in candidates(m):
                capture(row, record, module, name, name)
        else:
            capture(row, record, module, "auto", None)
    args.out.write_text(
        json.dumps({"files": backend(module), "records": record}) + "\n"
    )


if __name__ == "__main__":
    main()
