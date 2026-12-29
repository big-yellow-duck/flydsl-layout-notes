"""Compare lesson 08 against a local vLLM checkout, without allocating GPU memory."""

import argparse
import runpy
from collections import Counter
from pathlib import Path

from common import MOE, SHAPES, lesson

SELECTOR = "vllm/model_executor/layers/fused_moe/experts/rdna4_nvfp4/selector.py"


def compare_projection(pair, target):
    method, source = pair
    expected = {
        "quant_dot": "Dot",
        "quant_sum": "Dot",
        "panel": "Panel",
        "striped": "SplitK",
    }
    assert type(target).__name__ == expected[method]
    fields = source._asdict()
    if method in ("quant_dot", "quant_sum"):
        assert fields.pop("buffer") is True
    if method == "striped":
        # vLLM folds these constants into the split-K kernel.
        for key in ("tie", "share", "pack", "fixed_stride", "local_fence"):
            assert fields.pop(key) is True
        assert fields.pop("load") == 6
    assert fields == target._asdict(), (method, fields, target)


def compare_plan(preset, plan):
    gate, down, (before, between, reduction, setup) = preset
    compare_projection(gate, plan.gate)
    compare_projection(down, plan.down)
    if gate[0] == "quant_dot":
        assert down[0] == "quant_sum" and not any(preset[2])
        return
    assert setup[2] and down[0] == "panel"
    style = 16 * int(before[2]) + 8 * int(before[1]) if before else 8
    if len(setup) == 5:
        style += 32 * setup[4]
    assert tuple(plan.route) == (setup[0], setup[1], style)
    if reduction and len(reduction) == 3:
        reduction = (*reduction, 0)
    assert plan.encode == between and plan.reduce == reduction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vllm", type=Path, help="Trusted local vLLM source tree")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Enable assertions for this check.")
    runtime = runpy.run_path(str(args.vllm / SELECTOR))
    module = lesson(MOE, 8)
    checked = Counter()
    assert runtime["MAX_TOKENS"] == 8192
    assert set(SHAPES.values()) == set(runtime["SCHEDULES"])
    for name, geometry in SHAPES.items():
        h, i, e, k = geometry
        plans = runtime["SCHEDULES"][geometry]
        assert len(plans) == 14
        for index, plan in enumerate(plans):
            m = 1 << index
            label = f"{name}-m{m}"
            try:
                compare_plan(module._PRESETS[label], plan)
            except AssertionError as exc:
                raise AssertionError(label) from exc
            checked[type(plan).__name__] += 1
        for m in range(1, 8193):
            label = module.select_config(m, h, e, i, k)
            bucket = int(label.removeprefix(f"{name}-m"))
            assert bucket.bit_count() == 1
            assert runtime["select"](m, geometry) is plans[bucket.bit_length() - 1], (
                name,
                m,
            )
    assert len(module._PRESETS) == sum(checked.values()) == 70
    print(f"Matched {dict(checked)} and {8192 * len(SHAPES):,} shape lookups.")


if __name__ == "__main__":
    main()
