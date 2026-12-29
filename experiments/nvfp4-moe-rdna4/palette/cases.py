"""The RDNA 3 small-decode routes and the uniform RDNA 4 grid."""

import json
import math
from pathlib import Path

import direct
import torch
from common import HERE, SHAPES, digest, load, matched_inputs
from tune import restore

ROOT = Path(__file__).resolve().parent
SOURCE = HERE.parent / "nvfp4-moe-rdna3" / "compare.py"
LAYOUTS = ROOT / "plans.json"
PLANS = json.loads(LAYOUTS.read_text())
TRACES = (
    "decode-m1-p50",
    "decode-m2-p50",
    "decode-m2-p95",
    "answer-majority-2-8-p95",
    "decode-m4-p50",
    "decode-m4-p95",
    "reasoning-majority-2-8-p50",
    "decode-m8-p50",
    "decode-m8-p95",
    "reasoning-majority-2-8-p95",
)


def problem(label, mib):
    """Reuse the exact recorded IDs, coefficients, and seeded checkpoint recipe."""
    if label in TRACES:
        rdna3 = load(SOURCE)
        bank = rdna3.tensors()
        x, *_, wt, ids = rdna3.inputs(label, bank)
        h, i, e, k = SHAPES["Qwen4"]
        assert (h, i, e, k) == (rdna3.H, rdna3.I, rdna3.E, rdna3.TOP)
        counts = torch.bincount(ids.cpu().flatten(), minlength=e).tolist()
        active = sum(bool(n) for n in counts)
        copies = max(1, math.ceil(mib * 2**20 / (active * h * i * 27 // 16)))
        banks = [bank] + [tuple(v.clone() for v in bank) for _ in range(copies - 1)]
        path = rdna3.REPLAYS / (label + ".npz")
        return "Qwen4", (x, banks, wt, ids, "silu", counts, len(x) + 2003), digest(path)
    model, m = label.split("-")
    return model, matched_inputs(model, int(m), mib=mib), None


def layouts(model, m):
    bucket = min((1, 2, 4, 8, 16), key=lambda size: (abs(size - m), -size))
    record = PLANS["layouts"][f"{model}-{bucket}"]
    plan = direct.Plan(*restore(record["native"]))
    assert direct._compatible(plan, *SHAPES[model][:2])
    return plan, restore(record["selected"]), record["tokens"]


def build(case, kind):
    from palettes import prepare_palette

    return [prepare_palette(*b[-2:], kind) for b in case[1]]


def whole(
    model,
    case,
    plan,
    tables=None,
    *,
    source=direct,
    buffer=False,
    projection="both",
    fresh=None,
):
    """Keep all inputs and outputs alive for the duration of the captured graph."""
    from common import capture
    from palettes import prepare_palette

    x, banks, wt, ids, act, *_ = case
    h, i, e, k = SHAPES[model]
    shape = len(x), h, e, i, k
    spec = (
        direct._workspace_spec(shape)
        if source is direct
        else source._workspace_spec(shape, plan)
    )
    ws = {
        key: torch.empty(dims, device=x.device, dtype=dtype)
        for key, dims, dtype in spec
    }
    out = torch.empty((len(banks), *x.shape), device=x.device, dtype=x.dtype)

    def forward():
        for j, b in enumerate(banks):
            kwargs = {}
            if source is direct:
                table = (
                    prepare_palette(*b[-2:], fresh)
                    if fresh
                    else tables[j]
                    if tables
                    else None
                )
                kwargs = {"palette": table, "buffer": buffer, "projections": projection}
            source.moe_nvfp4(
                x,
                *b,
                wt,
                ids,
                out=out[j],
                workspace=ws,
                config=plan,
                activation=act,
                **kwargs,
            )

    return capture(forward), out, ws


def routes(case, oracle):
    x, banks, wt, ids, act, *_ = case
    experts = len(banks[0][0])
    original = wt.clone(), ids.clone()
    move = wt.flip(1), (ids + 1) % experts
    repeated = ids.clone()
    repeated[:, 1] = repeated[:, 0]
    repeated[::2, 2] = -1
    repeated[1::2, 3] = experts
    repeated[-1] = -1 if len(ids) > 1 else 0
    signed = wt.clone()
    signed[:, 1].neg_()
    cases = {}
    for name, (w, r) in (
        ("changed", move),
        ("duplicates", (signed, repeated)),
        ("original", original),
    ):
        expected = oracle.reference(x, *banks[0], w, r, activation=act)
        cases[name] = w, r, expected
    return cases


def verify(captured, case, targets, *, against=None):
    from common import error

    graph, out, ws = captured
    checks = {}
    results = {}
    wt, ids = case[2:4]
    for state, (w, r, expected) in targets.items():
        wt.copy_(w)
        ids.copy_(r)
        out.fill_(float("nan"))
        for buf in ws.values():
            buf.view(torch.uint8).fill_(255)
        graph.replay()
        report = error(out, expected.expand_as(out))
        if not torch.equal(out, out[:1].expand_as(out)):
            raise AssertionError("Changing the checkpoint address changed the answer")
        if against is not None:
            report["different"] = int(torch.count_nonzero(out[0] != against[state]))
        checks[state] = report
        results[state] = out[0].clone()
    return checks, results
