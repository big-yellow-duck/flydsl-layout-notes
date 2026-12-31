"""Pilot and held-out wave32 store tests. Run via lab1151/run.sh only."""

import argparse
import json
import random
import traceback
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from lab1151.rdna_linear.ops import resolve
from lab1151.rdna_linear.projection import PrefetchConfig
from lab1151.rdna_linear.projection import matmul_prefetch as control_gemm

from .targets import SIZES as SHAPES
from .trial import EpiConfig, matmul_prefetch

ROOT = Path(__file__).resolve().parent
QGRAPHS = json.loads((ROOT.parent / "runs/qgraphs.json").read_text())


def timed(graph, repeats=1):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    stop.record()
    stop.synchronize()
    return 1000 * start.elapsed_time(stop) / repeats


def capture(x, w, spec):
    if spec["kernel"] == "vector_store":
        from .vector_store import VectorStoreConfig, matmul_vector_store

        op = matmul_vector_store
        cfg = VectorStoreConfig(**{q: v for q, v in spec.items() if q != "kernel"})
    elif "width" in spec:
        op = matmul_prefetch
        cfg = EpiConfig(**{k: v for k, v in spec.items() if k != "kernel"})
    else:
        op, cfg = resolve(spec)
    op(x, w, cfg)
    op(x, w, cfg)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        y = op(x, w, cfg)
    return g, y


def check(graphs, x, w):
    # Refill both captured operands, including poison in B's unused pitch.
    x.normal_()
    w.normal_()
    cols = torch.linspace(0, len(w) - 1, 128, device="cuda").long()
    ref = x.float() @ w.index_select(0, cols).float().T
    linear = F.linear(x, w)
    errors = []
    for j, (graph, y) in enumerate(graphs):
        y.fill_(float("nan"))
        graph.replay()
        assert torch.isfinite(y).all().item(), ("unwritten or nonfinite", j)
        diff = float((y.index_select(1, cols).float() - ref).norm() / ref.norm())
        direct = float((linear.float() - y.float()).norm() / linear.float().norm())
        exact = torch.equal(y, graphs[0][1])
        assert diff < 0.003 and direct < 0.006, (j, diff, direct)
        assert exact, (j, "unexpected change in BF16 values")
        errors.append((diff, direct, exact))
    return errors


@dataclass(frozen=True)
class FP32Control(PrefetchConfig):
    output_fp32: bool = True


def special(graphs, x, w, base):
    """Exhaust finite BF16 values, exact halfway sums and exceptional operands."""
    n = len(w)
    assert 65536 % n == 0
    groups = 65536 // n
    assert len(x) >= groups and x.size(1) >= 2 * groups
    bits = torch.arange(65536, dtype=torch.int32)
    value = bits.to(torch.int16).view(torch.bfloat16)
    valid = torch.isfinite(value)
    exp = (bits >> 7) & 255
    half = torch.ldexp(torch.ones_like(bits, dtype=torch.float32), exp - 135).to(
        value.dtype
    )
    half = torch.where(value < 0, -half, half)
    half[~valid] = 0
    value[~valid] = 0
    ids = torch.arange(groups, device=x.device)
    x.zero_()
    x[ids, ids] = 1
    x[ids, ids + groups] = 1
    w.zero_()
    w[:, :groups].copy_(value.view(groups, n).T)
    stats = {}
    reference = FP32Control(**{k: v for k, v in base.items() if k != "kernel"})
    for phase in ("finite", "tie", "unit_tie", "negative_tie", "special"):
        if phase == "tie":
            w[:, groups : 2 * groups].copy_(half.view(groups, n).T)
        if phase in ("unit_tie", "negative_tie"):
            x.fill_(1)
            w.zero_()
            sign = 1 if phase == "unit_tie" else -1
            w[:, 0].copy_((sign * (1 + torch.arange(n) % 128 / 128)).to(value.dtype))
            w[:, 1] = sign * 2.0**-8
        if phase == "special":
            x.fill_(1)
            w.zero_()
            # Positive/negative infinities and all 254 BF16 NaN bit patterns.
            w[:256, 0].copy_(bits[~valid].to(torch.int16).view(torch.bfloat16))
            w[256, 0] = float("inf")
            w[256, 1] = -float("inf")
        baseline = None
        counts = []
        for j, (g, y) in enumerate(graphs):
            g.replay()
            out = y[:groups].cpu()
            if j == 0:
                baseline = out
            same_bits = baseline.view(torch.int16) == out.view(torch.int16)
            both_nan = torch.isnan(baseline) & torch.isnan(out)
            assert (same_bits | both_nan).all(), (phase, j, "conversion mismatch")
            counts.append(int((~same_bits).sum()))
        stats[phase] = counts
        full = control_gemm(x, w, reference)[:groups].cpu()
        cast = full.to(torch.bfloat16)
        mismatch = ~((cast == baseline) | (torch.isnan(cast) & torch.isnan(baseline)))
        if mismatch.any():
            idx = mismatch.flatten().nonzero().flatten()
            raise AssertionError(
                (
                    phase,
                    "FP32 WMMA vs original store",
                    len(idx),
                    [
                        (
                            int(i),
                            float(cast.flatten()[i]),
                            float(full.flatten()[i]),
                            float(baseline.flatten()[i]),
                        )
                        for i in idx[:6]
                    ],
                )
            )
        if phase == "unit_tie":
            expected = (1 + torch.arange(n) % 128 / 128 + 2.0**-8).to(value.dtype)
            assert torch.equal(expected, baseline[0])
        if phase == "negative_tie":
            exact = -(1 + torch.arange(n) % 128 / 128 + 2.0**-8)
            stats["negative_midpoint_cpu_miss"] = int(
                (exact.to(value.dtype) != baseline[0]).sum()
            )
        if phase == "special":
            assert int(torch.isnan(baseline).sum()) == 255 * groups
            assert int(torch.isinf(baseline).sum()) == 2 * groups
        if phase == "tie":
            expected = (value.float() + half.float()).to(torch.bfloat16).view(groups, n)
            # Exponents below 9 would require a subnormal second operand.
            # All exponent ranges still compare bitwise to the original WMMA.
            normal = ((exp >= 9) & valid).view(groups, n)
            bad = (normal & (expected != baseline)).flatten().nonzero().flatten()
            stats["midpoint_mismatch_cpu_before_store"] = len(bad)
            exact = (value.float() + half.float()).view(torch.int32)
            delta = full.view(torch.int32).flatten()[bad] - exact[bad]
            vals, counts = torch.unique(delta, return_counts=True)
            stats["mismatched_accumulator_fp32_bit_deltas"] = dict(
                zip(vals.tolist(), counts.tolist(), strict=True)
            )
            stats["mismatched_negative_inputs"] = int((value[bad] < 0).sum())
            print(
                "CPU sum vs WMMA control mismatch count",
                len(bad),
                "first",
                [
                    (
                        int(i),
                        float(expected.flatten()[i]),
                        float(full.flatten()[i]),
                        float(baseline.flatten()[i]),
                    )
                    for i in bad[:6]
                ],
                flush=True,
            )
    print("special input bit differences", stats, flush=True)
    return stats


def variants(base, args):
    widths = [1, 2, 4, 8]
    cols = base["group_tile_n"] // (16 * base["waves_n"])
    widths.extend(v for v in (12, 22, 24) if cols % (v % 10) == 0)
    widths.extend(
        v for v in (32, 34, 38, 42, 44, 48, 52, 54, 58) if cols % (v % 10) == 0
    )
    if args.plan == "rne":
        return [base] + [
            base | {"width": w, "store_cache": c, "fast_rne": 1}
            for w in widths
            for c in ((3, 0) if w in (1, 2, 22) else (3,))
        ]
    rows = [base] + [
        base | {"width": width, "store_cache": cache}
        for width in widths
        for cache in (3, 0)
    ]
    rows += [
        base | {"width": w, "store_cache": 3, "exchange": 2} for w in widths if w >= 40
    ]
    rows += [
        base | {"width": w, "store_cache": 3, "fast_rne": 1}
        for w in widths
        if w in (1, 2, 22)
    ]
    return rows


def trial(sid, m, evict, args, rng):
    n, k, s = SHAPES[sid]
    key = f"gfx1151/{m}/{n}/{k}/{s}"
    base = QGRAPHS[key][0]
    if args.selected:
        plan = json.loads((ROOT / (args.selected + ".json")).read_text())
        tests = [
            base,
            *(c for c in plan[key] if c["kernel"] in ("epilogue", "vector_store")),
        ]
        assert len(tests) > 1 and not any(c.get("fast_rne") for c in tests)
    else:
        tests = variants(base, args)
    extras = {}
    checked = {}
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    for pitch in (k + 64, s) if s == k else (s,):
        storage = torch.full((n, pitch), float("nan"), device=x.device, dtype=x.dtype)
        w = storage[:, :k]
        w.normal_()
        graphs = [capture(x, w, spec) for spec in tests]
        errors = check(graphs, x, w)
        checked[pitch] = errors
        assert torch.isnan(storage[:, k:]).all().item(), "weight padding overwritten"
        print("checked", key, "stride", pitch, "max L2", max(errors), flush=True)
        if sid == 111 and m == 512 and pitch != s:
            # Preserve the independent random-input timing run for diagnosis
            # if the extreme-range experiment fails. Fail this job at the end.
            try:
                extras = special(graphs, x, w, base)
                if args.selected:
                    for phase in (
                        "finite",
                        "tie",
                        "unit_tie",
                        "negative_tie",
                        "special",
                    ):
                        assert not any(extras[phase]), (phase, "bit mismatch")
            except AssertionError:
                extras["invalid"] = traceback.format_exc()
                print(extras["invalid"], flush=True)
        if pitch != s:
            del graphs
    graphs.append(graphs[0])
    repeats = max(1, min(32, round(500 / timed(graphs[0][0], 2))))
    cold = [[] for _ in graphs]
    hot = [[] for _ in graphs]
    orders = []
    order = list(range(len(graphs)))
    if args.reverse:
        order.reverse()
    for i in range(-2, args.rounds):
        if i % 2:
            order.reverse()
        else:
            rng.shuffle(order)
        if i >= 0:
            orders.append(order.copy())
        for j in order:
            g = graphs[j][0]
            evict.sum()
            a = timed(g)
            g.replay()
            b = timed(g, repeats)
            if i >= 0:
                cold[j].append(a)
                hot[j].append(b)
    for j, spec in enumerate(tests + [tests[0]]):
        a, b = median(cold[j]), median(hot[j])
        print(
            key,
            j,
            spec.get("width", 0),
            spec.get("store_cache", 3),
            spec.get("fast_rne", 0),
            round(a, 3),
            round(b, 3),
            round(2 * m * n * k / a / 1e6, 3),
        )
    return {
        "key": key,
        "id": sid,
        "m": m,
        "base": base,
        "tests": tests,
        "errors": errors,
        "pitch_errors": checked,
        "extras": extras,
        "orders": orders,
        "cold": cold,
        "hot": hot,
        "repeats": repeats,
        "seed": args.seed,
        "reverse": args.reverse,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--plan", choices=("pilot", "rne"), default="pilot")
    p.add_argument("--selected", help="Use private epilogue candidates from this plan.")
    p.add_argument("--cases", nargs="+", default=["111/512", "112/512", "111/8192"])
    p.add_argument("--seed", type=int, default=698471)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    assert "/" not in args.tag and "/" not in (args.selected or "")
    assert args.rounds > 0 and args.rounds % 2 == 0
    device = torch.cuda.get_device_properties(0)
    assert device.gcnArchName.split(":")[0] == "gfx1151"
    print(device)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    invalid = []
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        (ROOT / (args.tag + ".jsonl")).open("w") as out,
    ):
        evict = torch.randn(16 * 1024 * 1024, device="cuda")
        for case in args.cases:
            sid, m = map(int, case.split("/"))
            result = trial(sid, m, evict, args, rng)
            print(json.dumps(result), file=out, flush=True)
            if "invalid" in result["extras"]:
                invalid.append(result["key"])
    assert not invalid, ("special input validation failed", invalid)


if __name__ == "__main__":
    main()
