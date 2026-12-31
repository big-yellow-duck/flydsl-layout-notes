"""Replay complete rank-local Inkling 2 heads with FP32 outputs and a soft cap.

No TP gather is measured. Alternate the orders of *four independent captures*
over the same input, with identical cache displacement and reuse workloads.
"""

import argparse
import ctypes
from itertools import permutations
import json
import math
from pathlib import Path
import random
from statistics import median

import torch
from vllm.config import VllmConfig, set_current_vllm_config
import integration
from lab1151.graph_events import sample, CLOCK
from .bench import prepare
from .cap_bench import Unfused, bind
from .graph_plan import fingerprint, keys
from .ops import resolve as plain
from .softcap import resolve as cap
from .search import SIZES, ROWS

LABELS = ("stock", "repeat", "plain", "cap")


def capture(fn):
    fn()
    fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        y = fn()
    g.replay()
    return g, y


def relative(a, b):
    value = float((a - b).norm() / a.norm().clamp_min(1e-20))
    assert math.isfinite(value)
    return value


def checks(work, x, w, spec):
    # Compare under changed inputs. The epilogue check keeps summation
    # order constant, even when the capped nominee uses a different tile.
    m, k = x.shape
    n = len(w)
    uncapped = {k: v for k, v in spec.items() if k != "fast_cap"}
    uncapped["kernel"] = uncapped["kernel"].replace("capped_", "head_")
    op, c = plain(uncapped)
    peak = stress = 0.0
    stress_ties = 0
    for scale in (0.01, 30.0, 300.0, 1.0):
        x.normal_(std=scale)
        if scale == 1:
            for g, v in work:
                v.fill_(float("nan"))
                g.replay()
        else:
            work[3][0].replay()
        unc = op(x, w, c).div_(30.0).tanh_().mul_(30.0)
        fused = work[3][1]
        delta = float((fused - unc).abs().max())
        assert math.isfinite(delta) and delta < 1e-4, (scale, delta)
        peak = max(peak, delta)
        stress = max(stress, relative(unc, fused))
        stress_ties += int((unc.argmax(1) != fused.argmax(1)).sum())
        del unc, fused
    idx = torch.linspace(0, n - 1, 128, device=x.device).long()
    ref = (x.float() @ w.index_select(0, idx).float().T).div_(30.0).tanh_().mul_(30.0)
    stock = work[0][1]
    assert torch.equal(stock, work[1][1])
    errors = []
    for _, out in work:
        assert (
            out.shape == (m, n) and out.dtype == torch.float32 and out.is_contiguous()
        )
        s = relative(stock, out)
        f = relative(ref, out.index_select(1, idx))
        assert max(s, f) < 2.0e-5, (s, f)
        errors.append([s, f, int((stock.argmax(1) != out.argmax(1)).sum())])
    return dict(
        errors=errors,
        epilogue_abs=peak,
        epilogue_rel=stress,
        epilogue_argmax=stress_ties,
    )


def measure(work, evict, seed):
    order = list(permutations(range(4)))
    random.Random(seed).shuffle(order)
    read = [[] for _ in work]
    warm = [[] for _ in work]
    for step in range(-2, len(order)):
        for i in order[step]:
            g, _ = work[i]
            evict.sum()
            cold = sample(g, 1)
            g.replay()
            hot = sample(g, 1)
            if step >= 0:
                read[i].append(cold)
                warm[i].append(hot)
    return dict(read=read, warm=warm, order=order)


def profile(work, idx):
    lib = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
    torch.cuda.synchronize()
    lib.roctxProfilerResume(0)
    for i, (g, y) in enumerate(work):
        if i == 1:
            continue
        for j in range(5):
            lib.roctxRangePushA(f"inkgraph_{idx}_{LABELS[i]}_{j}".encode())
            g.replay()
            torch.cuda.synchronize()
            lib.roctxRangePop()
    lib.roctxProfilerPause(0)
    return {}


def compare(key, choices, processors, controls, evict, args, idx):
    arch, *nums = key.split("/")
    m, n, k, s = dims = tuple(map(int, nums))
    head, stock, unfused, trial = processors
    assert s == k and head.weight.stride() == (k, 1)
    x = torch.randn(m, k, dtype=head.weight.dtype, device=head.weight.device)
    logits, capped = controls
    for op, resolver, mode in ((logits, plain, "plain"), (capped, cap, "cap")):
        op.graph = {dims: resolver(choices[mode])}
        op.ready.clear()
        op.captured.clear()
    integration._logits_shapes.clear()
    integration._logits_shapes.add(dims)
    integration._capped_shapes.clear()
    integration._capped_shapes.add(dims)
    work = []
    for proc in (stock, stock, unfused, trial):
        work.append(capture(lambda proc=proc: proc(head, x, skip_gather=True)))
    for op in controls:
        assert op.ready == op.captured == {dims} and not op.cold_misses, (
            op.ready,
            op.captured,
            op.cold_misses,
        )
    diagnostics = checks(work, x, head.weight, choices["cap"])
    times = (
        profile(work, idx)
        if args.profile
        else measure(work, evict, args.seed + idx * 53)
    )
    return dict(key=key, idx=idx, config=choices, **diagnostics, **times)


def main(args):
    device = torch.cuda.get_device_properties(0)
    arch = device.gcnArchName.split(":")[0]
    plan = json.loads(args.plan.read_bytes())
    ids = keys(arch)
    assert set(plan) == set(ids)
    sig = fingerprint(args.plan)
    positions = {k: i for i, k in enumerate(sorted(plan))}
    metadata = dict(
        arch=arch,
        clock=CLOCK,
        source_sha=sig,
        seed=args.seed,
        profile=args.profile,
        gpu=args.gpu,
        device=device.name,
        reverse=args.reverse,
        torch=torch.__version__,
    )
    completed = set()
    if args.out.exists():
        assert not args.profile
        for row in map(json.loads, args.out.read_text().splitlines()):
            assert all(row[k] == v for k, v in metadata.items())
            assert row["config"] == plan[row["key"]] and row["key"] not in completed
            completed.add(row["key"])
    evict = torch.randn(64 << 20, device="cuda")
    lib1, logits = bind("logits", integration._fp32_mm)
    lib2, capped = bind("capped", integration._plain_capped)
    with args.out.open("a") as out:
        for sid, (n, k) in sorted(SIZES.items(), reverse=args.reverse):
            if sid not in args.ids:
                continue
            head, stock, trial = prepare(sid, args.seed)
            head.tp_size = 2 if n == 100512 else 1
            unfused = Unfused(n, soft_cap=30.0)
            unfused.head_dtype = torch.float32
            for m in sorted(args.ms, reverse=args.reverse):
                key = f"{arch}/{m}/{n}/{k}/{k}"
                if key in completed:
                    continue
                torch.manual_seed(args.seed + sid * 1000 + m)
                row = compare(
                    key,
                    plan[key],
                    (head, stock, unfused, trial),
                    (logits, capped),
                    evict,
                    args,
                    positions[key],
                )
                print(
                    json.dumps(dict(**row, **metadata), allow_nan=False),
                    file=out,
                    flush=True,
                )
                print(
                    sid,
                    m,
                    row["errors"][3],
                    *[round(median(v), 2) for v in row.get("read", [])],
                    flush=True,
                )
            del head
    del lib1, lib2


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--ids", nargs="+", type=int, choices=SIZES, default=tuple(SIZES))
    p.add_argument("--ms", nargs="+", type=int, choices=ROWS, default=ROWS)
    torch.set_num_threads(1)
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        main(p.parse_args())
