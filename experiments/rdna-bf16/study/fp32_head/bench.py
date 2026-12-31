"""Time actual eager Inkling 2 rank-local FP32 logits, including softcap.

Use python -m fp32_head.bench screen SCREEN.jsonl, freeze with
python -m fp32_head.search PLAN.json SCREEN.jsonl, then use
python -m fp32_head.bench confirm EVIDENCE.jsonl --plan PLAN.json on both cards.
"""

import argparse, hashlib, json, time, random, statistics, ctypes
from importlib.metadata import version
from pathlib import Path
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
import integration
from integration.bench_heads import ORDERS, result
from integration.inkling_logits import RDNAInklingLogits
from .ops import resolve
from .search import search, ROWS, SIZES


def sample(call):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    out = call()
    torch.cuda.synchronize()
    elapsed = time.perf_counter_ns() - start
    del out
    return elapsed / 1000


def prepare(sid, seed):
    n, k = SIZES[sid]
    torch.manual_seed(seed + sid)
    head = torch.nn.Module()
    head.weight = torch.nn.Parameter(
        torch.empty(n, k, device="cuda", dtype=torch.bfloat16).normal_(std=k**-0.5),
        requires_grad=False,
    )
    head.tp_size = 1
    head.quant_method = UnquantizedEmbeddingMethod()
    head.quant_method.process_weights_after_loading(head)
    assert head.weight.stride() == (k, 1)
    stock = LogitsProcessor(n, soft_cap=30.0)
    trial = RDNAInklingLogits(n, soft_cap=30.0)
    assert type(trial) == RDNAInklingLogits
    for p in (stock, trial):
        p.head_dtype = torch.float32
    return head, stock, trial


def numeric(x, w, a, b):
    m, k = x.shape
    n = len(w)
    assert b.dtype == a.dtype == torch.float32 and b.shape == a.shape == (m, n)
    i = torch.linspace(0, n - 1, 128, device=x.device).long()
    ref = x.float() @ w.index_select(0, i).float().T
    fp32 = float((b.index_select(1, i) - ref).norm() / ref.norm())
    rel = float((a - b).norm() / a.norm())
    assert rel < 2e-5 and fp32 < 2e-5, (rel, fp32)
    return dict(
        relative_l2=rel,
        sample_l2_fp32=fp32,
        changed_argmax_rows=int((a.argmax(1) != b.argmax(1)).sum()),
    )


def screen(x, w, specs, rounds, seed):
    ref = integration._fp32_mm(x, w)
    calls = [lambda: integration._fp32_mm(x, w)]
    opts = [dict(spec="stock", times=[])]
    for spec in specs:
        op, cfg = resolve(spec)

        def call(op=op, cfg=cfg):
            return op(x, w, cfg)

        errs = numeric(x, w, ref, call())
        calls.append(call)
        opts.append(dict(spec=spec, times=[], **errs))
    del ref
    order = list(range(len(opts)))
    rng = random.Random(seed)
    for ri in range(-1, rounds):
        rng.shuffle(order)
        for idx in order:
            t = sample(calls[idx])
            if ri >= 0:
                opts[idx]["times"].append(t)
    for row in opts:
        row["us"] = statistics.median(row["times"])
    best = min(opts[1:], key=lambda o: o["us"])
    return dict(
        options=opts, stock_us=opts[0]["us"], candidate_us=best["us"], spec=best["spec"]
    )


def profile(label, hook, rounds, evict):
    marker = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
    for r in range(rounds):
        evict.sum()
        torch.cuda.synchronize()
        marker.roctxProfilerResume(0)
        marker.roctxRangePushA(f"{label}_{r}".encode())
        try:
            y = hook()
            torch.cuda.synchronize()
            del y
        finally:
            marker.roctxRangePop()
            marker.roctxProfilerPause(0)


def confirm(x, head, stock, trial, spec, dispatch, evict, args, key):
    n, k = head.weight.shape
    m = len(x)
    dims = (m, n, k, k)
    fn, cfg = resolve(spec)
    called = []

    def check(a, b, c):
        called.append(True)
        return fn(a, b, c)

    dispatch.eager.clear()
    dispatch.eager[dims] = (check, cfg)
    a = stock._apply_head(head, x, None)
    b = trial._apply_head(head, x, None)
    assert called and torch.equal(a, integration._fp32_mm(x, head.weight)), (
        "Head did not reach the correct FP32 path"
    )
    errors = numeric(x, head.weight, a, b)
    del a, b
    dispatch.eager[dims] = (fn, cfg)

    def base():
        return stock(head, x, skip_gather=True)

    def candidate():
        return trial(head, x, skip_gather=True)

    a, b = base(), candidate()
    assert a.dtype == b.dtype == torch.float32
    softcap_l2 = float((a - b).norm() / a.norm())
    assert softcap_l2 < 2e-5
    del a, b
    if args.stage == "profile":
        code = key.replace("/", "_")
        profile(code + "_stock", base, args.rounds, evict)
        profile(code + "_fly", candidate, args.rounds, evict)
        return dict(spec=spec, softcap_l2=softcap_l2, **errors)
    cold = [[], [], []]
    warm = [[], [], []]
    for r in range(-3, args.rounds):
        x.normal_()
        for idx in ORDERS[r % len(ORDERS)]:
            op = candidate if idx == 2 else base
            evict.sum()
            first = sample(op)
            hot = sample(op)
            if r >= 0:
                cold[idx].append(first)
                warm[idx].append(hot)
    summary = result(cold, warm)
    return dict(
        spec=spec,
        stock_us=summary["evicted"]["base_us"],
        candidate_us=summary["evicted"]["fly_us"],
        cold=cold,
        warm=warm,
        softcap_l2=softcap_l2,
        summary=summary,
        passed=all(q["pass"] for q in summary.values())
        and not errors["changed_argmax_rows"],
        **errors,
    )


def run(args):
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    arch = props.gcnArchName.split(":")[0]
    assert arch in ("gfx1100", "gfx1151", "gfx1201")
    if args.stage != "screen":
        assert args.plan is not None
    plan = json.loads(args.plan.read_text()) if args.plan else None
    metadata = dict(
        arch=arch,
        stage=args.stage,
        rounds=args.rounds,
        seed=args.seed,
        reverse=args.reverse,
        torch_version=torch.__version__,
        vllm_version=version("vllm"),
        flydsl=version("flydsl"),
        device=str(props),
        plan_sha=hashlib.sha256(args.plan.read_bytes()).hexdigest()
        if args.plan
        else None,
    )
    print(metadata, flush=True)
    done = set()
    if args.out.exists():
        for r in map(json.loads, args.out.read_text().splitlines()):
            assert all(r[k] == v for k, v in metadata.items())
            done.add(r["key"])
    evict = torch.randn(64 << 20, device=device)
    dispatch = integration.Dispatcher(
        device,
        integration._fp32_mm,
        {},
        {},
        capturing=torch.cuda.is_current_stream_capturing,
        in_forward=lambda: True,
    )
    lib = integration._direct_override(dispatch, "logits")
    assert lib is not None
    integration._direct_ops["logits"] = torch.ops.rdna_flydsl_bf16.logits_linear
    try:
        with args.out.open("a") as out:
            for j, sid in enumerate(sorted(args.ids, reverse=args.reverse)):
                n, k = SIZES[sid]
                if sid % args.parts != args.part:
                    continue
                head, stock, trial = prepare(sid, args.seed)
                for m in sorted(args.ms, reverse=args.reverse):
                    key = f"{arch}/{m}/{n}/{k}/{k}"
                    if key in done or plan is not None and key not in plan:
                        continue
                    seed = args.seed + 10000 * sid + m
                    torch.manual_seed(seed)
                    x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
                    if args.stage == "screen":
                        specs = list(search(arch, m, n, k))
                        row = screen(x, head.weight, specs, args.rounds, seed)
                    else:
                        row = confirm(
                            x, head, stock, trial, plan[key], dispatch, evict, args, key
                        )
                    raw = dict(
                        id=sid, key=key, m=m, n=n, k=k, stride=k, **metadata, **row
                    )
                    print(json.dumps(raw, allow_nan=False), file=out, flush=True)
                    print(
                        time.strftime("%T"),
                        key,
                        row["spec"]["kernel"],
                        round(row.get("stock_us", 0), 3),
                        round(row.get("candidate_us", 0), 3),
                        row.get("passed"),
                        flush=True,
                    )
                del head
    finally:
        integration._direct_ops.pop("logits", None)
        del lib


def integers(value):
    return [int(x) for x in value.split(",")]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("screen", "confirm", "profile"))
    p.add_argument("out", type=Path)
    p.add_argument("--ids", type=integers, default=list(SIZES))
    p.add_argument("--ms", type=integers, default=ROWS)
    p.add_argument("--seed", type=int, default=913903)
    p.add_argument("--rounds", type=int)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--plan", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.rounds is None:
        a.rounds = 24 if a.stage == "confirm" else 5
    assert a.rounds > 0 and (a.stage != "confirm" or not a.rounds % 6)
    assert a.parts > 0 and 0 <= a.part < a.parts and set(a.ms) <= set(ROWS)
    torch.set_float32_matmul_precision("highest")
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(a)
