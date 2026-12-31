"""Time direct non-captured vLLM projections including dispatcher overhead.

For vLLM both controls and the candidate go through the registered operator.
For direct calls the stock path bypasses the custom operator entirely.
For worker prefill, a graph win alone is insufficient for an eager route.
"""

import argparse, itertools, time, json
import torch
import integration
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from integration import Dispatcher, _override
from integration.bench_heads import result, ORDERS
from common import ROOT, RUNS, SHAPES, shape, layer
from rdna_linear.ops import resolve


def run(args):
    plan = json.loads((ROOT / args.plan).read_text())
    ids = {shape(i): i for i in range(len(SHAPES))}
    path = RUNS / (args.tag + ".jsonl")
    cases = []
    if path.exists():
        done = {r["key"] for r in map(json.loads, path.read_text().splitlines())}
    else:
        done = set()
    for key, spec in plan.items():
        if not key.startswith("gfx1151/"):
            continue
        m, n, k, s = map(int, key.split("/")[1:])
        sid = ids[n, k]
        if key in done or m < args.min_m:
            continue
        if SHAPES[sid]["kind"] == "head" and (args.caller == "vllm" or m > 512):
            continue
        if args.ids and sid not in args.ids:
            continue
        if isinstance(spec, list):
            spec = spec[0]
        cases.append((sid, s, m, n, k, key, spec))
    source = {"torch": "functional", "mm": "mm", "vllm": "vllm"}[args.caller]
    control = {
        "vllm": rocm_unquantized_gemm_impl,
        "torch": torch.nn.functional.linear,
        "mm": integration._mm,
    }[args.caller]
    current = control

    def multiplex(x, w, bias=None):
        return current(x, w, bias)

    if source == "vllm":
        lib = _override(multiplex)
    else:
        lib = integration._direct_override(multiplex, source)
        integration._direct_ops[source] = getattr(
            torch.ops.rdna_flydsl_bf16, source + "_linear"
        )
    assert lib is not None
    evict = torch.randn(24 << 20, device="cuda")
    with path.open("a") as out:
        for (sid, s), tasks in itertools.groupby(
            sorted(cases, reverse=args.reverse), lambda r: r[:2]
        ):
            torch.manual_seed(args.seed + sid)
            w = layer(sid, "loaded" if s != shape(sid)[1] else "compact")
            assert w.stride(0) == s
            for _, _, m, n, k, key, spec in tasks:
                torch.manual_seed(args.seed + sid * 10000 + m)
                x = torch.randn(m, k, device=w.device, dtype=w.dtype)
                fn, cfg = resolve(spec)
                dims = (m, n, k, s)
                called = []

                def checked(x, w, cfg):
                    called.append(True)
                    return fn(x, w, cfg)

                trial = Dispatcher(
                    x.device,
                    control,
                    {},
                    {dims: (checked, cfg)},
                    capturing=torch.cuda.is_current_stream_capturing,
                    in_forward=lambda: True,
                )

                def invoke():
                    if source != "vllm":
                        if current is control:
                            return control(x, w)
                        if source == "functional":
                            return integration.functional_linear(x, w)
                        return integration.sink_mm(x, w)
                    return torch.ops.vllm.rocm_unquantized_gemm(x, w, None)

                current = control
                a = invoke()
                current = trial
                b = invoke()
                assert called
                trial.eager[dims] = (fn, cfg)
                err = float((b.float() - a.float()).norm() / a.float().norm())
                assert err < 0.006
                cols = torch.linspace(0, n - 1, min(n, 128), device=x.device).long()
                ref = x.float() @ w.index_select(0, cols).float().T
                fp32 = float(
                    (b.index_select(1, cols).float() - ref).norm() / ref.norm()
                )
                assert fp32 < 0.003
                del a, b

                def once():
                    torch.cuda.synchronize()
                    t = time.perf_counter_ns()
                    y = invoke()
                    torch.cuda.synchronize()
                    us = (time.perf_counter_ns() - t) / 1000
                    del y
                    return us

                cold = [[], [], []]
                warm = [[], [], []]
                rounds = args.rounds
                if args.adaptive and m * n * k > 80_000_000_000:
                    rounds = min(rounds, 12)
                for r in range(-3, rounds):
                    x.normal_()
                    for index in ORDERS[r % 6]:
                        current = trial if index == 2 else control
                        evict.sum()
                        t0 = once()
                        t1 = once()
                        if r >= 0:
                            cold[index].append(t0)
                            warm[index].append(t1)
                summary = result(cold, warm)
                candidate = all(q["pass"] for q in summary.values())
                print(
                    key,
                    round(summary["evicted"]["min_saved_pct"], 2),
                    round(summary["repeated"]["min_saved_pct"], 2),
                    candidate,
                )
                print(
                    json.dumps(
                        dict(
                            key=key,
                            id=sid,
                            spec=spec,
                            seed=args.seed,
                            rounds=rounds,
                            cold=cold,
                            warm=warm,
                            summary=summary,
                            candidate=candidate,
                            relative_l2=err,
                            sample_l2_fp32=fp32,
                            caller=args.caller,
                            eviction="read",
                        ),
                        allow_nan=False,
                    ),
                    file=out,
                    flush=True,
                )
            del w
    integration._direct_ops.pop(source, None)
    del lib


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("plan")
    p.add_argument("--seed", type=int, default=937912)
    p.add_argument("--caller", choices=("vllm", "torch", "mm"), default="vllm")
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--min-m", type=int, default=16)
    p.add_argument("--ids", type=lambda s: list(map(int, s.split(","))))
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--adaptive", action="store_true")
    args = p.parse_args()
    assert args.rounds % 6 == 0
    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        run(args)
