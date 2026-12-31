"""Correlate baseline and worker-level GPU counter samples by exact route.

Counters stay outside decision timing. For vLLM LM heads, include the real
LogitsProcessor and FP32 conversion. Counters for a multi-dispatch operation
are grouped by ROCTx range, with resource maxima and summed traffic.
"""

import argparse, ctypes, json, itertools
import torch
from safetensors.torch import load_file
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import create_forward_context, override_forward_context
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

from integration import RDNAWorker, select_config, logits_fp32, logits_capped
from integration.inkling_logits import RDNAInklingLogits
from integration.smoke import dispatch_vllm, functional_linear, sink_mm
from common import RUNS, SHAPES, capture, shape
from prepare import indices
from pmc import roctx

call = {
    "vllm": dispatch_vllm,
    "functional": functional_linear,
    "mm": sink_mm,
    "logits": logits_fp32,
    "capped": logits_capped,
}


def collect(hook, idx, repeat, eviction):
    for iteration in range(repeat):
        eviction.sum()
        torch.cuda.synchronize()
        roctx.roctxProfilerResume(0)
        roctx.roctxRangePushA(f"g{idx}_{iteration}".encode())
        try:
            hook()
            torch.cuda.synchronize()
        finally:
            roctx.roctxRangePop()
            roctx.roctxProfilerPause(0)


def jobs(args, worker):
    for name, d in worker._rdna_dispatch.items():
        if name in ("gdn_pair", "qsa_pair"):
            continue  # two-output path is exercised by integration.gdn_smoke
        if args.source and name != args.source:
            continue
        for mode, table in [("graph", d.graph), ("eager", d.eager)]:
            if args.mode and mode != args.mode:
                continue
            for dims in table:
                m, n, k, s = dims
                sid = indices[n, k]
                if sid not in args.ids or m not in args.ms:
                    continue
                if sid == 4 and s == k and not args.compact:
                    continue
                if (
                    mode == "graph"
                    and SHAPES[sid]["kind"] == "head"
                    and name == "vllm"
                    and not args.include_head_graph
                ):
                    continue
                if (
                    mode == "eager"
                    and m < 16
                    and SHAPES[sid]["kind"] != "head"
                    and not args.include_small_eager
                ):
                    continue
                yield sid, s, name, mode, dims


def process(args, worker):
    evict = torch.randn(24 << 20, device="cuda")
    context = create_forward_context({}, worker.vllm_config)
    track = RUNS / (args.tag + "-index.jsonl")
    captured = RUNS / "captured"
    inputs = load_file(str(captured / "inputs.safetensors"))
    idx = 0
    with track.open("w") as out:
        for (sid, s), items in itertools.groupby(
            sorted(jobs(args, worker)), lambda r: r[:2]
        ):
            n, k = shape(sid)
            head = SHAPES[sid]["kind"] == "head"
            sig = f"{n}-{k}-{s}"
            path = captured / (sig + ".safetensors")
            torch.manual_seed(3419 + sid)
            layer = torch.nn.Module()
            w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
            if path.exists():
                w.copy_(load_file(str(path))["weight"])
            layer.weight = torch.nn.Parameter(w, requires_grad=False)
            layer.tp_size = 1
            if head and s == k:
                layer.quant_method = UnquantizedEmbeddingMethod()
            else:
                layer.quant_method = UnquantizedLinearMethod()
            if head or s != k:
                layer.quant_method.process_weights_after_loading(layer)
            assert layer.weight.stride() == (s, 1), (sig, layer.weight.stride())
            w = layer.weight
            if head:
                processor = LogitsProcessor(n)
            for _, _, name, mode, dims in items:
                m = dims[0]
                d = worker._rdna_dispatch[name]
                table = d.graph if mode == "graph" else d.eager
                spec = select_config(
                    "gfx1151", *dims, source=name, eager=mode == "eager"
                )
                graph = d.graph.pop(dims, None)
                eager = d.eager.pop(dims, None)
                chosen = graph if mode == "graph" else eager
                op, cfg = chosen
                x = torch.randn(m, k, dtype=w.dtype, device=w.device)
                real = inputs.get(f"{m}-{sig}")
                if real is not None:
                    x.copy_(real)
                weight_key = "gfx1151/" + "/".join(map(str, dims))
                use_logits = name == "vllm" and head and mode == "eager"
                if name in ("logits", "capped"):
                    fp32_heads = [
                        LogitsProcessor(n, soft_cap=30.0),
                        RDNAInklingLogits(n, soft_cap=30.0),
                    ]
                    for p in fp32_heads:
                        p.head_dtype = torch.float32
                reached = []

                def run():
                    if name in ("logits", "capped"):
                        p = fp32_heads[int(isinstance(spec_, dict))]
                        if name == "logits":
                            return LogitsProcessor.forward(
                                p, layer, x, skip_gather=True
                            )
                        return p(layer, x, skip_gather=True)
                    if use_logits:
                        return processor(layer, x).float()
                    return call[name](x, w)

                def checked(a, b, c):
                    reached.append(torch.cuda.is_current_stream_capturing())
                    return op(a, b, c)

                try:
                    for spec_ in (name, spec):
                        if isinstance(spec_, dict):
                            table[dims] = (checked, cfg)
                        if mode == "graph":
                            with override_forward_context(context):
                                g, y = capture(run)
                            replay = g.replay
                        else:
                            y = run()
                            replay = run
                        if spec_ == name:
                            stock = y.clone()
                        else:
                            assert (mode == "graph") in reached, (
                                weight_key,
                                mode,
                                reached,
                            )
                            err = (
                                y.float() - stock.float()
                            ).norm() / stock.float().norm()
                            assert float(err) < (
                                2e-5 if name in ("logits", "capped") else 0.006
                            )
                            table[dims] = chosen
                        record = dict(
                            tag=idx,
                            sid=sid,
                            route=weight_key,
                            source=name,
                            mode=mode,
                            layout="compact" if s == k else "loaded",
                            actual_weights=path.exists(),
                            actual_activation=real is not None,
                            logits_fp32=use_logits or name in ("logits", "capped"),
                            spec=spec_,
                        )
                        print(json.dumps(record), file=out, flush=True)
                        print(
                            idx,
                            weight_key,
                            name,
                            mode,
                            "stock" if spec_ == name else spec_["kernel"],
                        )
                        collect(replay, idx, args.reps, evict)
                        idx += 1
                        del y, replay
                        if mode == "graph":
                            del g
                finally:
                    if graph is not None:
                        d.graph[dims] = graph
                    if eager is not None:
                        d.eager[dims] = eager
                del x, stock
            del w, layer
    assert idx
    print(idx, "matched pairs", idx // 2)


def ints(x):
    return list(map(int, x.split(",")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--source", choices=list(call))
    p.add_argument("--ids", type=ints, default="109,4,110,24,115,112,120,126,155,128")
    p.add_argument("--ms", type=ints, default="1,2,4,8,16,64,128,512,2048")
    p.add_argument("--mode", choices=["eager", "graph"])
    p.add_argument("--reps", type=int, default=4)
    p.add_argument("--compact", action="store_true")
    p.add_argument("--include-head-graph", action="store_true")
    p.add_argument("--include-small-eager", action="store_true")
    args = p.parse_args()
    if (RUNS / "graphs_only").exists() and args.mode is None:
        args.mode = "graph"
        args.include_head_graph = True
    worker = RDNAWorker()
    worker.vllm_config = VllmConfig()
    worker.device = torch.device("cuda", 0)
    with torch.inference_mode(), set_current_vllm_config(worker.vllm_config):
        worker.init_worker_extension()
        try:
            process(args, worker)
        finally:
            worker.destroy_worker_extension()
