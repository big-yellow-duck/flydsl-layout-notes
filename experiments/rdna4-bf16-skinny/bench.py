import csv
import json
import os
import statistics as st
import time
from dataclasses import asdict
from pathlib import Path

import torch
from configs import current
from kernel import matmul_bf16
from safetensors import safe_open
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

gpu = int(os.environ["ROCR_VISIBLE_DEVICES"])
if gpu not in (0, 1):
    raise ValueError("Run one process per card with ROCR_VISIBLE_DEVICES=0 or 1")
root = Path(__file__).parent
with (root / "shapes.csv").open() as catalog:
    shapes = [(int(r["id"]), int(r["n"]), int(r["k"])) for r in csv.DictReader(catalog)]
grid = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        y = fn()
    g.replay()
    torch.cuda.synchronize()
    return g, y


def measure(pairs, rounds=12):
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    def sample(g, reps):
        start.record()
        for _ in range(reps):
            g.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / reps

    names = list(pairs)
    repeats = {
        name: max(1, min(100, round((3000 if rounds >= 24 else 1000) / sample(g, 1))))
        for name, (g, y) in pairs.items()
    }
    t = {name: [] for name in names}
    for i in range(rounds + 2):
        for name in names:
            us = sample(pairs[name][0], repeats[name])
            if i >= 2:
                t[name].append(us)
        names = names[1:] + names[:1]
        if rounds >= 24 and len(names) > 2 and (i + 1) % len(names) == 0:
            names.reverse()
    return t


def setup(sid, n, k):
    if sid in (0, 1):
        with safe_open(
            os.environ.get("QWEN3_HEAD", "/model/model-00004-of-00004.safetensors"),
            framework="pt",
            device="cpu",
        ) as f:
            w = f.get_tensor("lm_head.weight")[:n].cuda()
    else:
        w = torch.randn(
            n,
            k,
            dtype=torch.bfloat16,
            device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(9013 + sid),
        )
    l = torch.nn.Module()
    l.weight = torch.nn.Parameter(w, requires_grad=False)
    method = UnquantizedLinearMethod()
    method.process_weights_after_loading(l)
    return w, lambda x: method.apply(l, x)


def run(sid, m, w, fn, cfgs, rounds):
    n, k = w.shape
    x = torch.randn(
        m,
        k,
        dtype=w.dtype,
        device=w.device,
        generator=torch.Generator(device="cuda").manual_seed(
            (12000 if rounds >= 24 else 512) + m
        ),
    )
    graphs = {"vllm": capture(lambda: fn(x))}
    for name, c in cfgs.items():
        graphs[name] = capture(lambda c=c: matmul_bf16(x, w, c))
    # Compare all outputs with vLLM in bounded chunks. Check FP32 on
    # distributed columns, including the ends of each slab and tail.
    cols = torch.linspace(0, n - 1, steps=min(64, n), device="cuda").long()
    ref = x.float() @ w.index_select(0, cols).float().T
    errs = {}
    for name, (g, y) in graphs.items():
        assert y.shape == (m, n) and y.dtype == w.dtype and y.is_contiguous()
        if name != "vllm":
            y.fill_(float("nan"))
            g.replay()
        test = y.index_select(1, cols).float()
        err = float((ref - test).norm() / ref.norm())
        assert err < 0.003, (sid, m, name, err)
        if name != "vllm":
            a = graphs["vllm"][1]
            worst = torch.zeros((), device="cuda")
            for start in range(0, m, 256):
                u = a[start : start + 256].float()
                v = y[start : start + 256].float()
                worst = torch.maximum(worst, (u - v).norm() / u.norm())
            assert float(worst) < 0.006, (sid, m, name, worst)
            errs[name + "_vs_vllm"] = float(worst)
        errs[name] = err
    t = measure(graphs, rounds)
    return {
        "gpu": gpu,
        "id": sid,
        "m": m,
        "n": n,
        "k": k,
        "config": {name: asdict(c) for name, c in cfgs.items()},
        "errors": errs,
        "times": t,
    }


def execute(tag, subset, configs, rounds):
    path = Path(f"{tag}-{gpu}.jsonl")
    done = (
        {(r["id"], r["m"]) for r in map(json.loads, path.read_text().splitlines())}
        if path.exists()
        else set()
    )
    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        for sid, n, k in subset:
            tasks = [(m, configs(sid, m, n, k)) for m in grid if (sid, m) not in done]
            if not any(c for m, c in tasks):
                continue
            print("shape", sid, n, k, time.strftime("%T"), flush=True)
            w, fn = setup(sid, n, k)
            for m, cs in tasks:
                if not cs:
                    continue
                result = run(sid, m, w, fn, cs, rounds)
                print(
                    sid,
                    m,
                    [round(st.median(t), 2) for t in result["times"].values()],
                    flush=True,
                )
                with path.open("a") as f:
                    print(
                        json.dumps(result, separators=(",", ":"), allow_nan=False),
                        file=f,
                    )
            del w, fn


if __name__ == "__main__":
    execute(
        "base", shapes[gpu::2], lambda sid, m, n, k: {"current": current(m, n, k)}, 12
    )
