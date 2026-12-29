"""Compile proposed projection calls on meta tensors before timing them."""

import argparse
import hashlib
import inspect
import multiprocessing
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from common import ACT, SHAPES, append, digest, load
from confirm import decisions
from flydsl.compiler.kernel_function import CompilationContext
from inspect_presets import disassemble
from tune import best, incompatible

LAUNCHERS = {"panel", "native", "stripe", "commit", "hold", "tail", "tiles"}


def args_for(name, m):
    h, i, e, k = SHAPES[name]

    def t(*dims, dtype=torch.uint8):
        return torch.empty(dims, dtype=dtype, device="meta")

    return (
        t(m, h, dtype=torch.bfloat16),
        t(e, 2 * i, h // 2),
        t(e, h, i // 2),
        t(e, 2 * i, h // 16),
        t(e, h, i // 16),
        t(e, dtype=torch.float32),
        t(e, dtype=torch.float32),
        t(m, k, dtype=torch.float32),
        t(m, k, dtype=torch.int32),
    )


WORKLISTS = {"armed", "front"}


def collect(source, candidates, *, worklists=False):
    module = load(source)
    tasks = {}

    def encode(x):
        if isinstance(x, torch.Tensor):
            assert x.stride()[-1] == 1
            return "tensor", x.ndim, x.dtype
        return x

    for name, fn in tuple(vars(module).items()):
        if not name.startswith("_launch_") or not hasattr(fn, "func"):
            continue
        sig = inspect.signature(fn.func)

        def hook(*params, fn=fn, name=name, sig=sig, **kwargs):
            sig.bind(*params, **kwargs)
            kind = name.removeprefix("_launch_").removesuffix("_impl")
            if kind not in LAUNCHERS and not (worklists and kind in WORKLISTS):
                return
            opts = tuple(sorted((fn._effective_compile_hints() or {}).items()))
            key = (name, tuple(map(encode, params)), opts)
            tasks.setdefault(key, set()).add((model, m))

        setattr(module, name, hook)
    module.check_storage = lambda *args: None
    module.check_buffer = lambda *args: None
    count = 0
    with (
        patch("torch.cuda.current_stream", return_value=Mock()),
        patch("torch.cuda.device", return_value=nullcontext()),
        patch.object(module.fx, "Stream", return_value=None),
        patch("torch.cuda.Stream", return_value=Mock()),
    ):
        for model, m, plan in candidates:
            if incompatible(SHAPES[model], plan):
                continue
            module.moe_nvfp4(
                *args_for(model, m),
                activation=ACT.get(model, "silu"),
                config=module.Plan(*plan),
            )
            count += 1
    assert not torch.cuda.is_initialized()
    print(
        "plans", count, "kernels", len(tasks), Counter(k[0] for k in tasks), flush=True
    )
    return tasks


def start(path):
    global module
    torch.set_num_threads(1)
    module = load(path)


def build(task):
    name, args, hints = task

    def decode(x):
        if isinstance(x, tuple) and x and x[0] == "tensor":
            return torch.empty((8,) * x[1], dtype=x[2], device="cpu")
        return x

    params = [decode(x) for x in args]
    params[-1] = module.fx.Stream()
    fn = getattr(module, name)
    fn._mem_cache.clear()
    with CompilationContext.compile_hints(dict(hints)) if hints else nullcontext():
        fn._compile_only(*params)
    assert not torch.cuda.is_initialized()
    (entry,) = fn._mem_cache.values()
    text = entry._ir_text
    meta = {
        k: int(v)
        for k, v in re.findall(r"([a-z_]+) = (\d+) : i64", text.split('bin = "', 1)[0])
    }
    asm = disassemble(text)
    code = "\n".join(
        l.split("//", 1)[0].strip() for l in asm.splitlines() if l.startswith("\t")
    )
    info = {
        "instruction_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "vgpr": meta["vgpr_count"],
        "spill": meta["vgpr_spill_count"] + meta["sgpr_spill_count"],
        "scratch": meta["private_segment_fixed_size"],
        "lds": meta["group_segment_fixed_size"],
        "wmma": code.count("v_wmma_f32_16x16x16_fp8_fp8"),
        "dot4": code.count("v_dot4_f32_fp8_fp8"),
        "vopd": code.count("v_dual_fmac_f32"),
        "fma": len(re.findall(r"v_fmac?_f32", code)),
        "perm": code.count("v_perm_b32"),
    }
    if name == "_launch_commit_impl" and params[-2][0][6] >> 162 & 7:
        from barrier_paths import audit, evidence

        info["control_flow"] = evidence(asm)
        info["barriers"] = audit(info["control_flow"])
    if name in ("_launch_armed_impl", "_launch_front_impl"):
        del info["wmma"], info["dot4"]
    else:
        assert info["wmma"] + info["dot4"]
    return info


def proposals(sweep, base, ms, models, trials=None):
    table = decisions(base)
    ranked = [best([path]) for path in trials or ()]
    for model in models:
        for m in ms:
            yield from (
                (model, m, plan) for plan in sweep.options(table, model, m, *ranked)
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "sweep", "base", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--ms", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    p.add_argument("--models", choices=SHAPES, nargs="+", default=list(SHAPES))
    p.add_argument(
        "--trials", type=Path, nargs="+", help="Prior timing screens ranked per case"
    )
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    assert not args.out.exists()
    sweep = load(args.sweep)
    if hasattr(sweep, "validate"):
        sweep.validate()
    jobs = collect(
        args.source,
        proposals(sweep, args.base, args.ms, args.models, args.trials),
        worklists=getattr(sweep, "CHECK_WORKLISTS", False),
    )
    append(
        args.out,
        {
            "driver": digest(__file__),
            "source": digest(args.source),
            "sweep": digest(args.sweep),
            "base": digest(args.base),
            "trials": [digest(path) for path in args.trials or ()],
            "models": args.models,
            "ms": args.ms,
            "kernels": len(jobs),
        },
    )
    spills = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("fork"),
        initializer=start,
        initargs=[args.source],
    ) as pool:
        for j, (task, info) in enumerate(zip(jobs, pool.map(build, jobs), strict=True)):
            name, inputs, hints = task
            if name in ("_launch_armed_impl", "_launch_front_impl"):
                # The format and dimensions are constexpr arguments. One
                # worklist can serve several compatible GEMM candidates.
                tile = (
                    inputs[-14:-1] if name == "_launch_armed_impl" else inputs[-11:-1]
                )
                gate = None
            else:
                tile = inputs[-2]
                assert isinstance(tile, tuple)
                tag = inputs[-3]
                gate = tag[0] != "down" if isinstance(tag, tuple) else bool(tag)
            append(
                args.out,
                {
                    "kind": name,
                    "cases": sorted(jobs[task]),
                    "gate": gate,
                    "tile": tile,
                    "hints": hints,
                    **info,
                },
            )
            spills += bool(info["scratch"] or info["spill"])
            if j % 100 == 0:
                print(j, spills, flush=True)
    print("ok", len(jobs), spills, flush=True)


if __name__ == "__main__":
    main()
