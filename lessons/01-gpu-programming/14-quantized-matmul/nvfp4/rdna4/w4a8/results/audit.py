"""Warm the vLLM FlyDSL cache and audit the compiler's final ISA for each tile."""

import argparse
import contextlib
import io
import json
import os
import re
from dataclasses import asdict
from pathlib import Path

from catalog import PROJECTIONS, TOKENS


def metadata(dump, opcode):
    asm = "\n".join(p.read_text() for p in dump.rglob("*final_isa.s"))
    assert opcode in asm
    meta = {}
    for name in (
        "vgpr_count",
        "sgpr_count",
        "vgpr_spill_count",
        "sgpr_spill_count",
        "private_segment_fixed_size",
        "group_segment_fixed_size",
    ):
        (value,) = re.findall(r"\." + name + r":\s+(\d+)", asm)
        meta[name] = int(value)
    meta["scratch_ops"] = len(re.findall(r"\bscratch_(?:load|store)", asm))
    return meta


def audit_activation(folder, dump):
    import torch
    from vllm import _custom_ops as ops
    from vllm.model_executor.kernels.linear.nvfp4.rdna4 import config
    from vllm.model_executor.kernels.linear.nvfp4.rdna4.activation import (
        quantize_or_dot,
    )

    seen = set()
    torch.manual_seed(33)
    with torch.inference_mode(), (folder / "activation.jsonl").open("w") as f:
        for n, k in PROJECTIONS:
            for m in TOKENS:
                width, columns = config.select_activation(m, n, k)
                streaming = hasattr(
                    config, "stream_activation"
                ) and config.stream_activation(m, n, k)
                count = 0
                if not columns and hasattr(config, "activation_counter_count"):
                    count = config.activation_counter_count(
                        config.select_schedule(m, n, k), m, n, k, width
                    )
                paired = hasattr(config, "pair_partials") and config.pair_partials(
                    m, columns
                )
                small_rows = (
                    config.small_wmma_rows(m, n, k)
                    if hasattr(config, "small_wmma_rows")
                    else 0
                )
                key = (
                    n if columns else 0,
                    k,
                    width,
                    columns,
                    streaming,
                    bool(count),
                    paired,
                    small_rows,
                )
                if key in seen:
                    continue
                seen.add(key)
                for old in dump.rglob("*final_isa.s"):
                    old.unlink()
                rows = m if columns or streaming or count else 256
                x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
                x[:1].zero_()
                x[1:3].mul_(1e-5)
                x[3:6].mul_(1024)
                panels = ((n + 63) // 64, k // 64, 64)
                w = torch.randint(256, (*panels, 32), device="cuda", dtype=torch.uint8)
                s = torch.randint(64, (*panels, 4), device="cuda", dtype=torch.uint8)
                factor = torch.ones(1, device="cuda")
                y = x.new_empty((rows, n))
                with contextlib.redirect_stdout(io.StringIO()):
                    if count:
                        counters = torch.full(
                            (count,), -1, device="cuda", dtype=torch.int32
                        )
                        res = quantize_or_dot(
                            x, w, s, factor, y, width, columns, counters
                        )
                        assert not torch.count_nonzero(counters)
                    else:
                        res = quantize_or_dot(x, w, s, factor, y, width, columns)
                torch.cuda.synchronize()
                if columns:
                    assert res is None and torch.isfinite(y).all()
                else:
                    a, t = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
                    assert torch.equal(res[0].view(torch.uint8), a.view(torch.uint8))
                    assert torch.equal(res[1], t.flatten())
                meta = metadata(
                    dump,
                    "v_wmma_f32_16x16x16_fp8_fp8"
                    if columns >= 16 and width > 16
                    else "v_dot4_f32_fp8_fp8"
                    if columns
                    else "v_cvt_pk_fp8_f32",
                )
                print(
                    json.dumps(
                        dict(
                            n=key[0],
                            k=k,
                            width=width,
                            columns=columns,
                            stream_input=streaming,
                            clears=bool(count),
                            paired=paired,
                            small_rows=small_rows,
                            **meta,
                        )
                    ),
                    file=f,
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    parser.add_argument("--activation", action="store_true")
    parser.add_argument(
        "--midrows",
        action="store_true",
        help="Audit M=48 and 64 on wide and boundary projections",
    )
    parser.add_argument(
        "--hints", action="store_true", help="Audit all changed split-K read hints"
    )
    parser.add_argument(
        "--medium",
        action="store_true",
        help="Audit the medium-batch selector against the previous package",
    )
    args = parser.parse_args()
    dump = args.folder / ("activation-isa" if args.activation else f"isa-{args.index}")
    dump.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        FLYDSL_DUMP_IR="1",
        FLYDSL_DEBUG_DUMP_ASM="1",
        FLYDSL_DUMP_DIR=str(dump.resolve()),
    )
    if args.activation:
        return audit_activation(args.folder, dump)

    import torch
    from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import select_schedule
    from vllm.model_executor.kernels.linear.nvfp4.rdna4.wmma import packed_wmma

    if args.medium:
        from previous.config import select_schedule as control
        from repeat_medium import EXTRA, WIDE

        projections = WIDE + EXTRA
        sizes = (96, 128)
    elif args.hints:
        from previous.config import select_schedule as control

        projections = [
            (n, k)
            for n in range(2112, 5121, 64)
            for k in range(6144, 32769, 1024)
            if any(
                select_schedule(m, n, k).right_cache_modifier
                != control(m, n, k).right_cache_modifier
                for m in (48, 64)
            )
        ]
        sizes = (48, 64)
    elif args.midrows:
        from repeat_midrows import EXTRA, WIDE

        projections = WIDE + EXTRA
        sizes = (48, 64)
    else:
        projections = list(PROJECTIONS)
        sizes = TOKENS

    with (
        torch.inference_mode(),
        (args.folder / f"audit-{args.index}.jsonl").open("w") as f,
    ):
        for n, k in projections[args.index :: args.total]:
            panels = ((n + 63) // 64, (k + 63) // 64, 64)
            wt = torch.zeros((*panels, 32), dtype=torch.uint8, device="cuda")
            sc = torch.zeros((*panels, 4), dtype=torch.uint8, device="cuda")
            a = torch.zeros((1, k), device="cuda", dtype=torch.float8_e4m3fn)
            s = torch.ones(1, device="cuda")
            out = torch.empty(1, n, dtype=torch.bfloat16, device="cuda")
            seen = set()
            for m in sizes:
                cfg = select_schedule(m, n, k)
                if args.medium and asdict(cfg) == asdict(control(m, n, k)):
                    continue
                if (
                    args.hints
                    and cfg.right_cache_modifier
                    == control(m, n, k).right_cache_modifier
                ):
                    continue
                if cfg in seen:
                    continue
                seen.add(cfg)
                for old in dump.rglob("*final_isa.s"):
                    old.unlink()
                with contextlib.redirect_stdout(io.StringIO()):
                    packed_wmma(a, wt, sc, s, s, out, cfg)
                torch.cuda.synchronize()
                meta = metadata(dump, "v_wmma_f32_16x16x16_fp8_fp8")
                if args.hints:
                    asm = "\n".join(p.read_text() for p in dump.rglob("*final_isa.s"))
                    assert "th:TH_LOAD_NT_RT" in asm
                print(
                    json.dumps(dict(m=m, n=n, k=k, config=asdict(cfg), **meta)),
                    file=f,
                    flush=True,
                )
                print(m, n, k, *meta.values(), flush=True)


if __name__ == "__main__":
    main()
