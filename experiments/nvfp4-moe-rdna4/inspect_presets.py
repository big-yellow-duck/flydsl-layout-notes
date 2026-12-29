"""Collect the gfx1201 compiler metadata for each standalone projection, CPU only."""

import argparse
import hashlib
import multiprocessing
import os
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import _rocm_sdk_core
import torch
from common import MOE, SHAPES, append, digest, lesson
from compile_panels import operands
from flydsl.compiler.kernel_function import CompilationContext


def initialize(root):
    global MODULES
    torch.set_num_threads(1)
    MODULES = {n: lesson(root, n) for n in range(5, 9)}


def disassemble(module):
    """Read the compiler's gfx1201 instructions without launching the kernel."""
    # FlyDSL stores the AMDGPU code object as a quoted MLIR binary attribute.
    encoded = module.split('bin = "', 1)[1].rsplit('">]', 1)[0].encode("ascii")

    def unescape(match):
        token = match[1]
        if len(token) == 2:
            return bytes.fromhex(token.decode("ascii"))
        return {b"n": b"\n", b"r": b"\r", b"t": b"\t"}.get(token, token)

    blob = re.sub(rb"\\([a-fA-F0-9]{2}|.)", unescape, encoded, flags=re.DOTALL)
    assert blob[:4] == b"\x7fELF"
    compiler = Path(_rocm_sdk_core.__file__).parent / "lib/llvm/bin/llvm-objdump"
    return subprocess.check_output(
        [str(compiler), "--no-show-raw-insn", "-d", "-"],
        input=blob,
    ).decode("utf8")


def opcodes(module, projection):
    """Check actual gfx1201 code, including alternate paths of a specialization."""
    isa = disassemble(module)
    prefix = (
        "v_dot4_f32_fp8_fp8"
        if projection in ("quant_dot", "quant_sum", "dot_sum", "dot")
        else "v_wmma_f32_16x16x16_fp8_fp8"
    )
    if prefix not in isa or re.search(r"scratch_(?:load|store)", isa):
        raise RuntimeError(f"Expected {prefix} with no scratch traffic")
    # Ignore the ELF load address and the disassembler's PC annotations.
    # Equal schedules in two standalone files should emit the same body.
    instructions = "\n".join(
        line.split("//", 1)[0].strip()
        for line in isa.splitlines()
        if line.startswith("\t")
    )
    assert prefix in instructions
    return {
        # Static counts span unrolled work, tails and duplicated branches.
        "instruction_sha256": hashlib.sha256(instructions.encode()).hexdigest(),
        "fp8_opcode": prefix,
        "fp8_instructions": isa.count(prefix),
        "permutations": isa.count("v_perm_b32"),
        "scale_conversions": isa.count("v_cvt_f32_fp8"),
        "paired_conversions": isa.count("v_cvt_pk_f32_fp8"),
        "barriers": isa.count("s_barrier_signal"),
        "lds_drains": len(re.findall(r"s_wait_dscnt 0(?:x0+)?\b", isa)),
        "dual_fmac": isa.count("v_dual_fmac_f32"),
        "scalar_fmac": isa.count("v_fmac_f32"),
        "scalar_fma": isa.count("v_fma_f32"),
    }


def inspect(task):
    index, label, gate, variant = task
    mod = MODULES[index]
    name = label.split("-m")[0]
    _, _, e, _ = SHAPES[name]
    first, second, _ = mod._PRESETS[label]
    kind, cfg = first if gate else second
    direct = kind in ("quant_dot", "quant_sum", "dot_sum") or (
        kind == "dot" and cfg[0] == 1
    )
    if kind == "panel" and hasattr(mod, "_panel_tiles"):
        cfg = mod._panel_tiles(cfg)[variant]
    args = list(operands(mod, name, gate, tuple(cfg)))
    if direct:
        args[6] = args[7] = args[5]
    if kind in ("quant_dot", "quant_sum"):
        fn = mod._launch_native_impl
        aux = []
        if "prefix" in mod._Native._fields:
            n, k = args[10:12]
            aux = [torch.empty((2, k, n // 2), dtype=torch.uint8)]
        args = [
            args[0].to(torch.bfloat16),
            *args[2:6],
            *args[8:10],
            *aux,
            e,
            *args[10:],
        ]
    elif kind == "dot_sum":
        fn = mod._launch_direct_down_impl
        args = [*args[:6], *args[8:10], e, *args[10:]]
    elif kind == "dot":
        fn = mod._launch_dot_impl
        args = (
            args[:-1]
            + [e]
            + ([direct] if hasattr(mod, "_direct_down") or index == 8 else [])
            + args[-1:]
        )
    else:
        if getattr(cfg, "windows", 1) > 1:
            w = args[10] // cfg.windows
            args[2] = args[2][:, :w]
            args[3] = args[3][:, :w]
            args[9] = torch.empty((256, w), dtype=torch.bfloat16)
            args[10] = w
        if getattr(cfg, "atomic", False):
            args[9] = args[9].float()
        target = {"cooperative": "coop", "striped": "stripe"}.get(kind, kind)
        fn = getattr(mod, "_launch_" + target + "_impl")
    fn._mem_cache.clear()
    minimum = getattr(cfg, "min_waves", 0)
    with CompilationContext.compile_hints({"waves_per_eu": minimum} if minimum else {}):
        fn._compile_only(*args)
    (entry,) = fn._mem_cache.values()
    info = entry._ir_text.split('bin = "', 1)[0]
    if torch.cuda.is_initialized() or "gfx1201" not in info:
        raise RuntimeError("Expected offline compilation for gfx1201")
    data = {k: int(v) for k, v in re.findall(r"([a-z_]+) = (\d+) : i64", info)}
    keep = (
        "vgpr_count",
        "sgpr_count",
        "vgpr_spill_count",
        "sgpr_spill_count",
        "private_segment_fixed_size",
        "group_segment_fixed_size",
    )
    return {
        "index": index,
        "label": label,
        "stage": "gate" if gate else "down",
        "kind": kind,
        "secondary": bool(variant),
        "layout": cfg,
        **{k: data[k] for k in keep},
        **opcodes(entry._ir_text, kind),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--lessons", type=Path, default=MOE)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if os.environ.get("FLYDSL_GPU_ARCH") != "gfx1201":
        raise ValueError("Set FLYDSL_GPU_ARCH=gfx1201 for CPU-only compilation")
    if args.out.exists():
        raise ValueError("Choose a fresh output")
    initialize(args.lessons)
    append(
        args.out,
        {
            "arch": "gfx1201",
            "driver": digest(__file__),
            "modules": {str(k): digest(v.__file__) for k, v in MODULES.items()},
        },
    )
    tasks = [
        (index, label, gate, variant)
        for index, mod in MODULES.items()
        for label, plan in mod._PRESETS.items()
        for gate in (True, False)
        for variant in range(2 if getattr(plan[not gate][1], "short", ()) else 1)
    ]
    spill = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialize,
        initargs=(args.lessons,),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        for result in pool.map(inspect, tasks):
            append(args.out, result)
            if (
                result["vgpr_spill_count"]
                or result["sgpr_spill_count"]
                or result["private_segment_fixed_size"]
            ):
                spill += 1
                print("scratch", result, flush=True)
    print(len(tasks), "projection specializations,", spill, "using private scratch")


if __name__ == "__main__":
    main()
