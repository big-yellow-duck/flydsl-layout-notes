"""Verify outputs, cache hints, counter guards and spill metadata on changed kernels."""

import contextlib
import io
import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path

output = Path(sys.argv[1]).resolve()
index, total = map(int, sys.argv[2:4])
dump = output / f"asm{index}"
dump.mkdir(parents=True, exist_ok=True)
os.environ.update(
    FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=str(dump)
)

import torch
from audit import metadata
from cache_shapes import cases, fused_hint
from previous import config as old
from vllm.model_executor.kernels.linear.nvfp4.rdna4 import activation, config, wmma

compare_activation = any(
    flag in sys.argv
    for flag in ("--fused", "--peaks", "--reads", "--halves", "--dot-stream")
)


def changed():
    shapes = cases()
    if "--dot-stream" in sys.argv:
        from dot_shapes import cases as dot_cases
        from dot_shapes import route

        shapes = dot_cases()
    if "--halves" in sys.argv:
        from halves_shapes import audit_cases as half_cases
        from halves_shapes import route

        shapes = half_cases()
    if "--lds-words" in sys.argv:
        from word_shapes import cases as word_cases
        from word_shapes import route

        shapes = word_cases()
    if "--tall" in sys.argv:
        from tall_shapes import cases as tall_cases
        from tall_shapes import route

        shapes = tall_cases()
    if "--fragment" in sys.argv:
        from fragment_shapes import cases as fragment_cases
        from fragment_shapes import route

        shapes = fragment_cases()
    if "--fence" in sys.argv:
        from fence_shapes import cases as fence_cases

        shapes = fence_cases()
    if "--fused" in sys.argv:
        from fused_shapes import cases as fused_cases
        from fused_shapes import route

        shapes = fused_cases()
    if "--peaks" in sys.argv:
        from peak_shapes import cases as peak_cases
        from peak_shapes import route

        shapes = peak_cases()
    if "--reads" in sys.argv:
        from read_shapes import cases as read_cases
        from read_shapes import route

        shapes = read_cases()
    if "--band" in sys.argv:
        from band_shapes import cases as band_cases

        shapes = band_cases()
    if "--panel" in sys.argv:
        from panel_shapes import audit_cases

        shapes = audit_cases()
    for n, k, sizes in shapes:
        groups = {}
        for m in sizes:
            a = config.select_activation(m, n, k)
            if (
                "--fragment" in sys.argv
                or "--lds-words" in sys.argv
                or "--tall" in sys.argv
            ) and route(m, n, k) == "control":
                continue
            if compare_activation:
                if route(m, n, k) == "control":
                    continue
                assert a == old.select_activation(m, n, k)
                rows = config.small_wmma_rows(m, n, k) or 16
                if "--dot-stream" in sys.argv:
                    assert a[0] == 16 and a[1] in (4, 8)
                    rows = 1
                elif "--halves" in sys.argv:
                    if a[1] == 16 and not config.small_wmma_rows(m, n, k):
                        rows = 8
                    assert route(m, n, k) == f"rows{rows}"
                elif "--reads" in sys.argv:
                    rows = 8 if a[1] == 16 else 16
                    assert route(m, n, k) == f"read{rows}"
                elif "--peaks" in sys.argv:
                    assert route(m, n, k) == f"peak{rows}"
                else:
                    assert a == (128, 64 if k == 2048 else 32) and rows == 16
                key = (None, a, rows, None)
            elif a and a[1]:
                hint = fused_hint(m, n, k, a)
                if hint is None:
                    continue
                key = (hint, a, config.small_wmma_rows(m, n, k), None)
            else:
                schedule = config.select_schedule(
                    m, n, k, bf16_conversion=a is not None
                )
                prior = old.select_schedule(m, n, k, bf16_conversion=a is not None)
                if (
                    "--fragment" in sys.argv
                    or "--lds-words" in sys.argv
                    or "--tall" in sys.argv
                ):
                    assert asdict(prior) == asdict(schedule)
                elif "--fence" in sys.argv:
                    assert asdict(prior) == asdict(schedule)
                    if not wmma._fence_wmma(schedule, n, k):
                        continue
                elif asdict(prior) == asdict(schedule):
                    continue
                key = (schedule.right_cache_modifier, None, 0, schedule)
            groups.setdefault(key, []).append(m)
        for key, ms in groups.items():
            yield n, k, *key, ms


def check(
    n, k, hint, a, rows, schedule, sizes, *, implementation=wmma, converter=activation
):
    physical = ((n + 63) // 64, k // 64, 64)
    wt = torch.full((*physical, 32), 0x22, dtype=torch.uint8, device="cuda")
    wt[:, :, 1::2, :].fill_(0xAA)
    scales = torch.full((*physical, 4), 0x30, dtype=torch.uint8, device="cuda")
    factor = torch.full((1,), 0.25, device="cuda")
    x = torch.tensor(
        [1, -2, 4, 0, 8, -16, 32, -64], dtype=torch.bfloat16, device="cuda"
    )
    x = x.repeat((max(sizes) + 7) // 8)
    expected = (x[:, None].float() * (k / 8)).bfloat16().repeat(1, n)
    expected[:, 1::2].neg_()
    x = x[:, None].repeat(1, k)
    q = x.to(torch.float8_e4m3fn)
    tokens = torch.ones(max(sizes), device="cuda")
    for p in dump.rglob("*final_isa.s"):
        p.unlink()
    for m in sizes:
        out = x.new_full((m + 2, n), -7)
        with contextlib.redirect_stdout(io.StringIO()):
            if a:
                converter.quantize_or_dot(x[:m], wt, scales, factor, out[1:-1], *a)
            else:
                counters = None
                if schedule.split_k > 1:
                    count = schedule.output_groups(m, n) * schedule.group_threads
                    space = torch.full(
                        (count + 8,), -1, dtype=torch.int32, device="cuda"
                    )
                    counters = space[4:-4].zero_()
                implementation.packed_wmma(
                    q[:m], wt, scales, factor, tokens[:m], out[1:-1], schedule, counters
                )
                if counters is not None:
                    assert (counters == schedule.split_k).all()
                    assert (space[:4] == -1).all() and (space[-4:] == -1).all()
        assert (out[0] == -7).all() and (out[-1] == -7).all()
        torch.testing.assert_close(out[1:-1], expected[:m], rtol=0, atol=0)
    opcode = (
        "v_dot4_f32_fp8_fp8"
        if "--dot-stream" in sys.argv
        else "v_wmma_f32_16x16x16_fp8_fp8"
    )
    meta = metadata(dump, opcode)
    assert not any(
        meta[key]
        for key in (
            "sgpr_spill_count",
            "vgpr_spill_count",
            "private_segment_fixed_size",
            "scratch_ops",
        )
    )
    (path,) = dump.rglob("*final_isa.s")
    if "--dot-stream" in sys.argv:
        text = path.read_text()
        for name, op in (("weight_hints", "b64"), ("scale_hints", "u8")):
            meta[name] = re.findall(
                r"\bbuffer_load_" + op + r"\b.*?TH_LOAD_(\w+)", text
            )
    if "--lds-words" in sys.argv or "--tall" in sys.argv:
        text = path.read_text()
        meta["selected_bytes"] = text.count("byte_sel:")
        meta["lds_scale_bytes"] = text.count("ds_load_u8 ")
        meta["scale_conversions"] = text.count("v_cvt_f32_fp8")
    if "--fragment" in sys.argv:
        text = path.read_text()
        meta["dual_fmac"] = text.count("v_dual_fmac_f32 ")
        meta["single_fmac"] = text.count("v_fmac_f32_")
        meta["load32"] = text.count("buffer_load_b32 ")
        meta["load8"] = text.count("buffer_load_u8 ")
    if "--reads" in sys.argv:
        text = path.read_text()
        meta["nt_loads"] = len(re.findall(r"\bbuffer_load_b32\b.*?TH_LOAD_NT\b", text))
        meta["nt_ht_loads"] = len(
            re.findall(r"\bbuffer_load_b32\b.*?TH_LOAD_NT_HT\b", text)
        )
    if hint is None:
        return dict(n=n, k=k, sizes=sizes, activation=a, rows=rows, **meta)
    token = {1: "NT", 3: "LU", 5: "RT_NT"}[hint]
    loads = len(
        re.findall(r"\bbuffer_load_.*?\bTH_LOAD_" + token + r"\b", path.read_text())
    )
    assert loads > 0, (n, k, hint, a, schedule)
    return dict(
        n=n,
        k=k,
        sizes=sizes,
        hint=hint,
        activation=a,
        rows=rows,
        schedule=asdict(schedule) if schedule else None,
        loads=loads,
        **meta,
    )


def check_peaks(record, prior):
    """Move the unique maximum through both half-waves of each K slice."""
    m, n, k = record["rows"], record["n"], record["k"]
    width, columns = record["activation"]
    wave_k = width * (32 // m)
    physical = ((n + 63) // 64, k // 64, 64)
    weights = torch.full((*physical, 32), 0x22, dtype=torch.uint8, device="cuda")
    scales = torch.full((*physical, 4), 0x30, dtype=torch.uint8, device="cuda")
    factor = torch.tensor([0.25], device="cuda")
    # Include the scaling floor, signed values and a wide range of exponents.
    base = torch.tensor(
        [0, 2**-12, 2**-9, 0.125, -0.25, -1, 4, 2**12],
        device="cuda",
        dtype=torch.bfloat16,
    ).repeat((m + 7) // 8)
    x = torch.empty(m, k, device="cuda", dtype=base.dtype)
    out = x.new_empty((m, n))
    reference = torch.empty_like(out)
    checks = 0
    for start in range(0, k, wave_k):
        for offset in (0, wave_k - 1):
            x.copy_(base[:m, None] / 128)
            x[:, start + offset] = base[:m]
            prior.quantize_or_dot(x, weights, scales, factor, reference, width, columns)
            activation.quantize_or_dot(x, weights, scales, factor, out, width, columns)
            torch.testing.assert_close(out, reference, atol=0, rtol=0)
            assert torch.isfinite(out).all()
            base = base.roll(1)
            checks += 1
    return checks


with torch.inference_mode(), (output / f"isa{index}.jsonl").open("w") as file:
    for i, args in enumerate(changed()):
        if i % total == index:
            r = check(*args)
            if any(
                flag in sys.argv
                for flag in ("--fence", "--fragment", "--lds-words", "--tall")
            ):
                from previous import wmma as prior_wmma

                r["previous"] = check(*args, implementation=prior_wmma)
            if compare_activation:
                from previous import activation as prior_activation

                r["previous"] = check(*args, converter=prior_activation)
                if "--halves" in sys.argv or ("--peaks" in sys.argv and r["n"] == 576):
                    r["peak_checks"] = check_peaks(r, prior_activation)
            print(json.dumps(r), file=file, flush=True)
