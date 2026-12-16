"""Check captured KV-A output and audit the mixed conversion and WMMA kernel."""

import argparse
import json
import os
from itertools import accumulate
from pathlib import Path

from audit import metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--kv-reads",
        action="store_true",
        help="Check the selector with standalone conversion through 1792 rows",
    )
    parser.add_argument(
        "--pipeline",
        action="store_true",
        help="Verify last-use reads for the next KV-A chunk",
    )
    args = parser.parse_args()
    dump = (args.folder / "overlap-isa").resolve()
    dump.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=str(dump)
    )
    import benchmark as b
    import torch
    from vllm.model_executor.kernels.linear.nvfp4.rdna4 import config
    from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import overlap_rows

    torch.manual_seed(427)
    n, k = 576, 7168
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
        w, s, factor = b.weights(args.folder, n, k)
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(s.clone(), requires_grad=False)
        layer.weight_global_scale = torch.tensor(factor, device="cuda")
        kernel.process_weights_after_loading(layer)
        codes = torch.stack([w & 15, w >> 4], -1).flatten(1)
        lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
        decoded = lut[(codes & 7).long()] * torch.where(codes < 8, 1.0, -1.0)
        weights = decoded * s.float().repeat_interleave(16, 1) * factor
        errors = []
        builds = {}
        sizes = (
            1664,
            1665,
            1695,
            1696,
            1791,
            1792,
            1920,
            2047,
            2048,
            2049,
            2176,
            2304,
            2432,
            2560,
            2688,
            2816,
            2944,
            3072,
            3200,
            3328,
            3456,
            3584,
            3712,
            3839,
            3840,
            3841,
            3968,
            3969,
            4095,
            4096,
            4097,
            4607,
            4608,
            4609,
            4863,
            4864,
            4865,
            5375,
            5376,
            5377,
            8191,
            8192,
            8193,
            8447,
            8448,
            8449,
            11519,
            11520,
            11521,
            12289,
            16384,
            32768,
        )
        if isinstance(overlap_rows(4096, n, k), int):
            sizes = (
                3839,
                3840,
                3841,
                4095,
                4096,
                4097,
                4607,
                4608,
                4609,
                4863,
                4864,
                4865,
                8191,
                8192,
                8193,
                12289,
                16384,
            )
        if args.kv_reads:
            sizes = tuple(sorted((*sizes, 1697, 1728, 1793, 2177, 2817)))
        first = 1793 if args.kv_reads else 1696
        for m in sizes:
            split = overlap_rows(m, n, k)
            if isinstance(split, tuple):
                assert bool(split) == (m >= first)
                if split:
                    assert sum(split) == m and min(split) > 0
                    assert all(r % 128 == 0 for r in split[:-1])
                    assert max(split) < 4352
                boundaries = tuple(accumulate(split[:-1]))
            else:
                assert bool(split) == (m >= 3840)
                if split:
                    assert split % 128 == 0 and m - split >= 2 * (split // 128) * 9
                boundaries = (split,) if split else ()
            x = torch.randn(m + 1, k, device="cuda", dtype=b.BF16)[1:]
            kernel.apply_weights(layer, x)
            if split:
                tile = (
                    config.overlap_tile(m) if hasattr(config, "overlap_tile") else None
                )
                name = "isa"
                if tile is not None:
                    name = "short_isa" if tile.traversal_group_m > 1 else "tall_isa"
                    assert all(row % tile.group_tile_m == 0 for row in split[:-1])
                if name not in builds:
                    (folder,) = dump.glob("_project_and_convert_*")
                    builds[name] = metadata(folder, "v_wmma_f32_16x16x16_fp8_fp8")
                    if args.pipeline:
                        (asm,) = folder.rglob("*final_isa.s")
                        count = asm.read_text().count("TH_LOAD_LU")
                        assert count > 0
                        builds[name]["lu_loads"] = count
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin()
            y = kernel.apply_weights(layer, x)
            graph.capture_end()
            for _ in range(2):
                x.normal_()
                x[::97].zero_()
                x[1::97].mul_(2**-16)
                for boundary in boundaries:
                    x[boundary - 1, ::128] = 12
                    x[boundary, ::128] = -12
                graph.replay()
                a, t = b.ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
                control = torch.empty_like(y)
                b.packed_wmma(
                    a,
                    layer.weight,
                    layer.weight_scale,
                    layer.weight_global_scale.reshape(1),
                    t.flatten(),
                    control,
                    b.select_schedule(m, n, k),
                )
                assert torch.equal(y, control), m
                ref = (a.float() @ weights.T) * t.reshape(m, 1)
                err = ((y.float() - ref).norm() / ref.norm()).item()
                assert err < 0.005, (m, err)
                errors.append({"m": m, "split": split, "relative_l2": err})
            print(m, split, err, flush=True)
        assert "isa" in builds
        assert not any(
            meta[k]
            for meta in builds.values()
            for k in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "scratch_ops",
                "private_segment_fixed_size",
            )
        )
        (args.folder / "overlap.jsonl").write_text(
            json.dumps({**builds, "checks": errors}) + "\n"
        )


if __name__ == "__main__":
    main()
