"""Run the full BF16 selector on signed inputs and inspect newly compiled kernels."""

import argparse
import contextlib
import io
import json
import os
import re
import tempfile
from pathlib import Path

from catalog import PROJECTIONS, TOKENS


def inspect(path):
    text = path.read_text()
    fields = (
        "vgpr_count",
        "sgpr_count",
        "vgpr_spill_count",
        "sgpr_spill_count",
        "private_segment_fixed_size",
        "group_segment_fixed_size",
    )
    entries = []
    for block in text.split(".amdgpu_metadata")[1:]:
        for entry in re.split(r"^  - ", block, flags=re.MULTILINE)[1:]:
            if ".vgpr_count:" not in entry:
                continue
            (name,) = re.findall(r"\.name:\s+(\S+)", entry)
            data = {"kernel": name}
            for key in fields:
                (value,) = re.findall(r"\." + key + r":\s+(\d+)", entry)
                data[key] = int(value)
            entries.append(data)
    assert entries, path
    scratch = len(re.findall(r"\bscratch_(?:load|store)", text))
    assert not scratch
    for item in entries:
        item["scratch_ops"] = scratch
        assert not any(item[k] for k in fields[2:5]), item
    return entries


def exercise(folder, index, total):
    import torch
    from vllm.model_executor.kernels.linear.nvfp4.rdna4_flydsl import _rdna4_nvfp4_gemm

    rows = torch.tensor(
        [1, -2, 4, 0, 8, -16, 32, -64], device="cuda", dtype=torch.bfloat16
    ).repeat(max(TOKENS) // 8)
    factor = torch.tensor([0.25], device="cuda")
    for n, k in list(PROJECTIONS)[index::total]:
        shape = ((n + 63) // 64, k // 64, 64)
        wt = torch.full((*shape, 32), 0x22, device="cuda", dtype=torch.uint8)
        wt[:, :, 1::2].fill_(0xAA)
        scales = torch.full((*shape, 4), 0x30, device="cuda", dtype=torch.uint8)
        x = rows[:, None].expand(-1, k).contiguous()
        expected = (rows[:, None].float() * (k / 8)).bfloat16().repeat(1, n)
        expected[:, 1::2].neg_()
        for m in TOKENS:
            with contextlib.redirect_stdout(io.StringIO()):
                out = _rdna4_nvfp4_gemm(x[:m], wt, scales, factor, None, n)
            torch.testing.assert_close(out, expected[:m], atol=0, rtol=0)
            compiled = []
            for path in folder.rglob("*final_isa.s"):
                compiled.extend(inspect(path))
                path.unlink()
            yield {"m": m, "n": n, "k": k, "compiled": compiled}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    args = parser.parse_args()
    assert 0 <= args.index < args.total <= len(PROJECTIONS)
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        os.environ.update(
            FLYDSL_DUMP_IR="1",
            FLYDSL_DEBUG_DUMP_ASM="1",
            FLYDSL_DUMP_DIR=tmp,
            FLYDSL_RUNTIME_CACHE_DIR=str(folder / "cache"),
        )
        import torch

        with (
            torch.inference_mode(),
            (args.output / f"isa-{args.index}.jsonl").open("w") as file,
        ):
            for i, row in enumerate(exercise(folder, args.index, args.total)):
                if i == 0:
                    assert row["compiled"]
                print(json.dumps(row), file=file, flush=True)


if __name__ == "__main__":
    main()
