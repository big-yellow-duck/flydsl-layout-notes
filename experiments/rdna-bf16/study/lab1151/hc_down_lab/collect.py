"""Collect BF16 attention HC prefill snapshots above 512 rows."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from vllm import LLM
from vllm.models.qwen4_exp.amd.ops import qsa

import capture_hc
from capture_bf16 import file_digest

from . import capture_wide


@torch.inference_mode()
def main(root):
    assert os.environ["KV_DTYPE"] == "bfloat16"
    assert (
        torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0] == "gfx1151"
    )
    torch.set_num_threads(4)
    (root / "hc").mkdir(parents=True, exist_ok=True)
    orig = qsa.qsa_sparse_paged_attention
    counts = Counter()

    def observe(q, k_cache, v_cache, *args, **kwargs):
        assert q.dtype == k_cache.dtype == v_cache.dtype == torch.bfloat16
        counts[len(q)] += 1
        return orig(q, k_cache, v_cache, *args, **kwargs)

    widths = {1024: 1, 1856: 2, 2048: 2}
    with (
        patch.object(qsa, "qsa_sparse_paged_attention", observe),
        patch.object(capture_hc, "ROOT", root / "hc"),
        (root / "capture.jsonl").open("x") as out,
    ):
        model = LLM(
            model=os.environ["MODEL_PATH"],
            trust_remote_code=True,
            language_model_only=True,
            dtype="bfloat16",
            quantization="modelopt",
            moe_backend="flydsl",
            max_num_seqs=8,
            max_model_len=24576,
            max_num_batched_tokens=8192,
            enable_prefix_caching=True,
            kv_cache_dtype="bfloat16",
            kv_cache_memory_bytes=4 << 30,
            gpu_memory_utilization=0.95,
            seed=42,
            enforce_eager=True,
        )
        try:
            cfg = model.llm_engine.vllm_config
            assert (
                cfg.cache_config.cache_dtype == "bfloat16"
                and cfg.model_config.dtype == torch.bfloat16
            )
            meta = {
                "model": Path(os.environ["MODEL_PATH"]).name,
                "kv": cfg.cache_config.cache_dtype,
                "dtype": str(cfg.model_config.dtype),
                "widths": list(widths),
                "source": {
                    Path(path).name: file_digest(Path(path))
                    for path in (__file__, capture_wide.__file__, capture_hc.__file__)
                },
            }
            print(json.dumps(meta), file=out, flush=True)
            for m, b in widths.items():
                counts.clear()
                path = root / "hc" / f"{m}.safetensors"
                assert not path.exists()
                capture_wide.capture(model, m, requests=b)
                assert dict(counts) == {m: 10}, counts
                row = {
                    "m": m,
                    "requests": b,
                    "sha256": {"hc": file_digest(path)},
                    "qsa_bf16": dict(counts),
                }
                print(json.dumps(row), file=out, flush=True)
                print("captured", row, flush=True)
        finally:
            model.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    main(p.parse_args().out)
