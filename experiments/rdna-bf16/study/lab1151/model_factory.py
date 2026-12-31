"""Identical LLM options for model traces and fixed-token comparisons."""

import os, json
from vllm import LLM


def build(
    use_extension,
    *,
    max_num_seqs=8,
    resident_batch=False,
    resident_tokens=2048,
    resident_mib=7168,
):
    return LLM(
        **({"worker_extension_cls": "integration.RDNAWorker"} if use_extension else {}),
        model=os.environ["MODEL_PATH"],
        **(
            {"compilation_config": json.loads(os.environ["COMPILATION_CONFIG"])}
            if "COMPILATION_CONFIG" in os.environ
            else {}
        ),
        trust_remote_code=True,
        language_model_only=True,
        dtype="bfloat16",
        quantization="modelopt",
        moe_backend="flydsl",
        max_num_seqs=max_num_seqs,
        max_model_len=256 if resident_batch else 24576,
        max_num_batched_tokens=resident_tokens if resident_batch else 8192,
        enable_prefix_caching=True,
        # Keep fixed-history comparisons on BF16 attention. Isolated
        # attention studies explicitly request their alternate KV format.
        kv_cache_dtype=os.getenv("KV_DTYPE", "bfloat16"),
        kv_cache_memory_bytes=(resident_mib if resident_batch else 4096) << 20,
        gpu_memory_utilization=0.95,
        seed=42,
        cudagraph_metrics=True,
        disable_log_stats=False,
    )
