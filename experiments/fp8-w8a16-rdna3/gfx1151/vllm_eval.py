"""Exercise the Qwen integration using vLLM's offline five-shot GSM8K evaluator."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from fetch import MODELS
from vllm_shapes import (
    FLY,
    TORCH,
    expected_shapes,
    inspect_layers,
    integration_sources,
    weight_only,
)
from vllm_smoke import finish_shapes, record_shapes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=["flydsl", "torch"])
    p.add_argument("output", type=Path)
    p.add_argument("--model", choices=["qad", "q38"], default="qad")
    p.add_argument("--questions", type=int, default=64)
    args = p.parse_args()
    if args.backend == "torch":
        os.environ["VLLM_DISABLED_KERNELS"] = FLY
    from tests.evals.gsm8k.gsm8k_eval import evaluate_gsm8k_offline
    from vllm import LLM

    from workload import digest

    cfg = MODELS[args.model]
    llm = LLM(
        model=cfg["model"],
        revision=cfg["rev"],
        dtype="bfloat16",
        max_model_len=3072,
        max_num_batched_tokens=2048,
        max_num_seqs=32,
        kv_cache_memory_bytes=10 * 1024**3,
        gpu_memory_utilization=0.76,
        enforce_eager=True,
        seed=42,
        enable_prefix_caching=False,
        language_model_only=True,
        hf_overrides=weight_only if args.model == "qad" else {},
    )
    (layers,) = llm.apply_model(inspect_layers)
    expected = TORCH if args.backend == "torch" else FLY
    shapes = expected_shapes(args.model)
    assert layers["shapes"] == shapes
    assert layers["kernels"].get(expected) == sum(shapes.values())
    llm.apply_model(record_shapes)
    metrics = evaluate_gsm8k_offline(
        llm, num_questions=args.questions, num_shots=5, max_tokens=256, temperature=0.0
    )
    (observed,) = llm.apply_model(finish_shapes)
    assert set(observed) == set(shapes)
    assert len({tuple(ms) for ms in observed.values()}) == 1
    ms = next(iter(observed.values()))
    record = {
        "model": cfg["model"],
        "revision": cfg["rev"],
        "backend": args.backend,
        "harness": digest(Path(__file__)),
        "sources": integration_sources(),
        "metrics": metrics,
        "row_counts": dict(sorted(Counter(ms).items())),
        **layers,
    }
    if args.backend == "flydsl":
        import flydsl_w8a16 as tuned

        record["selector"] = digest(Path(tuned.__file__))
        record["kernel"] = digest(Path(tuned.kernel.__file__))
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
