"""Measure Qwen prefill and decode separately for fixed-size compiled batches."""

import argparse
import json
import os
import random
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter

from vllm_shapes import (
    FLY,
    TORCH,
    expected_shapes,
    inspect_layers,
    integration_sources,
    weight_only,
)
from vllm_smoke import step_counts
from workload import MODELS, digest

BATCHES = (1, 4, 8, 16, 24, 32, 48, 64, 96, 128)
PROMPT = 16
GENERATE = 16


def trial(llm, prompts, params):
    import torch

    from bench import cool, sensors

    cool()
    before = step_counts(llm)
    torch.cuda.synchronize()
    start = perf_counter()
    out = llm.generate(prompts, params, use_tqdm=False)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    sample = sensors()
    b = len(prompts)
    assert len(out) == b
    assert all(len(r.prompt_token_ids) == PROMPT for r in out)
    assert all(len(r.outputs[0].token_ids) == GENERATE for r in out)
    # All requests must start together and finish on the same forward.
    # These are vLLM engine timestamps, shared by the outputs of one step.
    starts = {r.metrics.first_token_ts for r in out}
    finishes = {r.metrics.last_token_ts for r in out}
    if len(starts) != 1 or len(finishes) != 1:
        raise RuntimeError(f"vLLM split the batch of {b}, check KV cache capacity")
    first = starts.pop()
    last = finishes.pop()
    assert 0 < last - first < elapsed
    counts = {}
    for key, (steps, tokens) in step_counts(llm).items():
        prev_steps, prev_tokens = before.get(key, (0, 0))
        if steps > prev_steps:
            counts["/".join(key)] = [steps - prev_steps, tokens - prev_tokens]
    assert sum(v[0] for v in counts.values()) == GENERATE
    assert sum(v[1] for v in counts.values()) == b * (PROMPT + GENERATE - 1)
    return {
        "batch": b,
        "wall_s": elapsed,
        "decode_s": last - first,
        "first_s": median(r.metrics.first_token_latency for r in out),
        "steps": counts,
        "telemetry": sample,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=["flydsl", "torch"])
    p.add_argument("output", type=Path)
    p.add_argument("--model", choices=["qad", "q38"], required=True)
    p.add_argument("--rounds", type=int, default=5)
    args = p.parse_args()
    if args.backend == "torch":
        os.environ["VLLM_DISABLED_KERNELS"] = FLY
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    spec = MODELS[args.model]
    settings = {
        "dtype": "bfloat16",
        "max_model_len": 512,
        "max_num_batched_tokens": max(BATCHES) * PROMPT,
        "max_num_seqs": max(BATCHES),
        "kv_cache_memory_bytes": 26 * 1024**3,
        "gpu_memory_utilization": 0.78,
        "enable_prefix_caching": False,
        "language_model_only": True,
        "seed": 42,
        "disable_log_stats": False,
        "cudagraph_metrics": True,
        "compilation_config": {
            "decode_cudagraph_capture_request_sizes": list(BATCHES),
            "prefill_cudagraph_capture_token_sizes": [b * PROMPT for b in BATCHES],
        },
    }
    llm = LLM(
        model=spec["model"],
        revision=spec["rev"],
        hf_overrides=weight_only if args.model == "qad" else {},
        **deepcopy(settings),
    )
    (layers,) = llm.apply_model(inspect_layers)
    expected = TORCH if args.backend == "torch" else FLY
    assert layers["shapes"] == expected_shapes(args.model)
    assert layers["kernels"][expected] == sum(layers["shapes"].values())
    tokenizer = llm.get_tokenizer()
    prompts = []
    for i in range(max(BATCHES)):
        text = f"Question {i} asks for the next numbers in the sequence 1, 2, 3, 4, 5,"
        ids = tokenizer.encode(text, add_special_tokens=False)
        assert len(ids) >= PROMPT
        prompts.append({"prompt_token_ids": ids[:PROMPT]})
    params = SamplingParams(temperature=0, max_tokens=GENERATE, ignore_eos=True)
    rng = random.Random(438)
    rows = []
    for repeat in range(args.rounds + 1):
        order = list(BATCHES)
        rng.shuffle(order)
        for batch in order:
            record = trial(llm, prompts[:batch], params)
            print("batch", repeat, record, flush=True)
            if repeat:
                rows.append(record)
    data = {
        "model": args.model,
        "revision": spec["rev"],
        "backend": args.backend,
        "vllm": vllm.__version__,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_properties(0).gcnArchName,
        "harness": digest(Path(__file__)),
        "driver": digest(Path(__file__).with_name("vllm_smoke.py")),
        "timing": digest(Path(__file__).with_name("bench.py")),
        "sources": integration_sources(),
        "settings": settings,
        "prompts": prompts,
        "rounds": args.rounds,
        **layers,
        "rows": rows,
    }
    if args.backend == "flydsl":
        import flydsl_w8a16 as tuned

        data["selector"] = digest(Path(tuned.__file__))
        data["kernel"] = digest(Path(tuned.kernel.__file__))
    args.output.write_text(json.dumps(data) + "\n")


if __name__ == "__main__":
    main()
