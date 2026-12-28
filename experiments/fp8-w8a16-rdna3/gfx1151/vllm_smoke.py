"""Check real W8A16 dispatch, greedy decoding, and optional projection replay."""

import argparse
import json
import os
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

from fetch import MODELS
from vllm_shapes import (
    FLY,
    TORCH,
    dense_only,
    expected_shapes,
    inspect_layers,
    integration_sources,
    projection,
    weight_only,
)


def record_shapes(model):
    handles = []
    model.measured_shapes = {}
    for layer in model.modules():
        kernel = projection(layer)
        if type(kernel).__name__ not in (FLY, TORCH):
            continue
        n, k = kernel.config.weight_shape
        key = f"{n}x{k}"
        if key in model.measured_shapes:
            continue
        model.measured_shapes[key] = []

        def record(layer, args, shape=key):
            x = args[0]
            model.measured_shapes[shape].append(x.numel() // x.shape[-1])

        handles.append(layer.register_forward_pre_hook(record))
    model.measured_handles = handles


def finish_shapes(model):
    for h in model.measured_handles:
        h.remove()
    del model.measured_handles
    return model.measured_shapes


def step_counts(llm):
    """Read actual target-model forwards per graph mode, outside the timer."""
    return {
        (metric.labels["batch"], metric.labels["runtime_mode"]): (
            metric.count,
            int(metric.sum),
        )
        for metric in llm.get_metrics()
        if metric.name == "vllm:cudagraph_step_tokens"
    }


def main(args):
    if args.backend == "torch":
        os.environ["VLLM_DISABLED_KERNELS"] = FLY
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    from workload import digest

    config = MODELS[args.model]
    max_rows = max([2048, *args.prefill_sizes])
    llm = LLM(
        model=config["model"],
        revision=config["rev"],
        dtype="bfloat16",
        max_model_len=max_rows + 32,
        max_num_batched_tokens=max_rows,
        max_num_seqs=4,
        kv_cache_memory_bytes=2 * 1024**3,
        gpu_memory_utilization=0.64 if args.model in ("q38", "g31", "gran") else 0.45,
        enforce_eager=not args.compile,
        disable_log_stats=not args.throughput,
        cudagraph_metrics=bool(args.throughput),
        seed=42,
        enable_prefix_caching=False,
        language_model_only=True,
        hf_overrides={"qad": weight_only, "q38": {}}.get(args.model, dense_only),
    )
    (layers,) = llm.apply_model(inspect_layers)
    print("Loaded projections", layers, flush=True)
    expected = TORCH if args.backend == "torch" else FLY
    shapes = expected_shapes(args.model)
    if args.model == "qad":
        assert layers["kernels"].get("Rdna3FlydslNvFp4LinearKernel") == 205
    assert layers["kernels"].get(expected) == sum(shapes.values()), layers
    assert layers["shapes"] == shapes
    size = sum(x["n"] * x["k"] * x["layers"] for x in config["cases"].values())
    assert layers["weight_bytes"] == size * (2 if args.backend == "torch" else 1)
    if not args.compile:
        llm.apply_model(record_shapes)
    if args.sustain:
        assert not args.compile and args.backend == "flydsl"
        from vllm_trace import attach

        llm.apply_model(partial(attach, expected=sum(shapes.values())))
    prompts = [
        "The capital of France is",
        "1, 2, 3, 4, 5,",
        "The chemical symbol for oxygen is",
        "The days of the week are Monday,",
    ]
    params = SamplingParams(temperature=0, max_tokens=12, logprobs=5)
    results = llm.generate(prompts, params, use_tqdm=False)
    trace = None
    if not args.compile:
        (trace,) = llm.apply_model(finish_shapes)
        print("Observed token rows", trace, flush=True)
    decoded = []
    for p, r in zip(prompts, results, strict=True):
        y = r.outputs[0]
        print(p, repr(y.text), flush=True)
        decoded.append(
            {
                "prompt": p,
                "rows": len(r.prompt_token_ids),
                "output": y.text,
                "ids": list(y.token_ids),
                "logprobs": [
                    {str(k): v.logprob for k, v in row.items()} for row in y.logprobs
                ],
            }
        )
    record = dict(
        device=torch.cuda.get_device_properties(0).gcnArchName,
        vllm=vllm.__version__,
        torch=str(torch.__version__),
        harness=digest(Path(__file__)),
        sources=integration_sources(),
        backend=args.backend,
        compiled=args.compile,
        max_batched_tokens=max_rows,
        model=config["model"],
        revision=config["rev"],
        **layers,
        trace=trace,
        decoded=decoded,
    )
    if args.backend == "flydsl":
        import flydsl_w8a16 as tuned

        record["selector"] = digest(Path(tuned.__file__))
        record["kernel"] = digest(Path(tuned.kernel.__file__))
    if args.sustain:
        from vllm.config import set_current_vllm_config

        from vllm_trace import measure

        record["replay_sources"] = {
            f: digest(Path(__file__).parent / f)
            for f in (
                "vllm_trace.py",
                "verify_reductions.py",
                "../adaptive/adaptive-repack/solution.py",
            )
        }
        with set_current_vllm_config(llm.llm_engine.vllm_config):
            (record["sustained"],) = llm.apply_model(
                partial(measure, seconds=args.sustain)
            )
    if args.prefill_sizes:
        assert not args.compile
        # Repeat valid input tokens to drive exact prefill lengths, independently
        # of tokenizer revisions. Verify the row counts through module hooks.
        tokens = [t for response in results for t in response.prompt_token_ids]
        p = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, logprobs=5)
        record["prefill"] = []
        llm.apply_model(record_shapes)
        for m in args.prefill_sizes:
            cmd = {"prompt_token_ids": (tokens * (1 + m // len(tokens)))[:m]}
            (result,) = llm.generate([cmd], p, use_tqdm=False)
            y = result.outputs[0]
            record["prefill"].append(
                {
                    "m": m,
                    "token": y.token_ids[0],
                    "logprobs": {str(k): v.logprob for k, v in y.logprobs[0].items()},
                }
            )
        (measured,) = llm.apply_model(finish_shapes)
        print("Measured prefills", measured, flush=True)
        assert set(measured) == set(shapes) and all(
            vals == args.prefill_sizes for vals in measured.values()
        )
        record["prefill_trace"] = measured
    if args.chat_check:
        from huggingface_hub import hf_hub_download

        # Some templates have multiple end-of-turn tokens. Honor the pinned
        # checkpoint's complete list even when running from a local snapshot.
        filename = hf_hub_download(
            config["model"], "generation_config.json", revision=config["rev"]
        )
        eos = json.loads(Path(filename).read_text())["eos_token_id"]
        stops = eos if isinstance(eos, list) else [eos]
        questions = [
            "What is the capital of France? Answer with one word.",
            "What is the symbol for oxygen? Answer with the symbol only.",
            "What is 7 plus 5? Just give the number.",
            "Which planet is known as the Red Planet?",
        ]
        chats = [[{"role": "user", "content": q}] for q in questions]
        params = SamplingParams(temperature=0, max_tokens=20, stop_token_ids=stops)
        replies = llm.chat(
            chats,
            sampling_params=params,
            use_tqdm=False,
            chat_template_kwargs={"enable_thinking": False},
        )
        record["chat_stops"] = stops
        record["chat"] = []
        for question, response in zip(questions, replies, strict=True):
            y = response.outputs[0]
            print(question, repr(y.text), flush=True)
            record["chat"].append(
                {
                    "question": question,
                    "input_ids": list(response.prompt_token_ids),
                    "output": y.text,
                    "ids": list(y.token_ids),
                }
            )
    if args.throughput:
        # Prefix caching is off. Hold the work constant across backends.
        from bench import cool, sensors

        p = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True)

        def run():
            torch.cuda.synchronize()
            start = perf_counter()
            responses = llm.generate(prompts, p, use_tqdm=False)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            assert sum(len(r.outputs[0].token_ids) for r in responses) == 128
            return elapsed, [list(r.outputs[0].token_ids) for r in responses]

        run()
        before = step_counts(llm)
        times = []
        telemetry = []
        for _ in range(args.throughput):
            cool()
            elapsed, ids = run()
            times.append(elapsed)
            telemetry.append(sensors())
        modes = []
        for (batch, mode), (steps, tokens) in step_counts(llm).items():
            prev_steps, prev_tokens = before.get((batch, mode), (0, 0))
            if steps > prev_steps:
                modes.append(
                    {
                        "batch": batch,
                        "mode": mode,
                        "steps": steps - prev_steps,
                        "unpadded_tokens": tokens - prev_tokens,
                    }
                )
        print("Graph modes", modes, flush=True)
        record["throughput"] = {
            "tokens": 128,
            "samples_s": times,
            "modes": modes,
            "last_ids": ids,
            "tokens_per_second": 128 / median(times),
            "telemetry": telemetry,
        }
        print("Generated tokens/s", 128 / median(times), flush=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["torch", "flydsl"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=list(MODELS), default="qad")
    parser.add_argument(
        "--sustain",
        type=float,
        help="Seconds of W8A16 replay per control after generation",
    )
    parser.add_argument(
        "--throughput",
        type=int,
        help="Number of end-to-end runs of four prompts and 32 output tokens each",
    )
    parser.add_argument(
        "--prefill-sizes",
        type=int,
        nargs="+",
        default=[],
        help="Additional exact lengths for one-token greedy generation in eager mode",
    )
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--chat-check",
        action="store_true",
        help="Also test the checkpoint's chat template and turn boundaries",
    )
    main(parser.parse_args())
