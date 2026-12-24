"""Compare two vLLM expert backends on all NVFP4 calls in a real prefill."""

import argparse
import json
import os
from pathlib import Path
from statistics import median

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"

from vllm import LLM, SamplingParams

from measure import launch
from sweep import backend, bench, layout, torch


@torch.inference_mode()
def compare_layers(calls, modules, rounds):
    x = calls[0][0][0]
    m, h = x.shape
    w1 = calls[0][0][1]
    e, i, k = w1.size(0), w1.size(1) // 2, calls[0][0][8].size(1)
    plans = {name: mod.workspace_plan(m, k, e, h, i) for name, mod in modules.items()}
    out = torch.empty_like(x)
    scratch = {name: [x.new_empty(s) for s in p.shapes] for name, p in plans.items()}

    def run(name):
        for inputs, kwargs in calls:
            modules[name].moe_nvfp4(*inputs, out, *scratch[name], **kwargs)

    graphs = {key: (bench.capture(lambda key=key: run(key)),) for key in modules}
    errors = []
    for data, kwargs in calls:
        outputs = []
        for name, mod in modules.items():
            out.fill_(float("nan"))
            mod.moe_nvfp4(*data, out, *scratch[name], **kwargs)
            outputs.append(out.float())
        before, after = outputs
        errors.append(
            torch.linalg.vector_norm(before - after)
            / torch.linalg.vector_norm(before).clamp_min(1.0e-12)
        )
    worst = torch.stack(errors).max().item()
    assert worst < 0.01, worst
    times = bench.measure(graphs, rounds)
    return {
        "m": m,
        "shape": [h, i, e, k],
        "layers": len(calls),
        "relative_l2_max": worst,
        "relative_l2": [float(x) for x in errors],
        "layouts": {
            name: layout(modules[name], p, (m, k, e, h, i)) for name, p in plans.items()
        },
        "activation": calls[0][1].get("activation", launch.MoEActivation.SILU).value,
        "caps": [calls[0][1].get(key) for key in ("situ_beta", "situ_linear_beta")],
        "histograms": [
            data[8].flatten().cpu().bincount(minlength=e).tolist() for data, _ in calls
        ],
        "schedules": {name: p.schedule.name for name, p in plans.items()},
        "us": {
            name: [v / len(calls) for v in samples] for name, samples in times.items()
        },
    }


def main():
    from reference import baseline

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["Inkling", "Qwen3"])
    parser.add_argument("output", type=Path)
    parser.add_argument("tokens", nargs="+", type=int)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--check-token", action="store_true")
    args = parser.parse_args()
    old = baseline()
    modules = {"before": old, "after": launch}
    repo, rev, layers = {
        "Inkling": (
            "thinkingmachines--Inkling-2-Mini",
            "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
            44,
        ),
        "Qwen3": (
            "nvidia--Qwen3-30B-A3B-NVFP4",
            "2538ded2a4edb247b4d2b4a8ba24e44bd4c017c3",
            48,
        ),
    }[args.model]
    model = (
        Path(os.environ["HF_HOME"]) / "hub" / ("models--" + repo) / "snapshots" / rev
    )
    limit = max(max(args.tokens) + 32, 1024)
    llm = LLM(
        model=str(model),
        dtype="bfloat16",
        moe_backend="flydsl",
        enforce_eager=True,
        max_model_len=limit,
        max_num_batched_tokens=limit,
        max_num_seqs=2,
        gpu_memory_utilization=0.55,
        enable_prefix_caching=False,
        language_model_only=True,
        seed=42,
    )
    text = Path("docs/contributing/model/basic.md").read_text()
    prompt = llm.get_tokenizer().encode(text * 3)
    assert len(prompt) > max(args.tokens)
    real = launch.moe_nvfp4
    calls = []

    def save(*a, **kw):
        # Hidden states and routing buffers can be overwritten by the next layer.
        data = (a[0].clone(), *a[1:7], a[7].clone(), a[8].clone())
        calls.append((data, kw))
        return real(*a, **kw)

    def previous(*a, **kw):
        # The runner owns scratch sized for the current policy. Use the old
        # plan for this untimed end-to-end generation check.
        x, w1 = a[:2]
        shape = (x.size(0), a[8].size(1), w1.size(0), x.size(1), w1.size(1) // 2)
        plan = old.workspace_plan(*shape)
        return old.moe_nvfp4(
            *a[:10], *(x.new_empty(size) for size in plan.shapes), **kw
        )

    def generate(kernel, t):
        launch.moe_nvfp4 = kernel
        try:
            (request,) = llm.generate(
                [{"prompt_token_ids": prompt[:t]}],
                SamplingParams(temperature=0, max_tokens=1),
                use_tqdm=False,
            )
        finally:
            launch.moe_nvfp4 = real
        (token,) = request.outputs[0].token_ids
        return int(token)

    with args.output.open("w") as f:
        print(
            json.dumps(
                {
                    "model": args.model,
                    "revision": rev,
                    "rounds": args.rounds,
                    "environment": bench.metadata(),
                    "files": {name: backend(mod) for name, mod in modules.items()},
                }
            ),
            file=f,
        )
        for t in args.tokens:
            calls.clear()
            token = generate(save, t)
            assert len(calls) == layers and all(
                data[0].size(0) == t for data, _ in calls
            ), len(calls)
            row = compare_layers(calls, modules, args.rounds)
            row["greedy_token"] = token
            if args.check_token:
                row["previous_token"] = generate(previous, t)
                print("GREEDY", args.model, t, row["previous_token"], token, flush=True)
            print(
                "CHECKPOINT",
                args.model,
                t,
                row["schedules"],
                row["relative_l2_max"],
                {name: round(median(v), 1) for name, v in row["us"].items()},
                flush=True,
            )
            print(json.dumps(row), file=f, flush=True)


if __name__ == "__main__":
    main()
