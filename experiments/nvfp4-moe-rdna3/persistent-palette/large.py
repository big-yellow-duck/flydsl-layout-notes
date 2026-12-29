"""Exact large-M graph comparisons for the two column-strips kernels."""

import json
from types import SimpleNamespace

import numpy as np
import torch
from bench import HERE, ROUNDS, SEED, baseline, capture, compare, persistent


def case(tokens, name, checkpoint, dense, stream):
    fixture = compare.REPLAYS / (compare.CASES[name] + ".npz")
    with np.load(fixture) as trace:
        rows = len(trace["topk_ids"])
        indices = np.arange(tokens) % rows
        ids, weights = [
            torch.from_numpy(trace[key][indices]).cuda()
            for key in ("topk_ids", "topk_weights")
        ]
    generator = torch.Generator(device="cuda").manual_seed(tokens + 2003)
    x = torch.randn(
        tokens, compare.H, generator=generator, device="cuda", dtype=torch.bfloat16
    )
    gpu = (x, *checkpoint, weights, ids)
    static = (*checkpoint[:4], persistent.prepare_palette(*checkpoint[4:]))
    graphs = {
        "baseline": capture(baseline, gpu, [checkpoint], stream, False),
        "persistent": capture(persistent, gpu, [static], stream, False),
    }
    original = ids.clone(), weights.clone()
    errors = {}
    for state in ("changed", "original"):
        ids.copy_((original[0] + 1) % compare.E if state == "changed" else original[0])
        weights.copy_(original[1].flip(1) if state == "changed" else original[1])
        expected = compare.reference(gpu, dense)
        outputs = []
        for graph, buffers in graphs.values():
            out = buffers[0][-1]
            out.fill_(float("nan"))
            graph.replay()
            outputs.append(out)
        assert torch.equal(*outputs)
        errors[state] = compare.check(outputs[0], expected)
    launches = {k: g.replay for k, (g, _) in graphs.items()}
    for _ in range(4):
        for replay in launches.values():
            replay()
    seed = SEED + tokens + int(name == "p8h")
    report = compare.measure(launches, stream, ROUNDS, 1, seed, 1)
    comparison = compare.compare(report, "baseline", "persistent")
    # Resample adjacent order-balanced pairs together.
    times = report["samples_us"]
    delta = np.array(times["baseline"]) - np.array(times["persistent"])
    pairs = delta.reshape(-1, 2)
    draws = np.random.default_rng(seed).integers(len(pairs), size=(10000, len(pairs)))
    medians = np.median(pairs[draws], axis=(1, 2))
    report.update(
        tokens=tokens,
        trace=fixture.stem,
        source_rows=rows,
        sha256=compare.digest(fixture),
        active=ids.unique().numel(),
        max_error=errors,
        comparison=comparison,
        seed=seed,
        paired_saving_us=float(np.median(delta)),
        paired_ci_us=np.quantile(medians, [0.025, 0.975]).tolist(),
    )
    print(
        tokens,
        name,
        report["median_us"],
        comparison,
        report["paired_ci_us"],
        flush=True,
    )
    return report


def main():
    report = {
        "software": compare.metadata(SimpleNamespace(variants=[])),
        "sources": {p.name: compare.digest(p) for p in HERE.glob("*.py")},
        "rounds": ROUNDS,
        "cases": {},
    }
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        stream = torch.cuda.current_stream()
        checkpoint = compare.tensors()
        dense = compare.expand(checkpoint)
        for tokens in (1024, 2048, 8192):
            for name in ("p8k", "p8h"):
                report["cases"][f"{tokens}-{name}"] = case(
                    tokens, name, checkpoint, dense, stream
                )
                (HERE / "large.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
