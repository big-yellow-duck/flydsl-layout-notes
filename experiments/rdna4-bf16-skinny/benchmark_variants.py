"""Check complete BF16 outputs and time all finalists against the same inputs."""

import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import bench
import torch
from configs import current
from kernel import Config
from timing import race
from variant_selector import select_config
from variants import FAMILIES, launch

ROOT = Path(__file__).resolve().parent
KIND = {cls: name for name, cls in FAMILIES.items()}


def original():
    table = {}
    with (ROOT / "winners.csv").open() as f:
        for r in csv.DictReader(f):
            key = tuple(int(r.pop(axis)) for axis in ("m", "n", "k"))
            table[key] = Config(**{name: int(value) for name, value in r.items()})
    return table


def describe(cfg):
    return {"kernel": KIND[type(cfg)], **asdict(cfg)}


def plan_from_table():
    cases = {}
    with (ROOT / "baseline.csv").open() as f:
        for r in csv.DictReader(f):
            m, n, k = (int(r[axis]) for axis in ("m", "n", "k"))
            selected = [
                select_config(m, n, k, reuse_weights=hot) for hot in (False, True)
            ]
            cases[int(r["id"]), m] = list(
                dict.fromkeys(c for c in selected if c is not None)
            )
    return cases


def read_plan(path):
    cases = {}
    for r in json.loads(path.read_text()):
        shortlist = []
        for cfg in r["candidates"]:
            cls = FAMILIES[cfg.pop("kernel")]
            shortlist.append(cls(**cfg))
        cases[r["id"], r["m"]] = shortlist
    return cases


def errors(graphs, x, w):
    m, k = x.shape
    n = len(w)
    # Compare every 256-row chunk against the original linear operator.
    # Also sample across the full width against a separate FP32 product.
    cols = torch.linspace(0, n - 1, steps=min(n, 64), device=x.device).long()
    ref = x.float() @ w.index_select(0, cols).float().T
    result = {}
    for key, (graph, y) in graphs.items():
        if y.shape != (m, n) or y.dtype != x.dtype or not y.is_contiguous():
            raise AssertionError((key, y.shape, y.dtype, y.stride()))
        y.fill_(float("nan"))
        graph.replay()
        worst = torch.zeros((), device=x.device)
        if key != "vllm":
            for start in range(0, m, 256):
                part = graphs["vllm"][1][start : start + 256].float()
                diff = y[start : start + 256].float() - part
                worst = torch.maximum(worst, diff.norm() / part.norm())
        sampled = (ref - y.index_select(1, cols).float()).norm() / ref.norm()
        result[key] = [float(worst), float(sampled)]
        if not (worst < 0.006 and sampled < 0.003):
            raise AssertionError((key, m, n, k, result))
    return result


def compare(sid, m, w, fn, old, candidates, evict, rounds, seed):
    n, k = w.shape
    gen = torch.Generator(device=w.device).manual_seed(seed + m + 10000 * bench.gpu)
    x = torch.randn(m, k, device=w.device, dtype=w.dtype, generator=gen)
    prev = old or current(m, n, k)
    configs = {"previous": prev}
    for cfg in dict.fromkeys(candidates):
        if cfg != prev:
            configs[f"trial{len(configs)}"] = cfg
    graphs = {"vllm": bench.capture(lambda: fn(x))}
    for key, cfg in configs.items():
        graphs[key] = bench.capture(lambda cfg=cfg: launch(x, w, cfg))
    checks = errors(graphs, x, w)
    repeated, first = race(graphs, evict, rounds)
    return {
        "id": sid,
        "gpu": bench.gpu,
        "m": m,
        "n": n,
        "k": k,
        "prior_route": old is not None,
        "config": {key: describe(c) for key, c in configs.items()},
        "errors": checks,
        "repeat": repeated,
        "first": first,
    }


def run(cases, tag="final", rounds=24, seed=4240781):
    path = Path(f"{tag}-{bench.gpu}.jsonl")
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["id"], r["m"]))
    prev = original()
    groups = defaultdict(list)
    for sid, m in cases:
        if (sid, m) not in done:
            groups[sid].append(m)
    with torch.inference_mode(), bench.set_current_vllm_config(bench.VllmConfig()):
        evict = torch.zeros(64 * 1024 * 1024, device="cuda")
        for sid in sorted(groups, reverse=bool(bench.gpu)):
            _, n, k = bench.shapes[sid]
            w, fn = bench.setup(sid, n, k)
            for m in sorted(groups[sid]):
                result = compare(
                    sid,
                    m,
                    w,
                    fn,
                    prev.get((m, n, k)),
                    cases[sid, m],
                    evict,
                    rounds,
                    seed,
                )
                with path.open("a") as f:
                    print(
                        json.dumps(result, separators=(",", ":"), allow_nan=False),
                        file=f,
                    )
                print(
                    tag,
                    sid,
                    m,
                    [round(st.median(v), 2) for v in result["repeat"].values()],
                    [round(st.median(v), 2) for v in result["first"].values()],
                    flush=True,
                )
            del w, fn


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--plan",
        type=Path,
        help="Optional JSON shortlist. Defaults to both published routes.",
    )
    p.add_argument("--tag", default="final")
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--seed", type=int, default=4240781)
    args = p.parse_args()
    run(
        read_plan(args.plan) if args.plan else plan_from_table(),
        args.tag,
        args.rounds,
        args.seed,
    )
