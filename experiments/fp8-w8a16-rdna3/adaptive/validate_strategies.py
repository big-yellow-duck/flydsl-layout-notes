"""Select finalists using the short screens, then validate on independent seeds."""

import argparse
import json
from dataclasses import replace

import torch
from refine_strategies import refine
from strategies import RESULTS, SCREENS, SEEDS, SOURCES, candidates, ratios, run


def select(key, m, t):
    # Do not fit the held-out projection. Transfer the QKV choices unchanged.
    source = "qkv" if key == "qkvz" else key
    for family, sizes in SCREENS.items():
        if family == "edge" or m not in sizes:
            continue
        row = json.loads((RESULTS / f"{family}-{source}.json").read_text())["cases"][
            str(m)
        ]
        score = ratios(row)
        choices = dict(candidates(family, t))
        if family == "prefetch":
            choices = {v: c for v, c in choices.items() if c.prefetch != "none"}
        if family == "grid":
            choices = {v: c for v, c in choices.items() if c.grid_split}
        if family == "hybrid":
            choices = {
                v: c
                for v, c in choices.items()
                if c.operand_path.endswith("_registers")
            }
        winner = max(choices, key=score.get)
        cfg = choices[winner]
        yield family, cfg
        if family == "prefetch":
            yield "prefetch-control", replace(cfg, prefetch="none")
        if family == "grid":
            yield "grid-control", replace(cfg, grid_split=False)
        if family == "hybrid":
            yield "hybrid-control", replace(cfg, operand_path="shared")


def select_refined(key, m, t):
    source = "qkv" if key == "qkvz" else key
    row = json.loads((RESULTS / f"refine-{source}.json").read_text())["cases"][str(m)]
    score = ratios(row)
    choices = dict(refine(m, t))
    hybrids = [v for v, c in choices.items() if c.operand_path.endswith("_registers")]
    hybrid = choices[max(hybrids, key=score.get)]
    yield "hybrid", hybrid
    control = (
        replace(hybrid, operand_path="shared")
        if hybrid.lds_buffer_stages == 1 or m < 512
        else None
    )
    if control is not None:
        yield "hybrid-control", control
    if m <= 64:
        prefetch = [v for v, c in choices.items() if c.prefetch == "b"]
        winner = choices[max(prefetch, key=score.get)]
        yield "prefetch", winner
        yield "prefetch-control", replace(winner, prefetch="none")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=SOURCES, default=SOURCES)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--edge", action="store_true")
    mode.add_argument("--refined", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    for key in args.cases:
        if args.refined:
            run(
                key,
                "refined",
                0,
                (16, 32, 64, 512),
                "test-refined",
                lambda m, t, key=key: select_refined(key, m, t),
                (2017, 4447, 9587),
                True,
            )
        elif args.edge:
            for suffix in (3, 6, 7):
                tag = f"edge{suffix}"
                run(
                    key,
                    tag,
                    suffix,
                    SCREENS["edge"],
                    "test-" + tag,
                    lambda m, t: candidates("edge", t),
                    SEEDS,
                )
        else:
            run(
                key,
                "finalists",
                0,
                (4, 16, 32, 64, 128, 512),
                "test",
                lambda m, t, key=key: select(key, m, t),
                SEEDS,
                True,
            )
