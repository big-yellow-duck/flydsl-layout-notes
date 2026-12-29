"""Challenge experimental K and LDS layouts on odd batches with invalid slots."""

import argparse
from pathlib import Path

import torch
from common import (
    MOE,
    RESULTS,
    append,
    device,
    digest,
    error,
    lesson,
    load,
    matched_inputs,
)
from compare import reference
from rowfusion import safe
from tune import rows


def proposals(model):
    gate = (64, 64, 128, 16, 16, 4612, 1)
    down = (64, 128, 64, 32, 32, 4868, 1)
    for a, b in ((1, 1), (2, 4), (4, 6), (5, 0), (6, 7), (0, 3)):
        u = 1 | (a << 33) | (b << 36)
        yield "planes", (*gate[:6], u), (*down[:6], u), 130
    if model == "Qwen4":
        for bk in (32, 64, 128):
            tiles = [
                tuple(r["config"])
                for r in rows(RESULTS / "rowfusion-isa.jsonl")
                if r.get("model") == model and r["config"][2] == bk and safe(r)
            ]
            if tiles:
                yield "row", tiles[0], down, 130
                yield "row", tiles[-1], down, 130
    if model in ("Gemma4", "Qwen3.8"):
        for k in [128, 256] if model == "Gemma4" else [256]:
            for flags in (4612, 4868 | (1 << 17), 4868 | (1 << 17) | (4 << 21)):
                yield "residue", gate, (64, 64, k, 16, 16, flags, 1), 130


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    assert not args.out.exists()
    mod, oracle = load(args.source), lesson(MOE, 4)
    append(
        args.out,
        {
            "driver": digest(__file__),
            "source": digest(args.source),
            "oracle": digest(oracle.__file__),
            "device": device(),
        },
    )
    for name in ("Gemma4", "Qwen3.8", "Qwen4"):
        m = 257
        case = matched_inputs(name, m)
        x, banks, wt, ids, act, _, seed = case
        ids[0, :] = -1
        ids[40, 0] = 2048
        ids[1:58, :4] = 5
        wt[2::3, 1] *= -1
        expected = reference(case, oracle)
        for purpose, g, d, post in proposals(name):
            plan = mod.Plan(g, d, False, post)
            print(name, purpose, g, d, flush=True)
            result = mod.moe_nvfp4(x, *banks[0], wt, ids, activation=act, config=plan)
            check = error(result, expected)
            append(
                args.out,
                {
                    "model": name,
                    "m": m,
                    "seed": seed,
                    "study": purpose,
                    "gate": g,
                    "down": d,
                    "post": post,
                    "checks": check,
                },
            )
        del case, banks


if __name__ == "__main__":
    main()
