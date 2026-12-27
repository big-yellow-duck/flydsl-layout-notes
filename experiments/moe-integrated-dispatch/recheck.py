"""Repeat both precisions wherever a recorded median changed by over two percent."""

import argparse
import json
from pathlib import Path

import integration as env
import torch
from integration import compare
from replay_dispatch import fixed_case, fixtures


def flagged(data):
    for key, record in data["cases"].items():
        for kind in env.KINDS:
            times = record[kind]["median_us"]
            if abs(times["integrated"] / times["original"] - 1) > 0.02:
                yield key
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    first = json.loads(args.paired.read_text())
    keys = set(flagged(first))
    result = env.report(__file__)
    result.update(paired=compare.digest(args.paired), rounds=48, seed=13141, cases={})
    assert result["sources"] == first["sources"]
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        checkpoint = compare.tensors()
        dense = compare.expand(checkpoint)
        for i, (key, name, tokens) in enumerate(fixtures()):
            if key in keys:
                result["cases"][key] = fixed_case(
                    name,
                    tokens,
                    checkpoint,
                    dense,
                    result["rounds"],
                    result["seed"] + i,
                )
    assert set(result["cases"]) == keys
    env.save(args.output, result)


if __name__ == "__main__":
    main()
