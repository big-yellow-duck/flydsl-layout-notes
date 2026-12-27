"""Replay fixed Qwen4 inputs with a shape-only choice of standalone lesson."""

import argparse
import csv
import json
import sys
from functools import cache
from pathlib import Path

import compare
import torch

# Choose before capture. The selected module rebuilds the worklist on the GPU
# from the IDs of the current invocation, including on every graph replay.
POLICY = (
    (3, "decode/small/07"),
    (12, "decode/small/08"),
    (128, "decode/batched/07"),
    (512, "decode/batched/09"),
    (1536, "prefil/medium/06"),
    (None, "prefil/10"),
)


def choose(tokens):
    if tokens < 0:
        raise ValueError("Token count must be nonnegative")
    return next(label for end, label in POLICY if end is None or tokens <= end)


@cache
def solution(tokens_label):
    return compare.load(tokens_label)


def build(tokens, labels):
    module = solution(choose(tokens))
    return {
        label: module if label == "selected" else solution(label)
        for label in labels
        if label not in ("bf16", "triton")
    }


def suite(key):
    folder = compare.REPLAYS.parent / key
    with (folder / "manifest.csv").open() as f:
        for row in csv.DictReader(f):
            path = row["case"]
            if key != "queue1":
                path = f"../{key}/{path}"
            yield path, row


def report(args):
    return {
        "args": {k: v for k, v in vars(args).items() if k not in ("output", "resume")},
        "policy": POLICY,
        "software": {
            **compare.metadata(args),
            "replay": compare.digest(Path(__file__)),
            "driver": compare.digest(Path(sys.argv[0])),
        },
        "sources": {
            label: compare.digest(compare.module_path(label)) for _, label in POLICY
        },
    }


def save(data, path):
    serialized = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if path:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(serialized)
        tmp.replace(path)
    else:
        print(serialized, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--seed", type=int, default=8013)
    parser.add_argument("--repeats", type=int)
    parser.add_argument(
        "--suite", choices=["queue1", "small", "int4", "all"], default="queue1"
    )
    parser.add_argument("--with-vllm", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed cases only when metadata and input hashes match",
    )
    args = parser.parse_args()
    if args.resume and args.output is None:
        parser.error("--resume requires --output")
    if (
        args.rounds < 2
        or args.rounds % 2
        or (args.repeats is not None and args.repeats < 1)
    ):
        parser.error("Use a positive even number of rounds and a positive repeat count")
    args.profile, args.quick, args.hot = 0, False, False
    args.variants = ["bf16", "triton", "selected"] if args.with_vllm else ["selected"]
    data = report(args)
    data["cases"] = {}
    suites = ("queue1", "small", "int4") if args.suite == "all" else [args.suite]
    if args.resume and args.output.exists():
        existing = json.loads(args.output.read_text())
        saved = existing.pop("cases")
        if existing != json.loads(
            json.dumps({k: v for k, v in data.items() if k != "cases"})
        ):
            parser.error("Settings, software or source differs from the saved run")
        cases = {name: row for key in suites for name, row in suite(key)}
        for name, result in saved.items():
            path = compare.REPLAYS / (name + ".npz")
            if name not in cases or compare.digest(path) != result["sha256"]:
                parser.error(f"Fixture changed for {name}")
            row = cases[name]
            if (
                result["domain"] != row["domain"]
                or result["tokens"] != int(row["m"])
                or any(result[k] != int(row[k]) for k in ("active", "peak"))
            ):
                parser.error(f"Manifest changed for {name}")
        data["cases"].update(saved)
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        ckpt = compare.tensors()
        dense = compare.expand(ckpt)
        for key in suites:
            for name, row in suite(key):
                if name in data["cases"]:
                    continue
                t = int(row["m"])
                modules = build(t, args.variants)
                trial = compare.run_case(name, args, ckpt, modules, dense)
                assert trial["tokens"] == t
                for field in ("peak", "active"):
                    assert trial[field] == int(row[field])
                trial.update(lesson=choose(t), suite=key, domain=row["domain"])
                trial["comparisons"] = [
                    compare.compare(trial, n, "selected") for n in args.variants[:-1]
                ]
                data["cases"][name] = trial
                if args.output:
                    save(data, args.output)
    if not args.output:
        save(data, None)


if __name__ == "__main__":
    main()
