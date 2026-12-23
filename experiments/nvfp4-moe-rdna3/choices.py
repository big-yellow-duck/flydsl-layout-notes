"""Compare the selector to other standalone FlyDSL lessons on the same inputs."""

import argparse
from pathlib import Path

import changing
import compare
import replay
import torch


def progression(args):
    """Measure the cumulative result directly without multiplying separate gains."""
    args.variants = ["01", "04", "selected"]
    args.quick, args.hot, args.profile, args.repeats = False, False, 0, None
    args.cases = list(compare.CASES)
    data = replay.report(args)
    for name in ("01", "04"):
        data["sources"][name] = compare.digest(compare.module_path(name))
    tokens = {name: int(row["m"]) for name, row in replay.suite("queue1")}
    checkpoint = compare.tensors()
    dense = compare.expand(checkpoint)
    data["cases"] = {}
    for label, name in compare.CASES.items():
        count = tokens[name]
        modules = replay.build(count, args.variants)
        trial = compare.run_case(label, args, checkpoint, modules, dense)
        assert trial["tokens"] == count
        trial["lesson"] = replay.choose(count)
        trial["comparisons"] = [
            compare.compare(trial, baseline, "selected") for baseline in ("01", "04")
        ]
        data["cases"][label] = trial
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--seed", type=int, default=6017)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--suite", choices=("changing", "progression"), default="changing"
    )
    args = parser.parse_args()
    if args.rounds < 6 or args.rounds % 6:
        parser.error("Use complete groups of six rounds")
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        if args.suite == "changing":
            # Keep the main choice last so changing.run reports its workspace
            # and pairs both alternatives against it in all six orders.
            args.variants = ["decode/batched/09", "prefil/medium/06", "selected"]
            data = changing.run(args)
            data["software"]["changing"] = compare.digest(Path(changing.__file__))
            data["selected_workspace_bytes"] = data.pop("workspace_bytes")
        else:
            data = progression(args)
    replay.save(data, args.output)


if __name__ == "__main__":
    main()
