"""Combine screened kernels, retune the complete layer and replay the best candidates."""

import argparse
import random
from collections import defaultdict
from pathlib import Path
from statistics import median

import torch
from common import RESULTS, SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from tune import best, rows, variants


def projections(paths):
    data = defaultdict(dict)
    for path in paths:
        for r in rows(path):
            if "runs" in r:
                key = r["model"], r["m"], r["stage"]
                for run in r["runs"]:
                    data[key][tuple(run["config"])] = median(run["us"])
    return {key: sorted(values, key=values.get) for key, values in data.items()}


def dependencies():
    return {
        name: RESULTS / f"{name}.jsonl"
        for name in (
            "decode",
            "prefill",
            "local",
            "tiny",
            "narrow",
            "stages",
            "core",
            "issue",
            "split",
            "wave",
            "coop",
            "dots",
            "control-tuned",
        )
    }


def unique(sequence, limit):
    return list(dict.fromkeys(sequence))[:limit]


def canonical(choice):
    """Omit scheduling fields of kernels that fusion completely removes."""
    gate, down, direct, post = choice
    encode, reduce_width = divmod(post, 256)
    token, route = divmod(encode, 32)
    if direct and gate[3] < 0:
        token = 0
    if down[0] == 0:
        reduce_width = 0
        if down[3]:
            route = 0
    if len(gate) == 7 and gate[5] & 32:
        route = 0
    if reduce_width == 8:
        reduce_width = 0
    return gate, down, direct, 256 * (token * 32 + route) + reduce_width


class Study:
    def __init__(self, paths):
        self.projections = projections(
            [paths[k] for k in ("core", "issue", "split", "wave", "coop", "dots")]
        )
        self.direct = best([paths["tiny"]])
        self.narrow = best([paths["narrow"]])
        self.first = best([paths[k] for k in ("decode", "prefill", "local")])
        self.stages = {}
        for r in rows(paths["stages"]):
            if "us" in r:
                self.stages[r["model"], r["m"], r["stage"]] = [
                    int(v) for v in sorted(r["us"], key=lambda k: median(r["us"][k]))
                ]
        self.control = {}
        for r in rows(paths["control-tuned"]):
            if "pick" in r:
                height, step = map(int, r["pick"].split("x"))
                self.control[r["model"], r["m"]] = (height, step, False)

    def finishes(self, model, m):
        size = min(
            (t for mod, t, k in self.stages if mod == model), key=lambda t: abs(t - m)
        )
        a, b, c = [self.stages[model, size, k] for k in ("token", "route", "reduce")]
        # The experimental compact field includes the two encoding schedules
        # and the reduction. Shipping presets unpack them into named fields.
        for x, y, z in [(0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 1, 1)]:
            yield ((a[x] * 32 + b[y]) * 256 + c[z])

    def options(self, model, m):
        h, i, _e, _top = SHAPES[model]
        found = self.first[model, m]
        finish = list(self.finishes(model, m))
        common = self.control[model, m]

        def apply(ranked, limit):
            for g, d, direct, post in ranked[:limit]:
                yield g, d, direct, post
                yield g, d, direct, finish[0]

        if m <= 32:
            small = self.direct[model, m]
            yield from apply(small, 8)
            extra = self.narrow.get((model, m), [])
            yield from apply(extra, 8)
            direct = [p for p in extra[:4] + small if p[2]]
            branch = [p for p in small + found if not p[2]]
            yield from apply(direct, 3)
            if m >= 8:
                yield from apply(branch, 4)
            gs = unique((g for g, d, _, _ in direct), 5)
            ds = unique((d for g, d, _, _ in direct), 5)
            for g in gs:
                for d in ds:
                    yield g, d, True, finish[0]
            if m < 32:
                return
        if 32 < m <= 128:
            direct = [p for p in self.direct[model, 32] if p[2]]
            yield from apply(direct, 4)
        yield from apply([p for p in found if not p[2]], 4)
        for red in finish:
            g, d, direct, _ = found[0]
            yield g, d, direct, red
        if m >= 256:
            yield common, common, False, finish[0]

        def stage(side):
            width = h if side == "gate" else i
            candidates = self.projections.get((model, m, side), [])
            fastest = candidates[:5]
            other = []
            if 32 <= m <= 512:
                other += unique((c for c in candidates if c[0] < 16), 2)
            if 32 <= m <= 2048:
                other += unique(
                    (c for c in candidates if len(c) == 4 and c[0] >= 16), 2
                )
            if m >= 256:
                other += [common]
                if not width % 128:
                    other += [(r, 8, False) for r in (16, 32, 48, 64)]
                other += unique((c for c in candidates if len(c) == 7), 3)
            return list(dict.fromkeys(fastest + other))

        gates, downs = stage("gate"), stage("down")
        for g in gates:
            for d in downs[:2]:
                yield g, d, False, finish[0]
        for d in downs:
            for g in gates[:2]:
                yield g, d, False, finish[0]
        for g, d in zip(gates, downs, strict=False):
            yield g, d, False, finish[0]
        for red in finish[1:]:
            yield gates[0], downs[0], False, red
            yield gates[1], downs[1], False, red


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument(
        "--ms", nargs="+", type=int, default=[1 << j for j in range(14)]
    )
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--time-us", type=int, default=3600)
    parser.add_argument("--mib", type=int, default=256)
    args = parser.parse_args()
    paths = dependencies()
    study = Study(paths)
    mod = load(args.source)
    header = {
        "device": device(),
        "source": digest(args.source),
        "driver": digest(__file__),
        "rounds": args.rounds,
        "time_us": args.time_us,
        "mib": args.mib,
        "trials": {k: digest(p) for k, p in paths.items()},
    }
    done = set()
    if args.output.is_file():
        data = rows(args.output)
        assert next(data) == header
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.output, header)
    for model in args.models:
        for m in args.ms:
            if (model, m) in done:
                continue
            case = matched_inputs(model, m, mib=args.mib)
            assert case[-2] == samples(model, m)["counts"]
            choices = list(dict.fromkeys(map(canonical, study.options(model, m))))
            random.Random(case[-1]).shuffle(choices)
            record = variants(mod, model, m, case, choices, args.rounds, args.time_us)
            append(args.output, record)
            del case


if __name__ == "__main__":
    main()
