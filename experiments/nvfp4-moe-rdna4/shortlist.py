"""Combine the measured stages, then compare complete graphs with held-back repeats."""

import argparse
import random
from pathlib import Path

import torch
from common import RESULTS, SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from rank import Study, canonical, dependencies, projections, unique
from tune import best, rows, variants

STAGES = (
    "core",
    "issue",
    "geometry",
    "group",
    "pipeline",
    "wide",
    "cluster",
    "stripes",
)
LAYERS = ("rank", "fan-full", "hints", "reverse", "windows")


def specialist(plans, m):
    return [p for p in plans if p[2] == (m <= 16)]


def needed(plans, m):
    yield plans[0]
    domain = specialist(plans, m)
    if domain:
        yield domain[0]


def with_buffers(op, hint, scale):
    r, chunk, lanes, key = op
    if chunk > 2 or not (key < 0 or (r == 0 and key > 0)):
        return op
    policy = ((abs(key) - 1) % 1024) | 1
    code = policy + 1 + 1024 * hint + 8192 * scale
    return (r, chunk, lanes, (-code if key < 0 else code))


def panel_policy(op, hint, scale):
    if len(op) != 7 or op[5] & 64:
        return op
    return *op[:5], (op[5] % (1 << 30)) + (hint << 30) + (scale << 33), op[6]


def sorted_down(op, enabled):
    if len(op) != 7 or (op[5] >> 18) % 8:
        return op
    return *op[:5], (op[5] & ~(1 << 17)) + (int(enabled) << 17), op[6]


def window(op, n, parts):
    if len(op) != 7 or n % (parts * op[1]):
        return op
    return *op[:5], (op[5] & ~(63 << 21)) + (parts << 21), op[6]


class Search:
    def __init__(self, path):
        self.full = {name: best([path[name]]) for name in LAYERS}
        self.stages = {name: projections([path[name]]) for name in STAGES}
        self.combined = projections([path[k] for k in STAGES if k != "stripes"])
        self.first = Study(path)

    def small(self, model, m):
        ranking = self.full["rank"][model, m]
        yield from ranking[:5]
        yield from specialist(ranking, m)[:3]
        if m <= 16:
            choices = self.full["fan-full"][model, min(8, m)]
            yield from choices[:7]
            hinted = self.full["hints"][model, 1]
            yield from hinted[:5]
            gs = unique((g for g, d, _, _ in hinted if g[-1] < 0), 5)
            ds = unique((d for g, d, _, _ in hinted if d[0] == 0 and d[-1] > 0), 5)
            for g in gs:
                for d in ds:
                    yield g, d, True, 0
            for g, d, direct, p in choices[:4]:
                if not direct:
                    continue
                for hint, scale in ((3, 3), (5, 5), (3, 0), (1, 1)):
                    yield (
                        with_buffers(g, hint, scale),
                        with_buffers(d, hint, scale),
                        True,
                        p,
                    )
                for gate in gs[:2]:
                    yield gate, d, True, p
                for down in ds[:2]:
                    yield g, down, True, p
        if 8 <= m <= 32:
            finish = next(self.first.finishes(model, m))
            short = [p for p in ranking if p[2]]
            group = [p for p in ranking if not p[2]]
            for choices in (short, group):
                gates = unique((p[0] for p in choices), 3)
                downs = unique((p[1] for p in choices), 3)
                for g in gates:
                    for d in downs:
                        yield g, d, g[0] == 1, finish

    def medium(self, model, m, side):
        key = (model, max(128, m), side)
        stripes = self.stages["stripes"].get(key, [])
        yield from stripes[:6]
        # Keep representatives with both activation orders and both reduction paths.
        for mask in (1, 4, 16):
            yield from [cfg for cfg in stripes if (cfg[1] - 100) // 4 & mask][:1]
        yield from self.first.projections.get((model, m, side), [])[:3]

    def large(self, model, m, side):
        key = (model, max(512, m), side)
        yield from self.combined.get(key, [])[:5]
        for name in STAGES:
            if name == "stripes":
                continue
            yield from self.stages[name].get(key, [])[:1]
        if m < 512:
            return
        j = int(side == "down")
        for name in ("hints", "reverse", "windows"):
            family = self.full[name].get((model, m), [])
            yield from unique((p[j] for p in family), 2 if name == "hints" else 1)

    def stage(self, model, m, side):
        if m <= 1024:
            yield from self.medium(model, m, side)
        if m >= 256:
            yield from self.large(model, m, side)

    def candidates(self, model, m):
        if m <= 32:
            yield from self.small(model, m)
        if m < 32:
            return
        ranking = self.full["rank"][model, m]
        yield from ranking[:4]
        domain = [p for p in ranking if not p[2]]
        yield from domain[:2]
        if not domain:
            return
        h = SHAPES[model][0]
        base_g, base_d, _, original = domain[0]
        post = next(self.first.finishes(model, m))
        for name in ("reverse", "windows", "hints"):
            yield from self.full[name].get((model, m), [])[:3]
        gs = list(dict.fromkeys(self.stage(model, m, "gate")))
        ds = list(dict.fromkeys(self.stage(model, m, "down")))
        for g in gs:
            yield g, base_d, False, original
        for d in ds:
            yield base_g, d, False, original
        for g in gs[:2]:
            for d in ds[:2]:
                yield g, d, False, post
        if m >= 256:
            a, b = (next(self.large(model, m, s)) for s in ("gate", "down"))
            yield a, b, False, post
            for hint, scale in ((5, 5), (3, 3), (5, 0), (2, 0)):
                alt_g = panel_policy(a, hint, scale)
                alt_d = panel_policy(b, hint, scale)
                yield alt_g, alt_d, False, post
                yield a, sorted_down(alt_d, True), False, post
                yield (
                    panel_policy(base_g, hint, scale),
                    panel_policy(base_d, hint, scale),
                    False,
                    original,
                )
            for red in self.first.finishes(model, m):
                yield a, b, False, red
        if m >= 2048:
            # Near 32 MiB of BF16 contributions for one sweep of output channels.
            for g, d, _, p in self.full["windows"][model, m][:2]:
                yield g, sorted_down(d, True), False, p
                for hint in (1, 3, 5):
                    yield g, panel_policy(d, hint, hint), False, p
                width = (d[5] >> 21) % 64 or 1
                if width > 1:
                    for other in ds[:3]:
                        yield g, window(other, h, width), False, p
                        yield gs[0], window(other, h, width), False, p

    def combine(self, model, m, first):
        yield from first[:5]
        yield from needed(self.full["rank"][model, m], m)
        yield from specialist(first, m)[:3]
        h = SHAPES[model][0]
        for direct in (True, False):
            found = [p for p in first if p[2] == direct]
            if not found or (direct and m > 32):
                continue
            g0, d0, _, p0 = found[0]
            gs = unique((p[0] for p in found), 4)
            ds = unique((p[1] for p in found), 4)
            for g in gs:
                for d in ds:
                    yield g, d, direct, p0
            for p in self.first.finishes(model, m):
                yield g0, d0, direct, p
            if not direct and len(d0) == 7:
                for d in ds[:2]:
                    yield g0, sorted_down(d, True), False, p0
                    yield g0, sorted_down(d, False), False, p0
                if m >= 2048:
                    w = self.full["windows"][model, m][0]
                    count = (w[1][5] >> 21) % 64 if len(w[1]) == 7 else 0
                    if count > 1:
                        for d in ds[:2]:
                            yield g0, window(d, h, count), False, w[3]
                            yield (
                                g0,
                                sorted_down(window(d, h, count), True),
                                False,
                                w[3],
                            )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--first", type=Path)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument(
        "--ms", nargs="+", type=int, default=[1 << j for j in range(14)]
    )
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--time-us", type=int, default=3700)
    args = parser.parse_args()
    paths = dependencies() | {n: RESULTS / f"{n}.jsonl" for n in (*STAGES, *LAYERS)}
    if args.first:
        paths["first"] = args.first
    first = best([args.first]) if args.first else {}
    search = Search(paths)
    mod = load(args.source)
    header = {
        "device": device(),
        "source": digest(args.source),
        "driver": digest(__file__),
        "trials": {k: digest(p) for k, p in paths.items()},
        "mib": 256,
        "rounds": args.rounds,
        "time_us": args.time_us,
    }
    done = set()
    if args.out.is_file():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, header)
    for model in args.models:
        for m in args.ms:
            if (model, m) in done:
                continue
            case = matched_inputs(model, m, mib=256)
            assert case[-2] == samples(model, m)["counts"]
            opts = (
                search.combine(model, m, first[model, m])
                if first
                else search.candidates(model, m)
            )
            choices = list(dict.fromkeys(map(canonical, opts)))
            random.Random(case[-1]).shuffle(choices)
            record = variants(mod, model, m, case, choices, args.rounds, args.time_us)
            append(args.out, record)
            del case


if __name__ == "__main__":
    main()
