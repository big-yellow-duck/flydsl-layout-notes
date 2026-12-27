"""Tune individual FP8 strategies on fixed ordinary 8x512 panels."""

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median

import flydsl
import torch
from adaptive import Config, matmul_fp8
from grouped import Grouped, prepare_grouped
from once import ORIGINAL, REVISION, ROTATION, SNAPSHOT, compare, evaluate, projection

RESULTS = Path(__file__).resolve().parent / "results" / "strategies"
SOURCES = ("out", "qkv", "qkvz")
SEEDS = (1487, 5197, 8747)
TESTS = 4096
SCREENS = {
    "cache": (4, 16, 64, 128, 512),
    "unroll": (4, 16, 64, 128, 512),
    "prefetch": (16, 32, 64),
    "edge": (4, 32, 64, 256),
    "hybrid": (16, 32, 64, 128, 512),
    "grid": (16, 32, 64),
}


class Workspace:
    """One stream and graph per trial. No allocator or zeroing in the timed path."""

    def __init__(self, t, m, pn, device):
        self.stream = torch.cuda.current_stream(device)
        self.key = (t, m, pn, device)
        groups = ((m + t.block_m - 1) // t.block_m) * (pn // t.block_n)
        slots = groups * t.split_k * t.block_m * t.block_n
        lanes = groups * t.wave_groups_n * t.threads_per_split
        self.partials = torch.empty(slots + 16, device=device, dtype=torch.float32)
        self.counters = torch.zeros(lanes + 16, device=device, dtype=torch.int32)
        self.partials[-16:] = -777
        self.counters[-16:] = -123

    def buffers(self, t, m, pn, device):
        if self.key != (t, m, pn, device) or self.stream != torch.cuda.current_stream(
            device
        ):
            raise ValueError("rebuild the trial for this shape and stream")
        return self.partials[:-16], self.counters[:-16]

    def check(self):
        assert (self.partials[-16:] == -777).all().item()
        assert (self.counters[-16:] == -123).all().item()
        assert self.counters[:-16].count_nonzero().item() == 0


@dataclass(frozen=True, eq=False)
class Trial(Grouped):
    tile: Config
    rows: int
    workspace: Workspace | None

    def schedule(self, m):
        if m != self.rows:
            raise ValueError("trial selected for another row count")
        return self.tile


def direct(t, n=32, k=32, splits=4, groups=1):
    return replace(
        t,
        block_n=n * groups,
        wave_groups_n=groups,
        stage_k=k,
        waves_m=1,
        waves_n=1,
        operand_path="registers",
        lds_mode="none",
        lds_buffer_stages=0,
        stagger_k=0,
        overlap=False,
        split_k=splits,
    )


def candidates(family, t):
    if family == "cache":
        for a, b in ((0, 2), (2, 0), (2, 2), (0, 1), (1, 0), (0, 3)):
            yield f"a{a}b{b}", replace(t, left_cache_modifier=a, right_cache_modifier=b)
    elif family == "unroll":
        for u in (2, 4):
            yield f"u{u}", replace(t, k_unroll=u)
    elif family == "prefetch":
        for width in (16, 32):
            reg = direct(t, n=width)
            for mode in ("none", "b", "both"):
                yield f"n{width}-{mode}", replace(reg, prefetch=mode)
    elif family == "edge":
        for width in (2, 4):
            yield f"tail{width}", replace(t, tail_width=width)

    elif family == "grid":
        for n in (16, 32):
            for split in (2, 4):
                reg = direct(t, n=n, splits=split)
                yield f"block-n{n}-s{split}", reg
                yield f"grid-n{n}-s{split}", replace(reg, grid_split=True)
        if t.split_k > 1:
            yield "grid-matched", replace(t, grid_split=True)
    elif family == "hybrid":
        # Keep per-wave repeats small enough for a whole register stage.
        m = t.block_m
        if m <= 64:
            base = replace(
                t,
                block_n=32,
                waves_m=1,
                waves_n=1,
                wave_groups_n=1,
                split_k=2,
                stagger_k=0,
                overlap=False,
                lds_buffer_stages=1,
                lds_mode="swizzle",
                stage_k=32,
                operand_path="shared",
            )
        else:
            base = replace(t, stage_k=32, stagger_k=64)
        yield "lds32", base
        for side in ("a", "b"):
            for k in (16, 32):
                trial = replace(
                    base,
                    operand_path=side + "_registers",
                    stage_k=k,
                    lds_mode="baseline" if k == 16 else "swizzle",
                    overlap=side == "a" and m >= 128,
                )
                yield f"{side}{k}", trial
            if m <= 64:
                yield (
                    f"{side}64",
                    replace(base, operand_path=side + "_registers", stage_k=64),
                )
            else:
                yield f"{side}32x2", replace(trial, lds_buffer_stages=2)


def make_trial(w, t, m):
    workspace = Workspace(t, m, w.padded[0], w.data.device) if t.grid_split else None
    return Trial(w.data, w.n, w.k, w.layout, t, m, workspace)


def layers(key, suffix):
    data = []
    for i in range(ROTATION):
        b, s = projection(key, SNAPSHOT, i)
        if suffix:
            b = b[:, : suffix - 8].contiguous()
        data.append((b, s))
    return data


def timing(weights, packs, m, tiles, seeds=None, original=False):
    paths = {"base": (matmul_fp8, packs)}
    if original:
        paths["03"] = (ORIGINAL, [b for b, _ in weights])
    for label, tile in tiles.items():
        paths[label] = (matmul_fp8, [make_trial(w, tile, m) for w in packs])
    row = evaluate(weights, paths, m, seeds is not None, seeds=seeds)
    for label in tiles:
        for w in paths[label][1]:
            if w.workspace is not None:
                w.workspace.check()
    row["tiles"] = {
        label: vars(ws[0].schedule(m))
        for label, (_, ws) in paths.items()
        if label != "03"
    }
    if seeds:
        pairs = [
            (base, label) for label in tiles for base in ("base", "03") if base in paths
        ]
        for label in tiles:
            if label + "-control" in tiles:
                pairs.append((label + "-control", label))
        row["comparisons"] = {
            f"{x}/{y}": compare(row["samples_us"], x, y, TESTS)
            for base, label in pairs
            for x, y in ((base, label), (label, base))
        }
    return row


def ratios(row):
    return {
        v: median(
            x / y
            for seed in row["samples_us"]
            for x, y in zip(seed["base"], seed[v], strict=True)
        )
        for v in row["us"]
        if v != "base"
    }


def run(key, family, suffix, sizes, tag, options, seeds=None, original=False):
    weights = layers(key, suffix)
    packs = [prepare_grouped(b) for b, _ in weights]
    record = {
        "source": key,
        "family": family,
        "shape": list(weights[0][0].shape),
        "device": torch.cuda.get_device_name(),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "flydsl": flydsl.__version__,
        "revision": REVISION,
        "rotation": ROTATION,
        "seeds": seeds or (881,),
        "tests": TESTS if seeds else None,
        "cases": {},
    }
    RESULTS.mkdir(exist_ok=True, parents=True)
    target = RESULTS / f"{tag}-{key}.json"
    for m in sizes:
        t = packs[0].schedule(m)
        tiles = dict(options(m, t))
        if not tiles:
            continue
        print("compile", tag, key, m, list(tiles), flush=True)
        row = timing(weights, packs, m, tiles, seeds, original)
        record["cases"][m] = row
        print(tag, key, m, {v: round(r, 3) for v, r in ratios(row).items()}, flush=True)
        target.write_text(json.dumps(record, indent=2) + "\n")


def screen(key, family):
    for suffix in (3, 6, 7) if family == "edge" else (0,):
        tag = f"{family}{suffix}" if suffix else family
        run(
            key,
            family,
            suffix,
            SCREENS[family],
            tag,
            lambda m, t: candidates(family, t),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("families", nargs="+", choices=SCREENS)
    parser.add_argument("--cases", nargs="+", choices=SOURCES, default=["out", "qkv"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    for family in args.families:
        for key in args.cases:
            screen(key, family)
