"""Fixed 8x512 FP8 panels with an exact rotated decoder and WMMA schedules."""

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

import flydsl
import torch
from adaptive import ROTATED_LAYOUT, matmul_fp8
from once import (
    ALL_M,
    PROTOCOL_WEIGHTS,
    REVISION,
    ROTATION,
    SNAPSHOT,
    OncePrepared,
    compare,
    evaluate,
    pack_once,
    projection,
)

RESULTS = Path(__file__).resolve().parent / "results" / "rotation"
ORDERS = ("even", "late", "post", "word")
REUSE = ("double", "reuse512", "reuse512pad", "reuse512n64", "group1", "group8")
COMPACT = ("k8", "reuse512k8", "reuse512padk8", "reuse512n64k8")
SEEDS = (1481, 4703, 8791)
# Up to four alternatives versus plain and three versus rotated, both directions.
TESTS = 2 * 7 * len(ALL_M) * len(PROTOCOL_WEIGHTS)


@dataclass(frozen=True, eq=False)
class Packed(OncePrepared):
    variant: str

    def schedule(self, m):
        tile = super().schedule(m)
        v = self.variant.removeprefix("plain-")
        if tile.dot or v in ("plain", "rotated"):
            return tile
        if v in ORDERS:
            return replace(tile, overlap=True, decode_order=v)
        if tile.name != "tall":
            return tile
        if v == "k8":
            return replace(tile, decode_order="k8")
        if v == "double":
            return replace(tile, stage_k=32, lds_buffer_stages=2)
        if v in ("group1", "group8"):
            blocks = (m + 255) // 256
            group = 1 if v == "group1" else (8 if blocks % 8 == 0 else tile.group_m)
            return replace(tile, group_m=group)
        if m % 512:
            return tile
        # Reuse each panel across twice the output rows. Narrow K to halve
        # the LDS footprint of each row and fit the workgroup in 64 KiB.
        blocks = m // 512
        narrow = v.startswith("reuse512n64")
        return replace(
            tile,
            name=v,
            block_m=512,
            block_n=64 if narrow else 128,
            stage_k=32,
            waves_m=8,
            waves_n=1 if narrow else 2,
            group_m=4 if blocks % 4 == 0 else 2 if blocks % 2 == 0 else 1,
            lds_mode="padding" if v.startswith("reuse512pad") else "swizzle",
            decode_order="k8" if v.endswith("k8") else "even",
        )


def prepare_fixed(b, variant="plain"):
    if variant not in ("plain", "plain-group1", "rotated", *ORDERS, *REUSE, *COMPACT):
        raise ValueError(f"unknown fixed panel variant {variant!r}")
    w = pack_once(
        b, "8x512" if variant in ("plain", "plain-group1") else ROTATED_LAYOUT
    )
    return Packed(w.data, w.n, w.k, w.layout, variant)


def candidates(m, reference):
    yield "plain"
    yield "rotated"
    tile = reference.schedule(m)
    if not tile.dot:
        for v in ORDERS:
            if v != "even" or not tile.overlap:
                yield v
    if tile.name == "tall":
        for v in REUSE:
            if replace(reference, variant=v).schedule(m) != tile:
                yield v


def finalists(tile):
    labels = ["plain", "rotated"]
    if tile.dot:
        return labels
    if tile.name == "tall":
        labels.append("late")
        if tile.group_m > 1:
            labels.extend(["plain-group1", "group1"])
    elif tile.split_k > 1:
        labels.append("late" if tile.block_m > 16 else "word")
    else:
        labels.append("post")
    return labels


def run(key, screen, compact):
    weights = [projection(key, SNAPSHOT, i) for i in range(ROTATION)]
    packed = {
        v: [prepare_fixed(b, v) for b, _ in weights] for v in ("plain", "rotated")
    }
    shape = weights[0][0].shape
    record = {
        "shape": list(shape),
        "device": torch.cuda.get_device_name(),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "flydsl": flydsl.__version__,
        "revision": REVISION,
        "rotation": ROTATION,
        "cases": {},
    }
    if screen:
        sizes = (1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
        record["seeds"] = [881]
    else:
        sizes = ALL_M
        record["seeds"] = SEEDS
        record["tests"] = TESTS
    tag = "screen" if screen else "test"
    if compact:
        sizes = (512, 1024)
        tag = "compact"
    for m in sizes:
        labels = (
            list(candidates(m, packed["rotated"][0]))
            if screen
            else finalists(packed["rotated"][0].schedule(m))
        )
        if compact:
            labels = ["plain", "rotated", *COMPACT]
        paths = {
            v: (
                matmul_fp8,
                [
                    replace(w, variant=v)
                    for w in packed[
                        "plain" if v in ("plain", "plain-group1") else "rotated"
                    ]
                ],
            )
            for v in labels
        }
        print("compile", key, m, labels, flush=True)
        row = evaluate(weights, paths, m, not screen, seeds=SEEDS)
        row["tiles"] = {v: vars(ws[0].schedule(m)) for v, (_, ws) in paths.items()}
        if not screen:
            row["comparisons"] = {
                f"{x}/{y}": compare(row["samples_us"], x, y, TESTS)
                for baseline in ("plain", "rotated")
                for v in labels[labels.index(baseline) + 1 :]
                for x, y in ((baseline, v), (v, baseline))
            }
        record["cases"][m] = row
        us = row["us"]
        print(
            "timing",
            key,
            m,
            round(us["plain"], 1),
            {v: round(us["plain"] / t, 3) for v, t in us.items()},
            flush=True,
        )
        (RESULTS / f"{key}-{tag}.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", action="store_true")
    parser.add_argument(
        "--cases", nargs="+", choices=PROTOCOL_WEIGHTS, default=list(PROTOCOL_WEIGHTS)
    )
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    RESULTS.mkdir(exist_ok=True, parents=True)
    for key in args.cases:
        run(key, args.screen or args.compact, args.compact)
