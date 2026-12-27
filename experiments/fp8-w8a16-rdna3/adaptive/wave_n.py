"""Group independent output columns over one fixed 8x512 weight buffer."""

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

import flydsl
import torch
from adaptive import Config, matmul_fp8
from once import (
    ALL_M,
    PROTOCOL_WEIGHTS,
    REVISION,
    ROTATION,
    SNAPSHOT,
    compare,
    evaluate,
    projection,
)
from rotation import Packed, prepare_fixed

RESULTS = Path(__file__).resolve().parent / "results" / "wave-n"
SEEDS = (3221, 5743, 9929)
SIZES = tuple(m for m in ALL_M if m > 8)
# At most eight alternatives vs two controls, plus two matched group
# comparisons per case, in both directions.
TESTS = 2 * (2 * 8 + 2) * len(SIZES) * len(PROTOCOL_WEIGHTS)


@dataclass(frozen=True, eq=False)
class Trial(Packed):
    """Bind a benchmark launch to the tile it was selected for."""

    tile: Config
    rows: int

    def schedule(self, m):
        if m != self.rows:
            raise ValueError(
                "select a new trial for this M using the same prepared weights"
            )
        return self.tile


def schedules(tile):
    """BLOCK_N is physical. Each N group computes BLOCK_N / wave_groups_n."""
    small = tile.block_m <= 64
    if small:
        # Each K partition of a group owns one wave. Match the baseline
        # partitioning for direct loads and include a no-split control.
        for groups in (1, 2, 4):
            if tile.split_k * groups > 8:
                continue
            yield replace(
                tile,
                name=f"reg{groups}",
                block_n=16 * groups,
                wave_groups_n=groups,
                waves_m=1,
                waves_n=1,
                operand_path="registers",
                lds_mode="none",
                lds_buffer_stages=0,
                stagger_k=0,
                overlap=False,
                stage_k=tile.stage_k,
            )
        if tile.split_k > 1:
            yield replace(
                tile,
                name="reg2-full",
                block_n=32,
                wave_groups_n=2,
                split_k=1,
                operand_path="registers",
                lds_mode="none",
                lds_buffer_stages=0,
                stagger_k=0,
                overlap=False,
                stage_k=64,
            )
        for groups, path in ((1, "private"), (2, "private"), (2, "shared")):
            # Eight private panels and 32 KiB of split scratch require K16 at M64.
            k = (
                16
                if tile.name == "split64" and path == "private"
                else 32
                if tile.split_k > 1
                else 64
            )
            yield replace(
                tile,
                name=f"{path}{groups}",
                block_n=16 * groups,
                wave_groups_n=groups,
                waves_m=1,
                waves_n=1,
                operand_path=path,
                lds_mode="baseline" if k == 16 else "swizzle",
                lds_buffer_stages=1,
                stage_k=k,
                stagger_k=0,
            )
        if tile.waves_n != 2:
            return
    # Preserve the physical block and the total number of waves. A is
    # distributed over the block. Each group stages and decodes its own B.
    yield replace(tile, name="coop2", wave_groups_n=2, waves_n=1)
    if tile.waves_m == 4:
        yield replace(tile, name="coop4", wave_groups_n=4, waves_m=2, waves_n=1)
    # Fit two private activation panels by halving K. Control for that change.
    half = replace(tile, stage_k=tile.stage_k // 2)
    yield replace(half, name="half1")
    yield replace(half, name="half2", wave_groups_n=2, waves_n=1)
    yield replace(
        half, name="private-half2", wave_groups_n=2, waves_n=1, operand_path="private"
    )


def trials(packed, m):
    tile = packed.schedule(m)
    pn, pk = packed.padded
    if tile.dot or pn % 128 or pk % 512:
        return {}
    return {
        cfg.name: cfg
        for cfg in schedules(tile)
        if cfg.operand_path != "registers" or pk == packed.k
    }


def tuning(packed, m):
    tile = packed.schedule(m)
    if m <= 64:
        # Match the baseline K64 or shorten the unroll. Keep at most eight waves.
        reg = trials(packed, m)["reg2"]
        for split in (1, 2, 4):
            for k in (32, 64):
                if split == reg.split_k and k == reg.stage_k:
                    continue
                yield replace(reg, name=f"reg2-s{split}-k{k}", split_k=split, stage_k=k)
        for split in (2, 4):
            yield replace(
                reg, name=f"reg2-n32-s{split}", block_n=64, split_k=split, stage_k=32
            )
    else:
        # Widen N with additional groups sharing the same 256x64 A tile.
        for groups in (2, 4):
            yield replace(
                tile,
                name=f"wide{groups}",
                block_n=256,
                waves_n=4 // groups,
                wave_groups_n=groups,
            )


def matched(packed, m):
    """Hold K partitioning, columns per wave and decode order constant."""
    reg = trials(packed, m)["reg2"]
    return {
        f"{prefix}reg{groups}-n32-s4": replace(
            reg,
            name=f"reg{groups}-n32-s4",
            block_n=32 * groups,
            wave_groups_n=groups,
            stage_k=32,
            split_k=4,
        )
        for groups in (1, 2)
        for prefix in ("", "plain-")
    }


def finalists(packed, m):
    choices = trials(packed, m)
    selected = {
        name: tile
        for name, tile in choices.items()
        if name in ("reg1", "reg2", "private1", "private2", "coop2", "coop4")
    }
    for name in ("coop2", "coop4"):
        if name in choices:
            selected["plain-" + name] = choices[name]
    if 16 < m <= 64:
        selected.update(
            (t.name, t)
            for t in tuning(packed, m)
            if t.name in ("reg2-n32-s4", "reg2-s2-k32")
        )
    assert len(selected) <= 8
    return selected


def comparisons(samples, tiles):
    pairs = [(base, v) for base in ("plain", "rotated") for v in tiles]
    for a, b in (
        ("reg1", "reg2"),
        ("private1", "private2"),
        ("reg1-n32-s4", "reg2-n32-s4"),
        ("plain-reg1-n32-s4", "plain-reg2-n32-s4"),
        ("plain-reg2-n32-s4", "reg2-n32-s4"),
    ):
        if a in tiles and b in tiles:
            pairs.append((a, b))
    return {
        f"{x}/{y}": compare(samples, x, y, TESTS)
        for a, b in pairs
        for x, y in ((a, b), (b, a))
    }


def run(key, screen, tune, match):
    weights = [projection(key, SNAPSHOT, i) for i in range(ROTATION)]
    packs = {v: [prepare_fixed(b, v) for b, _ in weights] for v in ("plain", "rotated")}
    seeds = (881,) if screen else SEEDS
    if match:
        seeds = (3761, 6121, 8447)
    record = {
        "shape": list(weights[0][0].shape),
        "device": torch.cuda.get_device_name(),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "flydsl": flydsl.__version__,
        "revision": REVISION,
        "rotation": ROTATION,
        "seeds": seeds,
        "tests": None if screen else TESTS,
        "cases": {},
    }
    tag = "screen" if screen else "test"
    sizes = (16, 32, 64, 128, 256, 512, 2048) if screen else SIZES
    if tune:
        sizes = (32, 64, 512, 2048)
        tag = "tune"
    if match:
        sizes = (33, 40, 48, 56, 64)
        tag = "matched"
    for m in sizes:
        paths = {v: (matmul_fp8, ws) for v, ws in packs.items()}
        tiles = trials(packs["rotated"][0], m)
        if tune:
            tiles = {
                k: t
                for k, t in tiles.items()
                if k in ("reg1", "reg2", "coop2", "coop4")
            }
            tiles.update((t.name, t) for t in tuning(packs["rotated"][0], m))
        if not screen:
            tiles = (matched if match else finalists)(packs["rotated"][0], m)
        for name, tile in tiles.items():
            source = "plain" if name.startswith("plain-") else "rotated"
            paths[name] = (
                matmul_fp8,
                [Trial(**vars(w), tile=tile, rows=m) for w in packs[source]],
            )
        print("compile", key, m, list(paths), flush=True)
        row = evaluate(weights, paths, m, not screen, seeds=seeds)
        row["tiles"] = {v: vars(ws[0].schedule(m)) for v, (_, ws) in paths.items()}
        if not screen:
            row["comparisons"] = comparisons(row["samples_us"], tiles)
        record["cases"][m] = row
        us = row["us"]
        print(
            key,
            m,
            round(us["plain"], 1),
            {v: round(us["plain"] / t, 3) for v, t in us.items()},
            flush=True,
        )
        (RESULTS / f"{key}-{tag}.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--screen", action="store_true")
    mode.add_argument("--tune", action="store_true")
    mode.add_argument("--matched", action="store_true")
    parser.add_argument(
        "--cases", nargs="+", choices=PROTOCOL_WEIGHTS, default=list(PROTOCOL_WEIGHTS)
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    RESULTS.mkdir(exist_ok=True, parents=True)
    for key in args.cases:
        run(key, args.screen or args.tune, args.tune, args.matched)
