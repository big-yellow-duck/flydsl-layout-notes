"""Can a different compute tile recover losses while the weight bytes stay fixed?"""

import json
from dataclasses import dataclass, replace

import torch
from adaptive import Config, Prepared, matmul_fp8, prepare
from once import ORIGINAL, RESULTS, ROTATION, SNAPSHOT, evaluate, projection


@dataclass(frozen=True, eq=False)
class Fixed(Prepared):
    tile: Config

    def schedule(self, m):
        return self.tile


def configs(tile, m):
    yield "default", tile
    if tile.dot:
        for bn in (1, 2, 4, 8):
            for bm in sorted({tile.block_m, m}):
                if (bm, bn) != (tile.block_m, tile.block_n):
                    yield (
                        f"m{bm}n{bn}",
                        replace(tile, block_m=bm, block_n=bn, waves_n=bn),
                    )
    elif m >= 128:
        for mode in ("swizzle", "padding"):
            for stagger in (0, 64, 128, 256):
                if stagger % tile.stage_k or (mode, stagger) == (
                    tile.lds_mode,
                    tile.stagger_k,
                ):
                    continue
                if mode == "padding" and tile.stage_k == 128:
                    continue
                yield (
                    f"{mode}{stagger}",
                    replace(tile, lds_mode=mode, stagger_k=stagger),
                )
        for bm, bn, wm, wn in [(128, 128, 2, 2), (128, 128, 4, 2), (128, 256, 2, 4)]:
            for mode in ("padding", "swizzle"):
                name = f"{bm}x{bn}w{wm}x{wn}{mode}"
                yield (
                    name,
                    replace(
                        tile,
                        block_m=bm,
                        block_n=bn,
                        stage_k=64,
                        waves_m=wm,
                        waves_n=wn,
                        group_m=m // bm,
                        lds_mode=mode,
                    ),
                )
    elif m == 16:
        for split in (1, 2, 4):
            for bk in (64, 128):
                yield f"split{split}k{bk}", replace(tile, split_k=split, stage_k=bk)


def split_tiles(tile, m):
    yield "default", tile
    for bk in (64, 128):
        for bn, wn in ((16, 1), (32, 2), (64, 4), (128, 4)):
            for split in (1, 2, 4, 8):
                if split * wn > 8 or (
                    split > 1
                    and split * bn * (2 * bk + 64) + split * 16 * 2 * bk > 65536
                ):
                    continue
                if split == 4 and bk == 128 and bn == 16:
                    continue
                for overlap in (False, True):
                    if split > 1 and not overlap:
                        continue
                    name = f"n{bn}k{bk}s{split}o{int(overlap)}"
                    yield (
                        name,
                        replace(
                            tile,
                            block_n=bn,
                            stage_k=bk,
                            waves_n=wn,
                            split_k=split,
                            overlap=overlap,
                        ),
                    )


def screen(key, layout, *, split=False):
    weights = [projection(key, SNAPSHOT, i) for i in range(ROTATION)]
    packed = [prepare(b, layout) for b, _ in weights]
    records = {}
    tiles = split_tiles if split else configs
    group = "split" if split else "tiles"
    for m in (16, 12) if split else (1, 8, 16, 256, 128):
        paths = {"03": (ORIGINAL, [b for b, _ in weights])}
        for name, tile in tiles(packed[0].schedule(m), m):
            paths[name] = (
                matmul_fp8,
                [Fixed(w.data, w.n, w.k, w.layout, tile) for w in packed],
            )
        row = evaluate(weights, paths, m, False)
        records[m] = row
        u = row["us"]
        print(
            key,
            layout,
            m,
            round(u["03"], 1),
            {v: round(u["03"] / t, 3) for v, t in u.items() if v != "03"},
            flush=True,
        )
        (RESULTS / f"{key}-{layout}-{group}.json").write_text(
            json.dumps(records, indent=2) + "\n"
        )


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    for key, layout in (("out", "16x64"), ("qkv", "16x512"), ("out", "16x512")):
        screen(key, layout)
    for key in ("qkv", "qkvz"):
        screen(key, "16x512", split=True)
