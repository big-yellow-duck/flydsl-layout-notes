"""Check HC-down strips under the ordinary selector and graph replay gates."""

from collections import defaultdict
import csv, json
from itertools import product
from pathlib import Path
import random, sys

ROOT = Path(__file__).resolve().parent
R = ROOT / "runs"
MS = (16, 32, 64, 128, 256, 512, 1024, 1856, 2048, 4096, 6336, 8192)


def choices(m):
    rng = random.Random(994372 + m)
    # Preserve the schedule transferred from the larger RDNA cards.
    cases = {}

    def add(bm, bn, w, bk, cache, shift, first):
        if m % bm or bk % (16 * w) or bm * bn * w > 16384 or (bm + bn) * bk > 8192 * w:
            return
        c = dict(
            kernel="strip_down",
            group_tile_m=bm,
            group_tile_n=bn,
            waves_k=w,
            stage_k=bk,
            cache=cache,
            shift=shift,
            first=first,
        )
        cases[json.dumps(c, sort_keys=True)] = c

    for bm, bn, w, bk in (
        (32, 64, 8, 512),
        (32, 32, 4, 256),
        (64, 64, 4, 256),
        (64, 32, 4, 256),
        (16, 32, 8, 512),
        (16, 64, 8, 512),
        (16, 32, 4, 256),
    ):
        for cache in (0, 6):
            for first in (0, 1):
                add(bm, bn, w, bk, cache, 1, first)
    while len(cases) < 54:
        add(
            rng.choice((16, 32, 64)),
            rng.choice((32, 64, 128)),
            rng.choice((2, 4, 8, 16)),
            rng.choice((128, 256, 512, 1024)),
            rng.choice((0, 1, 3, 6)),
            rng.choice((0, 1, 1, 3, 5, 7)),
            rng.randrange(2),
        )
    return list(cases.values())


def save(label, data):
    assert data and all(data.values())
    (R / (label + ".json")).write_text(
        json.dumps(data, sort_keys=True, indent=2) + "\n"
    )
    print(label, len(data), sum(map(len, data.values())))


def prune():
    accepted = defaultdict(list)
    seen = set()
    with (R / "isa_strip_try.csv").open() as f:
        for r in csv.DictReader(f):
            k = r["key"]
            if any(
                int(r[x])
                for x in (
                    "private_segment_fixed_size",
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "scratch",
                )
            ):
                continue
            assert (
                r["kernel"] == "strip_down"
                and int(r["wmma"]) > 0
                and int(r["wavefront_size"]) == 32
            )
            token = (k, r["digest"])
            if token not in seen:
                accepted[k].append(json.loads(r["spec"]))
                seen.add(token)
    assert set(accepted) == set(json.loads((R / "strip_try_raw.json").read_bytes()))
    save("strip_try_grid", accepted)


if __name__ == "__main__":
    if sys.argv[1] == "create":
        save("strip_try_raw", {f"gfx1151/{m}/272/8192/8256": choices(m) for m in MS})
    else:
        prune()
