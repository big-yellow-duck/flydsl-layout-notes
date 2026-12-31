"""Follow up compact Qwen4 head candidates with rotated, distributed epilogues."""

from collections import Counter
import argparse, csv, json
from pathlib import Path
import random

runs = Path(__file__).resolve().parent / "runs"


def entries(tags):
    for tag in tags:
        with (runs / (tag + ".jsonl")).open() as source:
            for line in source:
                yield json.loads(line)


def search():
    rng = random.Random(167173)
    out = {}
    for r in entries(["wave_fast"]):
        if r["m"] not in (32, 64):
            continue
        refs = {v["group"]: v["us"] for v in r["results"] if v["spec"] == "vllm"}
        rows = sorted(
            (
                (v["us"] / refs[v["group"]], v["spec"])
                for v in r["results"]
                if isinstance(v["spec"], dict)
            ),
            key=lambda t: t[0],
        )
        choices = []
        for _, s in rows[:12]:
            if s not in choices:
                choices.append(s)
        for bm in (16, 32, 64):
            if bm > r["m"]:
                continue
            for bk, w, da in (
                (64, 8, 0),
                (64, 8, 1),
                (64, 4, 0),
                (64, 4, 1),
                (32, 8, 0),
                (32, 8, 1),
                (128, 4, 1),
            ):
                if bm * 16 > 128 * w:
                    continue
                lds = (
                    (16 if da else 2 * bm * bk * w) + 2 * 16 * bk * w + 4 * bm * 16 * w
                )
                if lds > 65536:
                    continue
                for i in range(20 if bm == 32 and w == 8 and bk == 64 else 7):
                    item = dict(
                        kernel="wave_k",
                        tile_m=bm,
                        tile_n=16,
                        stage_k=bk,
                        waves_k=w,
                        cache=1 if i < 4 else rng.choice((0, 1, 3, 5, 6)),
                        cache_a=0,
                        contiguous=1 if i < 6 else rng.randint(0, 1),
                        direct_a=da,
                        rotate=7 if i < 4 else rng.choice((1, 2, 3, 4, 5, 6, 7, 8)),
                        schedule=i % 2 if i < 4 else rng.choice((0, 1, 2)),
                        store_cache=(3 if i < 4 else rng.choice((0, 3, 6))),
                        swizzle=1,
                        unroll=i // 2 if i < 4 else rng.randrange(2),
                        distributed=1 if i < 4 else rng.randint(0, 1),
                    )
                    if item not in choices:
                        choices.append(item)
        out[r["route"]] = choices
    assert len(out) == 2
    return out


def prune(name):
    result = {}
    seen = set()
    with (runs / f"isa_{name}.csv").open() as f:
        for row in csv.DictReader(f):
            spec = json.loads(row["spec"])
            key = row["key"]
            assert int(row["wmma"]) > 0 and int(row["wavefront_size"]) == 32
            if any(
                int(row[k])
                for k in (
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "scratch",
                    "private_segment_fixed_size",
                )
            ):
                continue
            if (key, row["digest"]) not in seen:
                result.setdefault(key, []).append(spec)
                seen.add((key, row["digest"]))
    assert len(result) == 2
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("phase", choices=("raw", "prune"))
    args = p.parse_args()
    out = search() if args.phase == "raw" else prune(args.tag)
    dest = args.tag + ("_raw" if args.phase == "raw" else "_grid")
    print(
        dest,
        {k: len(v) for k, v in out.items()},
        Counter(s.get("distributed", 0) for v in out.values() for s in v),
    )
    (runs / (dest + ".json")).write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n"
    )
