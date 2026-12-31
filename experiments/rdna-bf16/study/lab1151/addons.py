"""Second search on compact reductions, persistent GEMV and staged activations.

Choose cases only using exploration timings. The subsequent blind confirmation
pair decides whether these schedules are usable in the worker.
"""

import json, csv, sys
from collections import defaultdict
from random import Random
from plans import dump, runs, rows
from prepare import shapes
from spread import candidates
from cross_wave import global_split, cyclic


def stage(m, n, k):
    for bm in (16, 32, 64, 128):
        if bm > m or m >= 128 and bm < 64 or m >= 64 and bm < 32:
            continue
        for wn in (1, 2, 4, 8):
            for bn in (16 * wn, 32 * wn):
                if bn > n or bn > 128 or bn < 32 and n > 2048 or bm * bn // wn > 2048:
                    continue
                for bk in (32, 64, 128):
                    if k % (2 * bk) or 32 * wn % (bk // 8) or bm % (256 * wn // bk):
                        continue
                    if bk * bn // wn > 4096 or bk * bm // wn > 4096:
                        continue
                    for st, sch, rot, bc, cc in (
                        (2, 0, 1, 6, 3),
                        (2, 1, 3, 6, 3),
                        (2, 2, 1, 0, 3),
                        (1, 0, 1, 6, 0),
                        (2, 0, 0, 0, 3),
                    ):
                        if bm * bk * st > 32768:
                            continue
                        yield dict(
                            kernel="stage_a",
                            tile_m=bm,
                            tile_n=bn,
                            stage_k=bk,
                            waves=wn,
                            cache=bc,
                            store_cache=cc,
                            schedule=sch,
                            rotate=rot,
                            stages=st,
                        )


def dots(m, n, k):
    if m <= 2 and m * k <= 8192 and not k % 256:
        for turn in (2, 4, 8, 16):
            for j in (1, 2, 4):
                if m * k * j > 16384 or n // (turn * j) < 256:
                    continue
                for wave in (1, 2, 4):
                    if n % (turn * wave * j):
                        continue
                    for mode, rot, cache, reduce, cadence in (
                        (1, 0, 6, 1, 0),
                        (0, 1, 6, 2, 0),
                        (2, 3, 3, 1, 1),
                        (1, 1, 3, 2, 3),
                    ):
                        yield dict(
                            kernel="iterate",
                            cols=j,
                            waves=wave,
                            iterations=turn,
                            interleave=mode,
                            rotate=rot,
                            cache=cache,
                            reduction=reduce,
                            cadence=cadence,
                        )
    for l in (16, 32):
        for j in (1, 2, 4):
            if n % (j * 32 // l):
                continue
            for w in (1, 2, 3, 4, 5, 8, 10, 12, 16, 20):
                if m * w * j * 32 // l > 160:
                    continue
                for u in (1, 2, 4):
                    if k % (l * 8 * u * w) or m * u * j > 24:
                        continue
                    for rot, hot, r, cache in (
                        (0, 0, 1, 6),
                        (1, 0, 2, 3),
                        (1, 1, 1, 6),
                    ):
                        yield dict(
                            kernel="row_dot",
                            lanes=l,
                            waves=w,
                            cols=j,
                            unroll=u,
                            rotate=rot,
                            hot=hot,
                            reduction=r,
                            cache=cache,
                        )


def sub(it, n, seed):
    values = list(it)
    return values if len(values) <= n else Random(seed).sample(values, n)


def plan():
    out = defaultdict(list)
    for sid in (95, 96, 121, 136, 144):
        n, k = [int(shapes[sid][f]) for f in ("n", "k")]
        pitch = k + 64 if not k % 1024 else k
        for m in (8, 16, 32, 64, 128, 256, 512, 1024, 2048):
            seed = sid * 10000 + m
            key = f"gfx1151/{m}/{n}/{k}/{pitch}"
            out[key].extend(sub(global_split(m, n, k), 86, seed))
            if m >= 16:
                out[key].extend(sub(candidates(sid, m, n, k), 92, seed))
                out[key].extend(sub(cyclic(m, n, k), 16, seed))
    for r in rows(["p0", "p0large", "dense"]):
        m, n, k, sid = r["m"], r["n"], r["k"], r["id"]
        key = r["route"]
        controls = {v["group"]: v["us"] for v in r["results"] if v["spec"] == "vllm"}
        best = min(
            (v["us"] / controls[v["group"]], v["us"])
            for v in r["results"]
            if isinstance(v["spec"], dict)
        )
        ratio, us = best
        roof = max(2 * (n * k + m * k + m * n) / 247372, 2 * m * n * k / 44222720) / us
        priority = sid in (
            4,
            5,
            24,
            109,
            110,
            115,
            116,
            117,
            119,
            120,
            126,
            141,
            154,
            155,
        )
        if m <= 4 and (
            sid in (24, 109, 110, 115, 116, 117, 119, 155, 144)
            or m == 1
            and sid in (4, 5, 31, 41, 46, 77, 91, 138, 132)
        ):
            out[key].extend(
                sub(
                    dots(m, n, k), 60 if priority or sid == 144 else 32, sid * 33371 + m
                )
            )
        if (
            m in (16, 32, 64, 128, 256, 512)
            and n >= 128
            and k % 64 == 0
            and (
                priority
                and m <= 128
                and n < 32000
                or sid in (24, 109, 110, 112, 117, 119, 138, 121, 136, 144, 155)
                and m >= 64
                or (
                    m in (16, 32, 64, 128)
                    and n * k < 110000000
                    and (roof < 0.67 or ratio > 0.99)
                )
            )
        ):
            out[key].extend(
                sub(stage(m, n, k), 64 if priority else 22, sid * 417710 + m)
            )
    out = {key: vs for key, vs in out.items() if vs}
    dump("addons_raw", out)
    pilot = {}
    for key, vals in out.items():
        if key in [
            "gfx1151/1/12288/2048/2112",
            "gfx1151/64/12288/2048/2112",
            "gfx1151/128/96/5120/5184",
        ]:
            f = defaultdict(list)
            for v in vals:
                f[v["kernel"]].append(v)
            pilot[key] = [v for group in f.values() for v in sub(group, 6, 8807)]
    dump("addons_sample", pilot)


def prune(tag="addons"):
    index = defaultdict(list)
    with (runs / f"isa_{tag}.csv").open() as f:
        for r in csv.DictReader(f):
            index[r["key"], r["spec"]].append(r)
    filtered = {}
    for key, values in json.loads((runs / f"{tag}_raw.json").read_text()).items():
        seen = set()
        for s in values:
            blocks = index[key, json.dumps(s, sort_keys=True, separators=(",", ":"))]
            assert blocks
            digests = tuple(b["digest"] for b in blocks)
            if digests in seen or any(
                int(b[f])
                for b in blocks
                for f in (
                    "private_segment_fixed_size",
                    "scratch",
                    "sgpr_spill_count",
                    "vgpr_spill_count",
                )
            ):
                continue
            seen.add(digests)
            filtered.setdefault(key, []).append(s)
    dump(tag + "_grid", filtered)


if __name__ == "__main__":
    prune() if "--prune" in sys.argv else plan()
