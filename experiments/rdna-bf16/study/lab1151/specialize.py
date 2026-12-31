"""Screen static WMMA specializations and wider cross-wave reductions.

Keep both pitches for the same weight where available. Re-run the approval
controls on any nominated geometry, including hits discovered on another GPU.
"""

from collections import Counter, defaultdict
from itertools import product
from random import Random
import argparse, json
from addons import prune
from plans import dump, rows, runs
from prepare import dims, indices, source
from real_roles import roles


def packed(v):
    return json.dumps(v, separators=(",", ":"), sort_keys=True)


def narrow(m, n, k):
    if m < 16 or n > 640 or n % 16 or k % 128:
        return
    for bm, bn in [
        (16, 16),
        (16, 32),
        (32, 16),
        (32, 32),
        (32, 64),
        (64, 16),
        (64, 32),
        (64, 64),
    ]:
        if bm > m or n < bn or m >= 128 and bm < 32:
            continue
        for wk, bk in product((4, 8, 16), (256, 512, 1024)):
            if (
                k % bk
                or bk % (16 * wk)
                or (bm + bn) * bk // wk > 8192
                or bm * bn * wk * 4 > 65536
            ):
                continue
            for tr, contig, shift, ac, bc, cc in [
                (0, 1, 1, 0, 0, 3),
                (0, 1, 1, 0, 6, 0),
                (0, 1, 0, 0, 0, 0),
                (1, 1, 1, 6, 0, 3),
                (1, 0, 1, 0, 0, 3),
                (0, 1, 3, 0, 3, 0),
            ]:
                yield dict(
                    kernel="spread",
                    group_tile_m=bm,
                    group_tile_n=bn,
                    stage_k=bk,
                    waves_k=wk,
                    right_cache_modifier=bc,
                    left_cache_modifier=ac,
                    contiguous=contig,
                    transpose=tr,
                    shift=shift,
                    store_cache=cc,
                )


def collect(tags):
    options = defaultdict(dict)
    known = defaultdict(set)
    for tag in tags:
        for r in rows([tag]):
            key = r["route"]
            m, n, k, s = dims(key)
            if m < 8:
                continue
            ctls = {
                v["group"]: v["us"]
                for v in r["results"]
                if v["spec"] == ("vllm" if source(key) == "vllm" else "torch")
            }
            for v in r["results"]:
                cfg = v["spec"]
                if isinstance(cfg, str):
                    continue
                known[key].add(packed(cfg))
                if cfg["kernel"] not in (
                    "prefetch",
                    "stream",
                    "pipeline",
                    "panel",
                ) or cfg.get("specialize"):
                    continue
                score = v["us"] / ctls[v["group"]]
                if score > 1.25:
                    continue
                opts = options[key]
                item = packed(cfg)
                opts[item] = min(score, opts.get(item, 10))
    return options, known


def generate(tag, late=False):
    tags = (
        ["long", "longhead", "heads", "compact"]
        if late
        else ["p0", "p0large", "dense", "pipe", "cross", "oblong", "fixed"]
    )
    options, known = collect(tags)
    grid = {}
    for key in sorted(known):
        m, n, k, p = dims(key)
        sid = indices[n, k]
        important = sid in roles or sid in (
            4,
            5,
            114,
            118,
            119,
            120,
            124,
            126,
            128,
            139,
            141,
            143,
            144,
        )
        heavy = m * n * k
        v = []
        for spec, score in sorted(options[key].items(), key=lambda t: t[1]):
            if not important and score > 1.12:
                break
            if m == 8 and n > 4096 and score > 1.02:
                continue
            if heavy > 9e11 and score < 0.87:
                continue
            c = json.loads(spec)
            if c["kernel"] in ("stream", "prefetch"):
                c["kernel"] = "fixed"
            for choice in (2, 1):
                new = dict(c, specialize=choice)
                if packed(new) in known[key]:
                    continue
                v.append(new)
                known[key].add(packed(new))
            if len(v) >= (2 if heavy > 2e11 else 8 if important else 4):
                break
        if not late and sid in (96, 114, 115, 116, 121, 136, 144, 155):
            extras = [c for c in narrow(m, n, k) if packed(c) not in known[key]]
            if sid == 155:
                v.extend(
                    c
                    for c in extras
                    if c["group_tile_m"] == min(64, m)
                    and c["group_tile_n"] == 16
                    and c["waves_k"] >= 8
                )
            v.extend(Random(17613 + sid + m).sample(extras, min(36, len(extras))))
        if v:
            grid[key] = list({packed(c): c for c in v}.values())
    dump(tag + "_raw", grid)
    print(Counter(x["kernel"] for vs in grid.values() for x in vs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--late", action="store_true")
    p.add_argument("--prune", action="store_true")
    a = p.parse_args()
    tag = "special_late" if a.late else "special"
    if a.prune:
        prune(tag)
    else:
        generate(tag, a.late)
