"""Transfer the small-dot and A-only staging screens across compatible pitches.

Discovery only. Favor small saturated wave reductions at decode, and a single
A panel with cache-hinted B for the memory-bound WMMA path. Leave the final
choice to independent forward, reverse and weight-rotation confirmations.
"""

from collections import Counter, defaultdict
from math import log2
import json, sys
from addons import stage
from plans import rows, runs, dump
from prepare import dims, indices
from real_roles import roles


def dot_grid(m, n, k):
    for w in (1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 18, 20):
        for l in (16, 32):
            if k % (l * 8 * w):
                continue
            steps = k // (l * 8 * w)
            if steps > 12 or w * m * 32 // l > 176:
                continue
            for j in (1, 2):
                if n % (j * 32 // l) or j * m > 12 or j * w * m * 32 // l > 208:
                    continue
                for u in (1, 2, 4):
                    if steps % u or u * m * j > 24:
                        continue
                    preference = (
                        abs(log2(steps / (2 if n >= 4096 else 1)))
                        + 0.2 * abs(log2(u / min(steps, 2)))
                        + 0.18 * (j - 1)
                    )
                    if m > 4:
                        preference += 0.35 * (l == 16) + 0.3 * (w > 8)
                    if n < 2048:
                        preference += 0.4 * (l == 16) + 0.3 * (w < 4)
                    for cache, rot, r in ((6, 0, 1), (6, 1, 1), (3, 1, 2)):
                        yield (
                            preference + 0.16 * rot + 0.4 * (r - 1),
                            dict(
                                kernel="row_dot",
                                lanes=l,
                                waves=w,
                                cols=j,
                                unroll=u,
                                rotate=rot,
                                hot=0,
                                reduction=r,
                                cache=cache,
                            ),
                        )
    if m <= 4 and m * k <= 8192 and k % 256 == 0:
        for w in (1, 2, 4):
            for j in (1, 2):
                for turn in (2, 4, 8, 16):
                    if (
                        m * k * j > 16384
                        or n % (turn * w * j)
                        or n // (turn * w * j) < 112
                    ):
                        continue
                    for mode, rot, r in [(1, 0, 1), (0, 1, 2)]:
                        yield (
                            abs(log2(turn / 4))
                            + 0.25 * (w - 1)
                            + 0.5 * (j - 1)
                            + 0.2 * rot,
                            dict(
                                kernel="iterate",
                                cols=j,
                                waves=w,
                                iterations=turn,
                                interleave=mode,
                                rotate=rot,
                                cache=6,
                                reduction=r,
                                cadence=0,
                            ),
                        )


def tile_grid(m, n, k):
    for cfg in stage(m, n, k):
        bm, bn, bk, w = (cfg[q] for q in ("tile_m", "tile_n", "stage_k", "waves"))
        penalty = (
            abs(log2(bm / min(m, 64)))
            + 0.8 * abs(log2(bn / (128 if n >= 8192 else 64)))
            + 0.8 * abs(log2(bk / 64))
        )
        if cfg["stages"] == 2:
            penalty += 0.2 if cfg["schedule"] == 1 else 0.46
        if cfg["cache"] != 6:
            penalty += 0.25
        yield penalty, cfg


def packed(cfg):
    return json.dumps(cfg, sort_keys=True, separators=(",", ":"))


def choose(space, seen, desired):
    choices = defaultdict(list)
    for penalty, cfg in space:
        digest = packed(cfg)
        if digest not in seen and desired.get(cfg["kernel"], 0) > 0:
            choices[cfg["kernel"]].append((penalty, digest, cfg))
    answer = []
    for typ, options in choices.items():
        # Pick a mix of wave counts and panel sizes before nearby schedules.
        diverse = set()
        for first in (True, False):
            for _, key, c in sorted(options):
                key2 = (
                    c["waves"],
                    c.get("lanes"),
                    c.get("tile_n"),
                    c.get("iterations"),
                    c.get("tile_m"),
                )
                if (
                    desired[typ]
                    and (not first or key2 not in diverse)
                    and key not in seen
                ):
                    diverse.add(key2)
                    seen.add(key)
                    answer.append(c)
                    desired[typ] -= 1
    return answer


def plan():
    seen = defaultdict(set)
    gap = {}
    for tag in ("p0", "p0large", "dense", "addons"):
        for row in rows([tag]):
            key = row["route"]
            m, n, k, s = dims(key)
            if m > 256:
                continue
            candidates = [v for v in row["results"] if isinstance(v["spec"], dict)]
            seen[key].update(packed(v["spec"]) for v in candidates)
            ctl = {v["group"]: v["us"] for v in row["results"] if v["spec"] == "vllm"}
            ratio, us = min((q["us"] / ctl[q["group"]], q["us"]) for q in candidates)
            roof = (
                max(2 * (m * k + n * k + m * n) / 247372, 2 * m * n * k / 44222720) / us
            )
            if key not in gap or gap[key][0] > ratio:
                gap[key] = ratio, roof
    pool = set(gap)
    for grid in ("compact", "heads", "long"):
        for key in json.loads((runs / (grid + "_grid.json")).read_text()):
            m, n, k, s = dims(key)
            if m <= 128 or m == 256 and n <= 16384:
                pool.add(key)
    grid = {}
    for key in sorted(pool):
        m, n, k, s = dims(key)
        sid = indices[n, k]
        if n % 8 or k % 64:
            continue
        critical = sid in roles or sid in (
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
        ratio, roof = gap.get(key, (1, 0.7))
        if not critical and ratio < 0.91 and roof > 0.89:
            continue
        if m <= 8:
            if k % 128:
                continue
            if not critical and m in (3, 5, 6, 7) and roof > 0.79 and ratio < 0.97:
                continue
            count = 16 if critical else 6
            if n * k > 120000000:
                count = 9 if critical else 3
            choices = choose(
                dot_grid(m, n, k),
                seen[key],
                dict(row_dot=count, iterate=min(4, count // 2)),
            )
        elif 16 <= m <= 256 and n >= 64:
            count = 14 if critical else 7
            if n * k > 120000000:
                count = 9 if critical else 3
            choices = choose(tile_grid(m, n, k), seen[key], dict(stage_a=count))
        else:
            continue
        if choices:
            grid[key] = choices
    print(Counter(x["kernel"] for vv in grid.values() for x in vv))
    dump("transfer_raw", grid)


if __name__ == "__main__":
    if "--prune" in sys.argv:
        from addons import prune

        prune("transfer")
    else:
        plan()
