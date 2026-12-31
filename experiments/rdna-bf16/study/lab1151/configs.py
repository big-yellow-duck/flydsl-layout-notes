"""Candidate generation for 8060S. Only the autotuner imports this module."""

from dataclasses import asdict
from itertools import product
from common import preset
from rdna_linear.ops import KERNELS


def describe(family, **kw):
    return dict(kernel=family, **asdict(KERNELS[family][0](**kw)))


def tiled(bm, bn, bk, wm, wn, cache, gm=1, pad=-1, stages=1, schedule=0):
    return describe(
        "prefetch",
        group_tile_m=bm,
        group_tile_n=bn,
        stage_k=bk,
        waves_m=wm,
        waves_n=wn,
        right_cache_modifier=cache,
        pad=pad,
        group_m=gm,
        stages=stages,
        schedule=schedule,
    )


def dot(lanes, u, cols, waves, cache, chains=1, pack=0, cc=0):
    return describe(
        "dot",
        lanes=lanes,
        unroll=u,
        cols=cols,
        waves=waves,
        cache=cache,
        chains=chains,
        packed=pack,
        store_cache=cc,
    )


def valid(c, m, n, k):
    if isinstance(c, str):
        return True
    family = c["kernel"]
    if family == "dot":
        return m <= 8 and not n % (32 * c["waves"] // c["lanes"] * c["cols"])
    if family == "local_k":
        return not n % c["group_tile_n"] and not k % c["stage_k"]
    if family == "prefetch":
        bm, bn, bk = c["group_tile_m"], c["group_tile_n"], c["stage_k"]
        threads = c["waves_m"] * c["waves_n"] * 32
        rows = threads * 8 // bk
        return rows > 0 and not (
            k % (bk * c["stages"])
            or threads % (bk // 8)
            or bm % rows
            or bn % rows
            or 2 * c["stages"] * (bm + bn) * (bk + max(0, c["pad"])) > 65536
        )
    return True


def pool(m, n, k, mode):
    if mode == "direct":
        if m <= 32:
            for bn, wn, bk in [
                (16, 1, 64),
                (32, 1, 64),
                (32, 2, 128),
                (64, 2, 128),
                (64, 4, 128),
                (64, 2, 64),
                (64, 4, 64),
            ]:
                if k % bk:
                    continue
                for cache, rotate in [(6, 1), (6, 0), (4, 1), (0, 1), (3, 1)]:
                    yield describe(
                        "stream",
                        group_tile_n=bn,
                        waves_n=wn,
                        stage_k=bk,
                        right_cache_modifier=cache,
                        pad=-1,
                        direct=1,
                        rotate=rotate,
                    )
            for wk in (4, 8):
                for bm in (16, 32):
                    for bn in (16, 32):
                        if k % 256 or n % bn or (bm + bn) * 256 // wk > 8192:
                            continue
                        for h in [0, 6]:
                            yield describe(
                                "local_k",
                                group_tile_m=bm,
                                group_tile_n=bn,
                                stage_k=256,
                                waves_k=wk,
                                right_cache_modifier=h,
                            )
            if n % 16 == 0:
                for w in [1, 2, 4]:
                    if n % (16 * w):
                        continue
                    for b in [64, 128, 256]:
                        if k % b or 2 * (16 * w + 16) * b > 65536:
                            continue
                        for h in [0, 6]:
                            yield describe(
                                "stream",
                                group_tile_n=16 * w,
                                waves_n=w,
                                stage_k=b,
                                right_cache_modifier=h,
                                pad=-1,
                                direct=0,
                                rotate=1,
                            )
        return
    if mode == "wide":
        if m < 64:
            return
        for bm, bn, bk, wm, wn, stages in [
            (128, 128, 32, 2, 2, 1),
            (128, 128, 32, 2, 2, 2),
            (128, 128, 64, 4, 2, 2),
            (128, 128, 64, 4, 2, 1),
            (128, 64, 64, 2, 2, 2),
            (64, 128, 64, 2, 2, 2),
            (256, 128, 32, 4, 2, 1),
            (128, 256, 32, 2, 4, 1),
            (256, 64, 64, 4, 2, 1),
            (64, 256, 64, 2, 4, 1),
        ]:
            if m < bm or n < bn or k % (bk * stages):
                continue
            if (bm * bn) // (32 * wm * wn) > 128:
                continue
            for gm, cache, order in [
                (-8, 0, 1),
                (4, 0, 0),
                (16, 0, 1),
                (-16, 1, 1),
                (4, 6, 1),
                (16, 6, 1),
                (-8, 6, 1),
                (32, 1, 1),
                (64, 0, 0),
                (4, 0, 2),
            ]:
                yield tiled(bm, bn, bk, wm, wn, cache, gm, -1, stages, order)
        return
    if mode == "group":
        for w in (2, 4, 8):
            if m % w or k % (256 * w) or m * k // w > 8192:
                continue
            for occ in (320, 640, 960, 1280):
                for d, ct, h in [(1, 1, 6), (2, 0, 6), (4, 1, 6), (2, 1, 4), (2, 1, 5)]:
                    yield describe(
                        "group_dot",
                        waves=w,
                        groups=occ // w,
                        cache=h,
                        chains=d,
                        contiguous=ct,
                    )
        return
    if mode == "refined":
        yield from refined(m, n, k)
        return
    if mode == "resident":
        if k % 256 or m * k > 8192 or m > 4:
            return
        for cache in [6, 4, 5]:
            for waves, groups in [
                (4, 80),
                (4, 160),
                (4, 240),
                (8, 40),
                (8, 80),
                (16, 20),
                (2, 160),
            ]:
                for j, chains, skew in [(1, 4, 0), (1, 2, 1), (2, 4, 0)]:
                    yield describe(
                        "resident",
                        cols=j,
                        waves=waves,
                        groups=groups,
                        cache=cache,
                        chains=chains,
                        skew=skew,
                    )
        return
    if mode in ("pilot", "narrow"):
        if m <= 8:
            for cache in [0, 1, 2, 3, 4, 5, 6]:
                yield dot(32, 2, 1, 4, cache)
                yield dot(16, 2, 2, 2, cache, 1, 1)
                if m <= 4:
                    yield dot(32, 1, 4, 1, cache, 2, 1)
                if mode == "narrow":
                    yield dot(8, 2, 1, 2, cache)
                    yield dot(32, 1, 1, 1, cache)
        for cache in [0, 1, 2, 3, 4, 5, 6]:
            for bn, bk, wn in [
                (16, 64, 1),
                (16, 128, 1),
                (16, 256, 1),
                (32, 128, 2),
                (32, 256, 2),
                (32, 512, 2),
                (64, 128, 4),
            ]:
                yield tiled(16, bn, bk, 1, wn, cache)
            if mode == "narrow":
                for wk in [2, 4, 8, 16]:
                    yield describe(
                        "local_k",
                        stage_k=min(k & -k, 256),
                        waves_k=wk,
                        right_cache_modifier=cache,
                    )
        return
    if mode == "prefill":
        for bm, bn, bk, wm, wn in [
            (128, 128, 64, 4, 2),
            (128, 128, 64, 2, 4),
            (128, 128, 32, 2, 2),
            (128, 64, 64, 2, 2),
            (64, 128, 64, 2, 2),
            (64, 64, 128, 2, 2),
            (64, 64, 64, 2, 2),
            (64, 64, 64, 1, 2),
            (32, 64, 128, 1, 2),
            (32, 32, 128, 1, 1),
            (16, 64, 128, 1, 2),
            (64, 32, 128, 2, 1),
            (128, 32, 64, 4, 1),
            (256, 64, 64, 4, 2),
        ]:
            if (
                bm > max(32, m * 2)
                or (m >= 256 and bm < 64)
                or (m >= 512 and bn < 64 and n >= 256)
            ):
                continue
            for cache, gm, stage, order in [
                (0, 4, 1, 0),
                (1, -4, 1, 1),
                (6, -4, 1, 1),
                (5, 4, 1, 0),
                (1, -4, 2, 1),
                (0, 4, 2, 1),
                (0, -4, 2, 2),
                (6, -4, 2, 1),
                (1, 4, 2, 1),
                (0, 8, 1, 1),
                (6, 8, 1, 2),
            ]:
                yield tiled(bm, bn, bk, wm, wn, cache, gm, -1, stage, order)
        return
    raise ValueError(mode)


def candidates(m, n, k, mode):
    output = []
    for c in [*(preset(m, n, k) if mode != "refined" else []), *pool(m, n, k, mode)]:
        c = describe(c["kernel"], **{k: v for k, v in c.items() if k != "kernel"})
        if valid(c, m, n, k) and c not in output:
            output.append(c)
    return output


def refined(m, n, k):
    stage = min(k & -k, 128)
    if m <= 16:
        # A single cache setting does not transfer across small cache-resident
        # operands and multi-megabyte stream reads.
        big = n * k >= 64 * 1024 * 1024
        if m <= 8:
            yield dot(32, 2, 1, 4, 6)
            yield dot(32, 1, 1, 8, 4)
            yield dot(16, 2, 2, 2, 5, 1, 1)
            if m <= 4:
                yield dot(32, 1, 4, 1, 6, 2, 1)
            if (
                k % 256 == 0
                and m * k <= 8192
                and k in (2048, 2304, 2560, 4096)
                and m in (1, 2, 4)
            ):
                yield describe(
                    "resident",
                    groups=80,
                    waves=4,
                    skew=int(k == 2048),
                    cache=6,
                    chains=2,
                )
                if m <= 2:
                    yield describe(
                        "resident", groups=80, waves=4, skew=0, cache=6, chains=4
                    )
            if k % 256 == 0:
                for w in [4, 8] if n > 2048 else [1, 2, 4, 8, 16]:
                    if not k % (256 * w):
                        yield describe("split_dot", rows=m, waves=w, cache=6, chains=2)
                        if n <= 2048:
                            yield describe(
                                "split_dot", rows=m, waves=w, cache=0, chains=1
                            )
                if n <= 2048 and m > 1:
                    yield describe("split_dot", rows=1, waves=1, cache=1, chains=2)
            if not big:
                yield dot(32, 1, 1, 2, 1)
                yield dot(16, 2, 1, 4, 0)
                yield dot(32, 2, 1, 1, 3, 2)
                yield dot(8, 2, 1, 2, 1)
        for cache in [6, 4] if big else [6, 4, 0, 1]:
            yield tiled(16, 64, stage, 1, 4, cache)
            yield tiled(16, 32, stage, 1, 2, cache)
            yield tiled(16, 16, min(64, stage), 1, 1, cache)
            if not big:
                yield tiled(16, 16, stage, 1, 1, cache)
        if not big:
            yield tiled(16, 32, min(256, k & -k), 1, 2, 5, 1, -1, 1, 1)
            for wk in (4, 8, 16):
                if min(256, k & -k) >= 16 * wk:
                    yield describe(
                        "local_k",
                        stage_k=min(256, k & -k),
                        waves_k=wk,
                        right_cache_modifier=0,
                    )
        return
    if m <= 128:
        for h in [0, 5, 6] if n * k < 40_000_000 else [5, 6]:
            if m <= 64:
                yield tiled(32, 64, stage, 1, 2, h)
                yield tiled(32, 32, stage, 1, 1, h)
                yield tiled(64, 64, min(64, stage), 1, 2, h)
                yield tiled(64, 64, min(64, stage), 2, 2, h, -4, -1, 2, 1)
            yield tiled(64, 128, min(64, stage), 2, 2, h, 8, -1, 1, 1)
            yield tiled(64, 128, min(64, stage), 2, 2, h)
            if m >= 64:
                yield tiled(128, 64, min(64, stage), 2, 2, h, -4, -1, 2, 1)
                yield tiled(128, 64, min(64, stage), 2, 2, h, -4, -1, 1, 1)
        return
    # Balanced large-M baseline plus B-reuse and opposing tile schedules.
    yield tiled(128, 128, 32, 2, 2, 1, -4, -1, 1, 1)
    yield tiled(128, 128, 64, 4, 2, 0, 4)
    yield tiled(128, 128, 64, 4, 2, 1, -4, -1, 2, 1)
    yield tiled(128, 128, 64, 2, 4, 1, 4, -1, 2, 1)
    yield tiled(128, 128, 32, 2, 2, 0, 8, -1, 1, 1)
    yield tiled(128, 128, 64, 4, 2, 0, 8, -1, 1, 1)
    if n * k < 100_000_000 or m <= 512:
        yield tiled(128, 128, 64, 4, 2, 6, -4, -1, 2, 1)
        yield tiled(256, 64, 64, 4, 2, 6, 8, -1, 1, 2)
        yield tiled(64, 128, 64, 2, 2, 0, 4)
        yield tiled(128, 128, 64, 2, 4, 0, 8, -1, 1, 1)
    if n < 2048 or n % 128:
        yield tiled(128, 64, 64, 2, 2, 0, -4, -1, 1, 1)
        yield tiled(64, 64, 64, 2, 2, 0, 4, -1, 2, 1)
        yield tiled(128, 32, 64, 4, 1, 1, 4)
