"""Generate a bounded shortlist for the two wide short-K Qwen4 projections."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = json.loads((ROOT.parent / "runs/qgraphs.json").read_text())
LIVE = json.loads((ROOT.parent / "rdna_linear/routes.json").read_text())
SIZES = {
    111: (8192, 256, 256),
    112: (2048, 512, 512),
    109: (12288, 2048, 2112),
    110: (9216, 2048, 2112),
    24: (2048, 4096, 4160),
}


def case_key(case):
    sid, m = map(int, case.split("/"))
    n, k, pitch = SIZES[sid]
    return f"gfx1151/{m}/{n}/{k}/{pitch}"


def controls(key):
    q = BASE[key][0]
    live = LIVE.get(key, q)
    return [q] if q == live else [q, live]


def choices(key, width, cache, rne):
    _, m, n, k, _ = key.split("/")
    m, n, k = map(int, (m, n, k))
    baseline = BASE[key][0]
    out = controls(key)

    def add(origin, **extra):
        cfg = (
            origin
            | {
                "kernel": "epilogue",
                "width": width,
                "store_cache": cache,
                "fast_rne": rne,
            }
            | extra
        )
        cols = cfg["group_tile_n"] // (16 * cfg["waves_n"])
        if cfg["width"] > 10 and cols % (cfg["width"] % 10):
            return
        if (
            cfg["group_tile_m"] > m
            or m % cfg["group_tile_m"]
            or n % cfg["group_tile_n"]
        ):
            return
        if cfg not in out:
            out.append(cfg)

    for w in (1, 2, 4, 8, 12, 22, 24):
        for c in (3, 0):
            add(baseline, width=w, store_cache=c, exchange=2 if w % 10 >= 4 else 0)
    for c in (1, 6):
        add(baseline, store_cache=c)
    for gm in (-8, -1, 1, 2, 8):
        add(baseline, group_m=gm)
    for schedule in (0, 1, 2, 3, 4, 5, 8, 9):
        add(baseline, schedule=schedule)
    for spec in (1, 2):
        add(baseline, specialize=spec)
    # Top P0 geometries from both short-K projections, plus smaller LDS tiles.
    for bm, bn, bk, wm, wn, sc, bc in (
        (128, 128, 64, 4, 2, 0, 0),
        (128, 128, 64, 2, 4, 1, 0),
        (256, 64, 64, 4, 2, 2, 6),
        (64, 128, 64, 2, 2, 0, 0),
        (128, 64, 64, 2, 2, 0, 0),
        (128, 128, 32, 2, 2, 1, 0),
        (64, 64, 64, 2, 2, 0, 0),
        (64, 128, 32, 2, 2, 0, 0),
        (64, 128, 64, 4, 1, 1, 0),
        (128, 128, 32, 4, 2, 0, 0),
        (128, 128, 32, 4, 2, 1, 0),
        (64, 64, 128, 2, 2, 2, 0),
    ):
        if k % bk:
            continue
        cfg = {
            "group_tile_m": bm,
            "group_tile_n": bn,
            "stage_k": bk,
            "waves_m": wm,
            "waves_n": wn,
            "schedule": sc,
            "right_cache_modifier": bc,
            "pad": -1,
            "group_m": 4,
            "stages": 1,
        }
        for w in (2, 22):
            add(cfg, width=w)
    return out


def write(name, d):
    assert Path(name).name == name
    (ROOT / f"{name}.json").write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
    print(name, len(d), "shapes", sum(map(len, d.values())), "entries")


def direct(key):
    """Interleave B's N coordinates at the read, publish, or WMMA step."""
    baseline = BASE[key][0]
    _, m, n, _, _ = key.split("/")
    m, n = map(int, (m, n))
    out = controls(key)

    def add(origin, width, **extra):
        cfg = (
            origin
            | {"kernel": "epilogue", "width": width, "store_cache": 3, "specialize": 2}
            | extra
        )
        if cfg["group_tile_n"] % (16 * cfg["waves_n"] * (width % 10)):
            return
        if m % cfg["group_tile_m"] or n % cfg["group_tile_n"]:
            return
        if cfg not in out:
            out.append(cfg)

    for width in (32, 34, 42, 44, 52, 54):
        for specialize in (0, 2):
            add(baseline, width, specialize=specialize)
        add(baseline, width, store_cache=0)
    v = min(4, baseline["group_tile_n"] // (16 * baseline["waves_n"]))
    for style in (40, 50):
        for width in (2, 4):
            for specialize in (0, 2):
                add(baseline, style + width, exchange=2, specialize=specialize)
        for schedule in (0, 1, 2, 8):
            add(baseline, style + v, schedule=schedule)
        for gm in (1, 8, -4):
            add(baseline, style + v, group_m=gm)
        if m >= 2048:
            for gm, gn in (
                (8, 0),
                (16, 0),
                (32, 0),
                (64, 0),
                (8, 8),
                (16, 8),
                (16, -8),
            ):
                add(
                    baseline,
                    style + v,
                    group_m=gm,
                    group_n=gn,
                    exchange=2,
                    specialize=0,
                )
    for bm, bn, bk, wm, wn, sc in (
        (64, 128, 64, 4, 1, 1),
        (64, 128, 32, 4, 1, 0),
        (64, 128, 64, 2, 2, 0),
        (128, 128, 64, 4, 2, 0),
        (128, 128, 32, 4, 2, 1),
        (128, 128, 32, 8, 1, 1),
        (128, 64, 64, 4, 1, 0),
        (64, 256, 32, 4, 2, 1),
    ):
        v = bn // (16 * wn)
        cfg = baseline | {
            "group_tile_m": bm,
            "group_tile_n": bn,
            "stage_k": bk,
            "waves_m": wm,
            "waves_n": wn,
            "schedule": sc,
            "group_m": 4,
            "right_cache_modifier": 0,
        }
        for style in (40, 50):
            add(cfg, style + v)
            if v == 8 and sc == 1:
                add(cfg, style + v, exchange=2, specialize=0)
    # The first screen favored a 64x128 K32 tile with an interleaved
    # pair of N fragments at HC-up M8192. Keep that exact control here.
    if n == 8192:
        cfg = baseline | {
            "group_tile_m": 64,
            "group_tile_n": 128,
            "stage_k": 32,
            "waves_m": 2,
            "waves_n": 2,
            "group_m": 4,
            "schedule": 0,
        }
        for w in (22, 24, 42, 44, 52, 54):
            add(cfg, w, specialize=0, exchange=0 if w == 22 else 2)
            add(cfg, w, specialize=0, exchange=0 if w == 22 else 2, store_cache=0)
        if m >= 2048:
            for w in (22, 44, 54):
                for gm in (1, 8, 16):
                    add(cfg, w, specialize=0, exchange=0 if w == 22 else 2, group_m=gm)
            for schedule in (1, 4, 8):
                add(cfg, 22, specialize=0, schedule=schedule)
            for width in (22, 44):
                add(cfg, width)
    return out


def filtered(name):
    """Reject scratch allocations and duplicated instructions before any timing."""
    assert Path(name).name == name
    table = json.loads((ROOT / f"{name}.json").read_bytes())
    audit = (ROOT / f"{name}_isa.jsonl").read_text().splitlines()
    assert len(audit) == sum(map(len, table.values()))
    out = {k: [] for k in table}
    seen = set()
    for line in audit:
        row = json.loads(line)
        key = row["key"]
        spec = row["spec"]
        assert table[key][row["idx"]] == spec
        s = row["stats"]
        sig = key, s["digest"]
        if sig in seen or any(
            s[k]
            for k in (
                "scratch",
                "private_segment_fixed_size",
                "vgpr_spill_count",
                "sgpr_spill_count",
            )
        ):
            continue
        seen.add(sig)
        out[key].append(spec)
    assert all(all(ref in items for ref in controls(key)) for key, items in out.items())
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--cases", nargs="+", default=["111/512", "111/8192", "112/512"])
    p.add_argument("--cache", type=int, default=3)
    p.add_argument("--width", type=int, default=2)
    p.add_argument("--rne", type=int, default=0)
    p.add_argument("--from-isa")
    p.add_argument("--direct", action="store_true")
    a = p.parse_args()
    write(
        a.name,
        filtered(a.from_isa)
        if a.from_isa
        else {
            key: direct(key) if a.direct else choices(key, a.width, a.cache, a.rne)
            for key in map(case_key, a.cases)
        },
    )
