"""Check dispatch invariants and exact weight ownership on AMD gfx1151."""

import argparse
import gzip
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path

import torch

import bench as b
from profiles import CEILINGS, choose, eligible, select_panel, select_schedules
from tune import fixed, validate
from workload import PREFILLS, RESULTS, digest

sys.path.insert(0, str(b.HERE.parent / "adaptive"))
import gfx1151
from tuned import Tuned, prepare_tuned

SEED = 50031
REPLAYS = 8


def verify_choices():
    """Check the expanded config, including all implicit template defaults."""
    row = {"key": "g26.down", "m": 96, "tiles": [0], "panel": "64x32"}
    validate([row], [gfx1151._wmma(96, 144, 64, 3, 3)])
    validate([row], [gfx1151._wmma(96, 192, 64, 2, 4)])
    for panel in ("128x32", "256x32"):
        validate([{**row, "panel": panel}], [gfx1151._wmma(96, 144, 64, 3, 3)])
    # N=5376 divides into 112-column blocks, but they cannot use the
    # regular copy layout. Each copy must account for panel crossings.
    aligned = {**row, "key": "g31.out"}
    validate([aligned], [gfx1151._wmma(96, 112, 64, 2, 7)])
    square = {**row, "key": "q35.out"}
    interior = gfx1151._wmma(96, 64, 64, 2, 2, edge=(3840, 32, 64))
    validate([square], [interior])
    for change in (
        {"edge_start": 3839},
        {"edge_m": 48},  # Each wave needs a multiple of 16 rows.
        {"edge_n": 128},
        {"split_k": 2},
        {"stagger_k": 64},
    ):
        try:
            replace(interior, **change)
        except ValueError:
            continue
        raise AssertionError(f"invalid edge tile accepted for {change}")
    for case, bad in (
        (square, replace(interior, edge_start=4096)),
        (square, gfx1151._wmma(96, 48, 64, 3, 1, edge=(3840, 48, 48))),
        ({**square, "panel": "8x512"}, interior),
        (aligned, gfx1151._wmma(96, 112, 64, 2, 7, order="k8")),
        (row, gfx1151._wmma(96, 64, 64, 4, 2)),  # 24 rows per wave.
        (row, gfx1151._wmma(96, 128, 128, 2, 4)),  # K=2112 is not a multiple of 128.
        (row, gfx1151._wmma(96, 128, 64, 2, 4, group=2)),
        (row, gfx1151._wmma(96, 144, 64, 3, 3, order="k8")),
    ):
        try:
            validate([case], [bad])
        except ValueError:
            continue
        raise AssertionError(f"invalid tile accepted for {case}: {bad}")

    spec = [{"accumulation_k": length} for length in (0, 512, 2048)]
    scores = {0: 86.0, 1: 84.9, 2: 85.1}
    assert eligible(spec, scores, 12288, 64) == scores
    assert eligible(spec, scores, 16384, 64) == {1: 84.9}
    assert eligible(spec, scores, 16384, 96) == scores
    assert eligible(spec, scores, 32768, 8192) == {1: 84.9}
    assert eligible(spec, {0: 86, 1: 85}, 16384, 96) == {1: 85}
    assert eligible(spec, {0: 89, 1: 85}, 16384, 96) == {0: 89, 1: 85}
    assert eligible(spec, {0: 81, 1: 80}, 32768, 96) == {1: 80}
    uniform = {limit: {0: 85.1} for limit in CEILINGS}
    near = {**uniform, 96: {1: 84.8}, 128: {1: 86.2}}
    fast = {limit: {0: 90.0} for limit in CEILINGS}
    fast[96] = {0: 84.9}
    assert select_panel({"64x32": near, "128x32": uniform}) == "128x32"
    assert select_panel({"64x32": fast, "128x32": uniform}) == "64x32"

    # Reuse can break a near tie, but cannot sacrifice the 85% floor.
    shared = {
        **uniform,
        32: {0: 85.0, 1: 85.2},
        48: {0: 84.9, 1: 85.1},
        64: {0: 85.1, 1: 86.0},
    }
    other = {limit: {1: 88.0} for limit in CEILINGS}
    plans = select_schedules(
        {
            (4096, 4096): ("64x32", shared),
            (4096, 12288): ("64x32", other),
        }
    )
    assert plans[4096, 4096][1][:4] == [0, 0, 1, 1]

    archive = json.loads(gzip.decompress((RESULTS / "candidates.json.gz").read_bytes()))
    validate(archive["cases"], [gfx1151.kernel.Config(**t) for t in archive["tiles"]])
    for (n, k), (panel, winners) in choose(archive).items():
        assert gfx1151._PROFILES[n, k][0] == panel
        for m, idx in zip(CEILINGS, winners, strict=True):
            measured = archive["tiles"][idx]
            actual = asdict(gfx1151.select_tile(m, n, k))
            assert actual.keys() == measured.keys()
            assert all(
                actual[field] == value
                for field, value in measured.items()
                if field != "name"
            ), (m, n, k, actual, measured)


def dimensions():
    shapes = {(v["n"], v["k"]) for v in b.CASES.values()}
    assert shapes == gfx1151.SUPPORTED_SHAPES
    for n, k in sorted(shapes):
        for m in (
            *range(1, 2049),
            4095,
            4096,
            8192,
            8193,
            16384,
        ):
            t = gfx1151.select_tile(m, n, k)
            assert k % (t.stage_k * t.split_k) == 0, (m, n, k, t)
            if n % t.block_n:
                assert gfx1151._PROFILES[n, k][0] in ("64x32", "128x32", "256x32")
                assert t.operand_path in ("shared", "a_registers")
                assert t.wave_groups_n == 1 and not t.dot
                assert gfx1151.kernel._irregular_width(t.block_n, n)
                assert t.stage_k % 32 == 0 and t.decode_order != "k8"
            if t.operand_path == "a_registers":
                assert t.split_k == 1 and t.stage_k in (32, 64)
                assert (t.block_n * t.stage_k // 16) % t.threads_per_split == 0
            if t.edge_start:
                assert 0 < t.edge_start < n
                assert t.edge_start % t.block_n == 0
                assert (n - t.edge_start) % t.edge_n == 0
                assert t.block_m % t.edge_m == 0
                assert t.edge_m % (t.waves_m * 16) == 0
                assert t.edge_n % (t.waves_n * 16) == 0
                assert t.split_k == t.group_m == t.wave_groups_n == 1
                assert t.stagger_k == 0
            assert math.ceil(m / t.block_m) % t.group_m == 0, (m, n, k, t)
            assert t.threads_per_block <= 1024 and t.lds_bytes <= 65536
            assert t.left_cache_modifier == 0
            assert t.right_cache_modifier in (0, 4, 5, 6, 7)
            assert not t.grid_split
            if k >= 32768 or (k >= 16384 and m <= 64):
                assert 0 < t.accumulation_k <= 1024
            if t.accumulation_k:
                assert k % (t.accumulation_k * t.split_k) == 0
                assert t.accumulation_k % (t.stage_k * t.k_unroll) == 0
            if t.dot:
                assert m <= t.block_m and k % 1024 == 0
            else:
                assert t.block_m % (t.waves_m * 16) == 0
                assert t.block_n % (t.waves_n * t.wave_groups_n * 16) == 0


def verify_replays(weight, m, scales):
    """Exercise every publication and reduction with dense inputs."""
    x = torch.randn((m, weight.k), device="cuda", dtype=torch.bfloat16)
    buf = x.new_full((m + 2, weight.n), -99.0)
    out = buf[1:-1]

    def launch():
        gfx1151.matmul_fp8(x, weight, scales, out=out)

    graph = b.graph(launch)
    expected = out.clone()
    assert torch.isfinite(expected).all()
    tile = weight.schedule(m)
    if tile.edge_start:
        # Changing the ownership of the last columns preserves the K order.
        uniform = fixed(weight, replace(tile, edge_start=0, edge_m=0, edge_n=0))
        reference = gfx1151.matmul_fp8(x, uniform, scales)
        assert torch.equal(expected.view(torch.int16), reference.view(torch.int16))
    for _ in range(REPLAYS):
        # A stale or unwritten element must not inherit a previous result.
        out.fill_(float("nan"))
        graph.replay()
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16)), (
            m,
            weight.n,
            weight.k,
            weight.schedule(m),
        )
        assert (buf[0] == -99.0).all() and (buf[-1] == -99.0).all()


def probe(n, k, ms):
    raw = torch.randint(256, (n, k), dtype=torch.uint8, device="cuda")
    raw.masked_fill_((raw & 127) == 127, 0)
    packed = prepare_tuned(raw)
    assert isinstance(packed, gfx1151.Gfx1151Prepared)
    assert packed.data.nbytes == n * k
    rebound = gfx1151.bind_weight(packed.data)
    assert rebound.data.data_ptr() == packed.data.data_ptr()
    assert rebound.padded == (n, k)
    original_shape = packed.data.shape
    scales = 2.0 ** ((torch.arange(n, device="cuda") % 7).float() - 3)
    scalar = scales[:1].clone()
    seen = set()
    samples = 0
    for m in ms:
        # Cover partial row tiles, the final K panel and arbitrary panel boundaries.
        ix = torch.randint(k, (m,), device="cuda")
        ix[0] = k - 1
        if m > 1:
            ix[-1] = 0
        x = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
        x[torch.arange(m, device="cuda"), ix] = 1
        buf = x.new_full((m + 2, n), -99.0)
        ref = raw[:, ix].T.view(torch.float8_e4m3fn).float()
        checks = [(packed, scales), (rebound, scalar)]
        if (m, n, k) == (64, 2816, 4096):
            # Two of four waves publish B, while A stays in registers.
            tile = gfx1151._wmma(64, 32, 32, 4, 1, operand_path="a_registers")
            checks.append((fixed(packed, tile), scales))
        if (m, n, k) == (96, 2816, 4096):
            # There are 768 vectors of A for 512 lanes. With two slots,
            # overfilling the first slot would corrupt the second.
            tile = replace(
                gfx1151._wmma(96, 256, 64, 1, 16),
                operand_path="b_registers",
                lds_buffer_stages=2,
            )
            checks.append((fixed(packed, tile), scales))
        if (m, n, k) == (128, 2816, 4096):
            # Neither operand has an integral vector count per lane. Distinct
            # subsets of the workgroup publish A and B to shared memory.
            tile = gfx1151._wmma(128, 144, 64, 4, 3, prefetch="both", unroll=2)
            checks.append((fixed(packed, tile), scales))
        if m == 97:
            if (n, k) == (8192, 2816):
                t = gfx1151._wmma(
                    96,
                    48,
                    32,
                    3,
                    1,
                    stages=2,
                    order="word",
                    unroll=2,
                    prefetch="b",
                    operand_path="a_registers",
                    weight_cache=7,
                )
                checks.append((fixed(packed, t), scales))
            if (n, k) == (4096, 4096):
                # The second block row has only one valid row, even in
                # the region where several groups share the same columns.
                for t in (
                    gfx1151._wmma(
                        96,
                        64,
                        64,
                        2,
                        2,
                        prefetch="both",
                        order="mid",
                        weight_cache=7,
                        edge=(3840, 32, 64),
                    ),
                    gfx1151._wmma(
                        96,
                        48,
                        64,
                        3,
                        1,
                        prefetch="b",
                        unroll=2,
                        stages=2,
                        operand_path="a_registers",
                        weight_cache=7,
                        edge=(3840, 96, 16),
                    ),
                ):
                    checks.extend(
                        [(fixed(packed, t), scales), (fixed(packed, t), scalar)]
                    )
            # The last workgroup has one valid M row and a partial N panel.
            # Cover the indexing paths even if a later retune changes the winner.
            extra = {
                (2816, 2112): [(48, 3, 1), (144, 3, 3), (192, 2, 4)],
                (4224, 2816): [(256, 2, 8)],
                (6144, 4096): [(320, 2, 10)],
                (8192, 2816): [(416, 2, 13)],
            }
            for width, wm, wn in extra.get((n, k), []):
                t = gfx1151._wmma(96, width, 64, wm, wn, prefetch="both", unroll=2)
                w = fixed(packed, t)
                checks.extend([(w, scales), (w, scalar)])
            if (n, k) == (2816, 2112):
                for preload in ("both", "b"):
                    t = gfx1151._wmma(
                        96,
                        48,
                        64,
                        6,
                        1,
                        stages=2,
                        order="mid",
                        unroll=2,
                        prefetch=preload,
                        operand_path="a_registers",
                    )
                    checks.append((fixed(packed, t), scales))
        for w, s in checks:
            out = buf[1:-1]
            out.fill_(float("nan"))
            y = gfx1151.matmul_fp8(x, w, s, out=out)
            assert y.data_ptr() == out.data_ptr()
            assert torch.equal(y, (ref * s).bfloat16()), (m, n, k, w.schedule(m))
            samples += y.numel()
            assert (buf[0] == -99.0).all() and (buf[-1] == -99.0).all()
            assert (
                w.data.shape == original_shape
                and w.data.data_ptr() == packed.data.data_ptr()
            )
            key = (w.schedule(m), s.numel())
            if key not in seen:
                seen.add(key)
                verify_replays(w, m, s)
    print(
        f"verified {n}x{k} for {len(ms)} row counts and {len(seen)} graph variants",
        flush=True,
    )
    return {"n": n, "k": k, "one_hot_elements": samples, "graphs": len(seen)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", nargs="+", choices=list(b.CASES), default=list(b.CASES))
    p.add_argument(
        "--static", action="store_true", help="Only check configuration invariants"
    )
    p.add_argument("--record", type=Path, help="Record a successful GPU validation")
    p.add_argument(
        "--ms",
        type=int,
        nargs="+",
        default=[
            *CEILINGS,
            1,
            3,
            5,
            9,
            15,
            17,
            23,
            31,
            33,
            47,
            49,
            63,
            65,
            77,
            95,
            97,
            127,
            129,
            191,
            193,
            255,
            257,
            383,
            385,
            511,
            513,
            767,
            769,
            1023,
            1025,
            *[size + delta for size in PREFILLS for delta in (-1, 0, 1)],
            1537,
            2048,
            2049,
            4096,
            4097,
            8192,
        ],
    )
    args = p.parse_args()
    if args.static and args.record:
        p.error("--record requires the GPU checks")
    dimensions()
    verify_choices()
    if not args.static:
        device = b.setup()
        torch.manual_seed(SEED)
        weights = {(b.CASES[key]["n"], b.CASES[key]["k"]) for key in args.cases}
        sizes = sorted(set(args.ms))
        checks = [probe(n, k, sizes) for n, k in sorted(weights)]
        # The generic path remains available for other, unaligned shapes.
        raw = torch.zeros((33, 145), dtype=torch.uint8, device="cuda")
        assert not isinstance(gfx1151.prepare_once(raw), gfx1151.Gfx1151Prepared)
        assert isinstance(prepare_tuned(raw), Tuned)
        if args.record:
            record = {
                "device": device,
                "seed": SEED,
                "ms": sizes,
                "replays_per_graph": REPLAYS,
                "harness": digest(Path(__file__)),
                "kernel": digest(Path(gfx1151.kernel.__file__)),
                "selector": digest(Path(gfx1151.__file__)),
                "profiles": digest(RESULTS / "candidates.json.gz"),
                "checked": checks,
            }
            args.record.write_text(json.dumps(record, indent=2) + "\n")
