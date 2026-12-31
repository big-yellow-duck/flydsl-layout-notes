"""Cross-check the delimited gfx1151 counter medians with the exact ISA."""

import argparse
import json

from summarize_pmc import profile_samples
from summarize_pmc import read as counters

from .report import read


def inspect(tag, name):
    assert "/" not in tag and "/" not in name
    isa = read(name + "_isa")
    source = "../epilogue_lab/" + tag
    rows = counters(source)
    _, _, valid = profile_samples(
        source, lambda marker: map(int, marker[1:].split("_"))
    )
    checked = 0
    expected = {(r["key"], r["idx"]) for r in isa}
    for row in rows:
        spec = json.loads(row["spec"])
        if isinstance(spec, str):
            continue
        key = row["route"]
        (compiled,) = [r for r in isa if r["key"] == key and r["spec"] == spec]
        expected.remove((key, compiled["idx"]))
        st = compiled["stats"]
        assert not any(
            st[k]
            for k in (
                "scratch",
                "private_segment_fixed_size",
                "vgpr_spill_count",
                "sgpr_spill_count",
            )
        )
        assert row["kernels"] == 1 and row["replays"] >= 3
        assert row["Scratch_Size"] == 0 and st["wavefront_size"] == 32
        m, n, _, _ = compiled["shape"]
        if spec["kernel"] == "vector_store":
            bm = spec.get("group_tile_m", 64)
            bn = 64 if bm == 256 else 128
            width = 2 if spec.get("exchange") else bn // 32
            wave_count = min(8, bm // 16)
            assert not m % bm
        else:
            bm, bn = spec["group_tile_m"], spec["group_tile_n"]
            width = spec.get("width", 1) % 10
            wave_count = spec["waves_m"] * spec["waves_n"]
        assert not n % bn
        # Some scalar controls use hardware bounds checks at the M edge.
        # Their masked final row still issues complete store instructions.
        blocks = (m + bm - 1) // bm
        waves = blocks * (n // bn) * wave_count
        stores = blocks * bm * n // (32 * width)
        assert st["stores"] * waves == stores
        assert row["Grid_Size"] == waves * 32
        if "SQ_WAVES_sum" in row:
            assert row["SQ_WAVES_sum"] == waves
        for dispatches in valid[row["tag"]].values():
            (sample,) = dispatches
            assert sample["Grid_Size"] == waves * 32
            assert sample["Scratch_Size"] == 0
            assert sample["SQ_INSTS_TEX_STORE_sum"] == stores
            assert sample["LDS_Block_Size"] == st["group_segment_fixed_size"]
            assert sample["VGPR_Count"] >= st["vgpr_count"]
            if "SQ_WAVES_sum" in sample:
                assert sample["SQ_WAVES_sum"] == waves
            checked += 1
        print(
            key,
            spec["kernel"],
            width,
            row["symbol"],
            "replays",
            row["replays"],
            "expected stores",
            stores,
            "measured",
            row.get("SQ_INSTS_TEX_STORE_sum"),
            "instructions",
            row.get("SQ_INSTS_ALL_sum"),
            "fetch KiB",
            row.get("FETCH_SIZE"),
            "VGPR requested/allocated",
            st["vgpr_count"],
            row["VGPR_Count"],
            "LDS",
            row["LDS_Block_Size"],
            "bank conflicts",
            row.get("SQC_LDS_BANK_CONFLICT_sum"),
        )
        assert row["SQ_INSTS_TEX_STORE_sum"] == stores
    assert not expected, ("missing counter samples", expected)
    print("Checked individual FlyDSL dispatches", checked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("plan")
    args = parser.parse_args()
    inspect(args.tag, args.plan)
