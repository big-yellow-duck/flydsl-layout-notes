"""Verify paired samples, including the comparisons that isolate N grouping."""

import json
from statistics import geometric_mean, median

from adaptive import Config
from wave_n import PROTOCOL_WEIGHTS, RESULTS, SIZES, TESTS, comparisons
from wave_n_projection import summary


def timings(tag, sizes):
    by_pair = {}
    count = 0
    for source in PROTOCOL_WEIGHTS:
        data = json.loads((RESULTS / f"{source}-{tag}.json").read_text())
        assert data["tests"] == TESTS and tuple(map(int, data["cases"])) == sizes
        for m, row in data["cases"].items():
            samples = row["samples_us"]
            assert len(samples) == 3
            for name, t in row["us"].items():
                assert all(len(s[name]) == 11 for s in samples)
                assert median(x for s in samples for x in s[name]) == t
            variants = [v for v in row["tiles"] if v not in ("plain", "rotated")]
            pairs = comparisons(samples, variants)
            assert row["comparisons"] == pairs
            count += len(pairs)
            for key, result in pairs.items():
                a, b = key.split("/")
                if (
                    a
                    not in (
                        "plain",
                        "rotated",
                        "reg1",
                        "private1",
                        "reg1-n32-s4",
                        "plain-reg1-n32-s4",
                        "plain-reg2-n32-s4",
                    )
                    or b not in variants
                ):
                    continue
                if a == "plain" and result["win"]:
                    print(source, m, key, "win", round(result["paired_median"], 4))
                by_pair.setdefault(key, []).append(
                    (result["paired_median"], result["win"], pairs[f"{b}/{a}"]["win"])
                )
    print(tag, count, "directional comparisons")
    print("control/candidate cases geometric_mean minimum maximum wins losses")
    for key, rows in sorted(by_pair.items()):
        ratios, wins, losses = zip(*rows, strict=True)
        print(
            key,
            len(rows),
            round(geometric_mean(ratios), 4),
            round(min(ratios), 4),
            round(max(ratios), 4),
            sum(wins),
            sum(losses),
        )
    return count


def counters():
    rows = json.loads((RESULTS / "counters.json").read_text())
    print("source M config VGPR scratch LDS VALU TEX_load LDS_inst LDS_wait")
    for row in rows:
        # rocprofv3 reports the allocation in multiples of 512 bytes.
        requested = Config(**row["tile"]).lds_bytes
        assert ((requested + 511) // 512) * 512 == row["lds_bytes"]
        samples = row["samples"]
        assert all(len(s) == 3 for s in samples.values())
        print(
            row["source"],
            row["m"],
            row["variant"],
            row["vgpr"],
            row["scratch"],
            row["lds_bytes"],
            *(
                median(samples[k])
                for k in (
                    "SQ_INSTS_VALU_sum",
                    "SQ_INSTS_TEX_LOAD_sum",
                    "SQ_INSTS_LDS_sum",
                    "SQ_WAIT_INST_LDS_sum",
                )
            ),
        )


if __name__ == "__main__":
    count = timings("test", SIZES)
    count += timings("matched", (33, 40, 48, 56, 64))
    count += summary()
    assert count <= TESTS
    counters()
