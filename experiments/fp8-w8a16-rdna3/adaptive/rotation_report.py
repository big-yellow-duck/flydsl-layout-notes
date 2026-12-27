"""Recompute paired comparisons and summarize hardware counters from saved runs."""

import json
from statistics import geometric_mean, median

from rotation import ALL_M, PROTOCOL_WEIGHTS, RESULTS, TESTS, compare


def timings():
    groups = {}
    for source in PROTOCOL_WEIGHTS:
        record = json.loads((RESULTS / f"{source}-test.json").read_text())
        assert record["tests"] == TESTS and list(map(int, record["cases"])) == list(
            ALL_M
        )
        for row in record["cases"].values():
            samples = row["samples_us"]
            assert len(samples) == 3
            for v, t in row["us"].items():
                assert all(len(s[v]) == 11 for s in samples)
                assert median(x for s in samples for x in s[v]) == t
            for pair, result in row["comparisons"].items():
                a, b = pair.split("/")
                assert result == compare(samples, a, b, TESTS)
                if a in ("plain", "rotated") and b != "plain":
                    groups.setdefault(pair, []).append(
                        (
                            result["paired_median"],
                            result["win"],
                            row["comparisons"][f"{b}/{a}"]["win"],
                        )
                    )
    print("time ratio, cases, geometric mean, minimum, maximum, wins, losses")
    for pair, rows in groups.items():
        ratios, wins, losses = zip(*rows, strict=True)
        print(
            pair,
            len(rows),
            round(geometric_mean(ratios), 4),
            round(min(ratios), 4),
            round(max(ratios), 4),
            sum(wins),
            sum(losses),
        )


def counters():
    records = json.loads((RESULTS / "counters.json").read_text())
    print("source M variant VGPR scratch LDS VALU LDS_wait external_read_MiB")
    for row in records:
        samples = row["samples"]
        assert all(len(s) == 3 for s in samples.values())
        traffic = median(
            sum(
                size * samples[f"GL2C_EA_RDREQ_{size}B_sum"][i]
                for size in (32, 64, 96, 128)
            )
            for i in range(3)
        )
        print(
            row["source"],
            row["m"],
            row["variant"],
            row["vgpr"],
            row["scratch"],
            row["lds_bytes"],
            median(samples["SQ_INSTS_VALU_sum"]),
            median(samples["SQ_WAIT_INST_LDS_sum"]),
            round(traffic / 2**20, 2),
        )


if __name__ == "__main__":
    timings()
    counters()
