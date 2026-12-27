"""Check the saved experiments and summarize paired ratios and profiler medians."""

import json
from statistics import geometric_mean, median

from adaptive import Config
from strategies import RESULTS, TESTS, compare, ratios
from tuned import _SHARED


def counters(filename="counters.json"):
    records = json.loads((RESULTS / filename).read_text())
    print(
        "source suffix M variant VGPR scratch LDS KiB VALU TEX LDS LDS_wait (millions) GL2 external read MiB"
    )
    for row in records:
        samples = row["samples"]
        t = Config(**row["tile"])
        assert (t.lds_bytes + 511) // 512 * 512 == row["lds_bytes"], row
        assert all(len(s) == 3 for s in samples.values())
        read = median(
            sum(
                size * samples[f"GL2C_EA_RDREQ_{size}B_sum"][i]
                for size in (32, 64, 96, 128)
            )
            for i in range(3)
        )
        print(
            row["source"],
            row["suffix"],
            row["m"],
            row["variant"],
            row["vgpr"],
            row["scratch"],
            row["lds_bytes"] / 1024,
            *(
                round(median(samples[key]) / 1e6, 3)
                for key in (
                    "SQ_INSTS_VALU_sum",
                    "SQ_INSTS_TEX_LOAD_sum",
                    "SQ_INSTS_LDS_sum",
                    "SQ_WAIT_INST_LDS_sum",
                )
            ),
            round(read / 2**20, 2),
        )
    return len(records)


def timings():
    groups = {}
    cases = 0
    tested = 0
    for path in sorted(RESULTS.glob("*-*.json")):
        data = json.loads(path.read_text())
        if isinstance(data, list):
            continue
        if data["family"] == "range":
            assert set(map(int, data["cases"])) == set(range(17, 33))
            assert all(
                row["tiles"]["shared64"] == vars(_SHARED)
                for row in data["cases"].values()
            )
        for m, row in data["cases"].items():
            samples = row["samples_us"]
            assert len(samples) == len(data["seeds"]) == (3 if data["tests"] else 1)
            for label, us in row["us"].items():
                assert all(
                    len(seed[label]) == (11 if data["tests"] else 6) for seed in samples
                )
                assert us == median(t for seed in samples for t in seed[label])
            if not data["tests"]:
                cases += len(row["tiles"]) - 1
                r = ratios(row)
                best = max(r, key=r.get)
                print(path.stem, m, best, round(r[best], 4))
                continue
            pairs = row["comparisons"]
            assert data["tests"] == TESTS
            for pair, stats in pairs.items():
                a, b = pair.split("/")
                assert stats == compare(samples, a, b, TESTS)
                tested += 1
                if a not in ("base", "03") and not (
                    a.endswith("-control") and a == b + "-control"
                ):
                    continue
                family = path.stem if data["family"] == "range" else data["family"]
                name = (family, pair)
                groups.setdefault(name, []).append(
                    (stats["paired_median"], stats["win"], pairs[f"{b}/{a}"]["win"])
                )
                if stats["win"]:
                    print(
                        "win", data["source"], m, pair, round(stats["paired_median"], 4)
                    )
    assert tested <= TESTS
    print("screen trials", cases, "directional comparisons", tested)
    for name, rows in sorted(groups.items()):
        r, w, l = zip(*rows, strict=True)
        print(
            *name,
            len(rows),
            *(round(x, 4) for x in (geometric_mean(r), min(r), max(r))),
            sum(w),
            sum(l),
        )


if __name__ == "__main__":
    timings()
    profiled = sum(
        counters(name)
        for name in ("counters.json", "counters-refined.json", "counters-shared.json")
    )
    print("profiled cases", profiled)
