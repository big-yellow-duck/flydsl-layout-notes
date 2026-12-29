"""Nominate ordinary checkpoint implementations for a fresh run on GPU 1."""

from collections import defaultdict
from functools import cache
from pathlib import Path

from check_stages import unsplit
from common import SHAPES
from outcomes import passed
from rank import canonical
from records import materialize
from tune import incompatible, restore, rows

ROOT = Path(__file__).resolve().parent
CHECK_WORKLISTS = True
STUDIES = (
    "values",
    "drain",
    "lds",
    "rebal",
    "lead",
    "mixed",
    "dotpairs",
    "stable",
    "joint",
    "planes",
    "neighbor",
    "groups",
    "fastpath",
    "pulse",
    "folded",
    "streamed",
    "boundary",
    "bprod",
    "bundled",
    "reads",
    "columns",
    "siblings",
    "together",
    "pumped",
    "arrivals",
    "ranges",
    "interior",
    "wider",
    "kpair",
    "rolling",
)


def translate(tile, study):
    if len(tile) != 7:
        return tile
    tag = tile[6]
    # Prepared checkpoints have a different input contract. Screen only
    # kernels that use the original E2M1 bytes and original K16 scales.
    assert not (tag >> 126) & ((1 << 18) - 1)
    if study == "lead":
        # The independent lead and row distribution studies reused bits
        # 160 and 161. The combined kernel gives each field its own space.
        lead = (tag >> 160) & 7
        assert tag >> 163 == 0
        tag = (tag & ~(7 << 160)) | (lead << 168)
    return *tile[:6], tag


def proposals(paths, studies):
    results = defaultdict(dict)
    for study in studies:
        data = rows(paths[study + "-check"])
        header = next(data)
        assert header["device"]["rocr"] == "0" and header["mib"] == 256
        assert header["captures"] >= 2
        for sample in data:
            model, m = sample["model"], sample["m"]
            for trial in sample["runs"]:
                if trial["kind"] in ("current", "schedule") or "paired" not in trial:
                    continue
                if not passed(trial):
                    continue
                g, d, direct, post = restore(trial["plan"])
                plan = canonical(
                    (translate(g, study), translate(d, study), direct, post)
                )
                assert not incompatible(SHAPES[model], plan)
                results[model, m].setdefault(plan, study)
    return results


@cache
def candidates():
    with materialize(ROOT / "results") as (paths, _):
        return proposals(paths, STUDIES)


def controls(plans):
    # Keep each matched baseline in the local comparison. A timing from
    # the first card cannot establish a speedup on the reference card.
    yield from dict.fromkeys(p for plan in plans for p in (plan, unsplit(plan)))


def options(table, model, m):
    yield from controls(candidates().get((model, m), ()))


if __name__ == "__main__":
    from collections import Counter

    plans = candidates()
    print(len(plans), "cases", sum(map(len, plans.values())), "proposals")
    print(Counter(source for c in plans.values() for source in c.values()))
