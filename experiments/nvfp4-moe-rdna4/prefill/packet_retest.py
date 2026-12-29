"""Repeat the one promising K64 packet case on GPU 1, including conversion."""

import argparse
from pathlib import Path
from statistics import median

import torch
from common import SHAPES, append, capture, device, digest, error, load, matched_inputs
from compare import reference
from lane_packets import description, transform
from locked_layout import compare
from tune import incompatible, interleaved_graphs, restore, rows

MODEL, M = "Qwen3.8", 2048
CAPTURES = 3
ROUNDS = 32
TIME_US = 10000
TESTS = {
    "screen": ("previous", "packet"),
    "resident": ("boundary", "packet"),
    "combined": ("boundary", "combined"),
    "fresh": ("fresh_control", "fresh"),
}


def choices(screen, reference_path):
    records = rows(screen)
    assert next(records)["device"]["rocr"] == "0"
    winners = []
    for r in records:
        trial = min(
            (t for t in r["runs"] if t.get("kind") == "prepared"),
            key=lambda v: median(v["us"]),
        )
        if trial["paired"]["both_halves"]:
            winners.append((r, trial))
    ((sample, trial),) = winners
    assert (sample["model"], sample["m"]) == (MODEL, M)
    before = restore(sample["runs"][0]["plan"])
    packet = restore(trial["plan"])
    assert packet[1:] == before[1:]
    assert description(packet[0]) == 194 and description(packet[1]) == 0
    items = rows(reference_path)
    assert next(items)["device"]["rocr"] == "1"
    chosen = next(t for t in items if (t["model"], t["m"]) == (MODEL, M))
    assert chosen["changes"]["selector"]
    boundary = restore(chosen["selector"])
    assert not any(map(description, boundary[:2]))
    mixed = (packet[0], *boundary[1:])
    plans = {
        "previous": before,
        "packet": packet,
        "boundary": boundary,
        "combined": mixed,
    }
    for plan in plans.values():
        assert not incompatible(SHAPES[MODEL], plan)
    return plans


def verify(r, h):
    assert h["captures"] == CAPTURES and h["rounds"] == ROUNDS
    assert r["offset"] in (0, 2111) and r["copies"] == 1
    assert len(r["locations"]) == 2
    for place in r["locations"]:
        times = place["us"]
        assert set(times) == {
            "previous",
            "packet",
            "combined",
            "boundary",
            "fresh",
            "fresh_control",
            "convert",
        }
        assert set(place["checks"]) == set(times) - {"convert"}
        assert all(len(v) == CAPTURES for v in place["checks"].values())
        assert set(place["paired"]) == set(TESTS)
        for key, (a, b) in TESTS.items():
            assert place["paired"][key] == compare(times[a], times[b], CAPTURES)


def trial(module, plans, offset):
    h, i, e, k = SHAPES[MODEL]
    case = matched_inputs(MODEL, M, offset=offset, mib=256)
    x, banks, wt, ids, act, counts, seed = case
    expected = reference(case, module)
    out = torch.empty_like(x)
    (raw,) = banks
    packed = list(raw)
    for p in (0, 2):
        packed[p] = torch.empty_like(raw[p])
    pool = {}
    configs = {}
    for name, plan in plans.items():
        config = module.Plan(*plan)
        workspace = {}
        for key, size, dtype in module._workspace_spec((M, h, e, i, k), config):
            loc = key, size, dtype
            if loc not in pool:
                pool[loc] = torch.empty(size, dtype=dtype, device=x.device)
            workspace[key] = pool[loc]
        configs[name] = config, workspace

    def convert():
        transform(raw[0], 16, out=packed[0])
        transform(raw[2], 16, out=packed[2], scales=True)

    def run(name):
        if name in ("convert", "fresh"):
            convert()
            if name == "convert":
                return
        code = "combined" if name == "fresh" else name
        bank = packed if code in ("packet", "combined") else raw
        cfg, workspace = configs[code]
        module.moe_nvfp4(
            x, *bank, wt, ids, activation=act, workspace=workspace, out=out, config=cfg
        )

    records = []
    raw = list(raw)
    for position in range(2):
        if position:
            for p in (0, 2):
                packed[p].copy_(raw[p])
                raw[p], packed[p] = packed[p], raw[p]
        convert()
        for p in (0, 2):
            assert torch.equal(
                transform(packed[p], 16, scales=p == 2, inverse=True), raw[p]
            )
        us = {}
        checks = {}
        # Keep the copy workload out of the resident timing rotation.
        for names in (tuple(plans), ("boundary", "fresh", "convert")):
            groups = {}
            for name in reversed(names) if position else names:
                groups[name] = []
                for _ in range(CAPTURES):
                    out.fill_(float("nan"))
                    graph = capture(lambda name=name: run(name))
                    groups[name].append(graph)
                    if name != "convert":
                        checks.setdefault(
                            "fresh_control"
                            if name == "boundary" and name in us
                            else name,
                            [],
                        ).append(error(out, expected))
            times = interleaved_graphs(groups, CAPTURES, ROUNDS, TIME_US, 1)
            if "boundary" in us:
                times["fresh_control"] = times.pop("boundary")
            us.update(times)
        paired = {key: compare(us[a], us[b], CAPTURES) for key, (a, b) in TESTS.items()}
        records.append({"us": us, "paired": paired, "checks": checks})
        print(
            offset,
            position,
            {name: round(median(t), 2) for name, t in us.items()},
            {key: round(p["saved_pct"], 3) for key, p in paired.items()},
            flush=True,
        )
    return {
        "model": MODEL,
        "m": M,
        "offset": offset,
        "seed": seed,
        "copies": 1,
        "counts": counts,
        "locations": records,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "screen", "reference", "out"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    assert not a.out.exists()
    plans = choices(a.screen, a.reference)
    header = {
        "source": digest(a.source),
        "screen": digest(a.screen),
        "reference": digest(a.reference),
        "driver": digest(__file__),
        "device": device(),
        "mib": 256,
        "plans": plans,
        "captures": CAPTURES,
        "rounds": ROUNDS,
        "time_us": TIME_US,
    }
    assert header["device"]["rocr"] == "1"
    append(a.out, header)
    module = load(a.source)
    for offset in (0, 2111):
        record = trial(module, plans, offset)
        verify(record, header)
        append(a.out, record)


if __name__ == "__main__":
    main()
