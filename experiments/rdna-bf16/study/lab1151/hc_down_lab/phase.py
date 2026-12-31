"""M256: vary K-stage alignment while holding the 256+16 output layout fixed."""

import argparse
import csv
import hashlib
import json
import os
from dataclasses import asdict
from statistics import median

from .grid import ROOT, RUNS, read, records, route, save

BASE = RUNS / "dec31/down"
KEY = route(256)


def layouts(name):
    if name == "phase":
        for bk, waves in ((512, 8), (256, 8), (256, 4)):
            for first in (1, 0):
                for shift in (1, 0, 2, 4, 3, 6, 7, 5):
                    yield 32, 64, bk, waves, shift, first
        return
    # Keep the held 160-wave result first. Vary workgroup count and
    # per-wave unroll independently around the four-wave optimum.
    yield 32, 64, 256, 4, 1, 0
    for bm, bn, waves in (
        (32, 64, 2),
        (32, 64, 4),
        (64, 32, 4),
        (64, 32, 8),
        (32, 32, 2),
        (32, 32, 4),
        (16, 64, 4),
        (64, 64, 4),
    ):
        for bk in (128, 256):
            if (bm + bn) * bk > 8192 * waves or (bm, bn, bk, waves) == (32, 64, 256, 4):
                continue
            for shift in (1, 2, 4):
                for first in (0, 1):
                    yield bm, bn, bk, waves, shift, first


def build(name):
    assert os.environ["ROCR_VISIBLE_DEVICES"] == ""
    assert os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    from . import isa, strip_down

    rows, plans, seen = [], [], set()
    # Shift zero synchronizes all K starts; even shifts bring adjacent
    # column groups back to the same stage after eight row tiles.
    for layout in layouts(name):
        cfg = strip_down.Config(*layout)
        spec = {"kernel": "strip_down", **asdict(cfg)}
        info = isa.inspect(256, strip_down, cfg)
        rows.append({**spec, **info})
        if not info["spills"] and info["digest"] not in seen:
            plans.append(spec)
            seen.add(info["digest"])
    previous = "width_hold" if name == "phase" else str(BASE / "phase_hold")
    assert plans[0] == read(previous)[KEY]["candidate"]
    records(name + "_isa", rows)
    save(name + "_grid", {KEY: plans})
    print(len(rows), "builds;", len(plans), "distinct spill-free plans")


def guard(name):
    import torch

    from .guard import check

    torch.manual_seed(738541)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        a = torch.empty((256, 8192), device="cuda", dtype=torch.bfloat16)
        raw = a.new_full((272, 8256), float("nan"))
        rows = []
        for spec in read(name + "_grid")[KEY]:
            errors = check(spec, a, raw[:, :8192], True)
            assert torch.isnan(raw[:, 8192:]).all()
            rows.append({**spec, "max_error": max(errors)})
        records(name + "_guard", rows)
        print(
            len(rows), "guards; worst relative error", max(r["max_error"] for r in rows)
        )


def checked(label):
    from .report import load

    path = BASE / label
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    assert (
        manifest["results"]
        == hashlib.sha256(path.with_suffix(".jsonl").read_bytes()).hexdigest()
    )
    assert (
        manifest["inputs"][KEY]
        == hashlib.sha256((BASE / "hc_inputs/256.safetensors").read_bytes()).hexdigest()
    )
    data = load(str(path))
    assert list(data) == [KEY] and data[KEY]["clock"] == "hip_event_per_replay"
    return data[KEY]


def freeze(name):
    r = checked(name)
    assert r["specs"] == ["stock", "stock", *read(name + "_grid")[KEY]]
    assert r["copies"] == 16 and len(r["orders"]) == 12
    times = r["times"]["rotate"]
    good = [i for i in range(3, len(times)) if r["errors"][i][0] < 0.003]
    best = min(good, key=lambda i: median(times[i]))
    print(
        "stock, duplicate, incumbent, challenger (us):",
        [round(median(times[i]), 3) for i in (0, 1, 2, best)],
        r["specs"][best],
    )
    save(
        str(BASE / (name + "_hold")),
        {KEY: {"current": r["specs"][2], "candidate": r["specs"][best]}},
    )


def verify(name):
    from .report import verify as verify_pair

    for suffix in ("_a", "_b"):
        checked(name + suffix)
    verify_pair(str(BASE / name))


def counters(name):
    from hc_gated.dot_lab.subwave_audit import decode
    from lab1151.summarize_pmc import profile_samples

    tag = BASE / ("pmc_" + name)
    raw, bad, batches = profile_samples(tag, decode, complete=True)
    assert len(raw) == 20 and not bad and set(batches) == {(0, i) for i in range(4)}
    with (ROOT / (name + "_isa.csv")).open() as f:
        isa = list(csv.DictReader(f))
    plan = read(str(BASE / (name + "_hold")))[KEY]
    specs = ["stock", plan["current"], plan["current"], plan["candidate"]]
    result = json.loads(tag.with_suffix(".jsonl").read_text())
    assert result["key"] == KEY and result["specs"] == specs and result["copies"] == 1
    rows = []
    for i, spec in enumerate(specs):
        reps = batches[0, i]
        assert set(reps) == set(range(5)) and all(len(v) == 1 for v in reps.values())
        calls = [v[0] for v in reps.values()]
        if i:
            (meta,) = [r for r in isa if all(r[k] == str(v) for k, v in spec.items())]
            for call in calls:
                assert call["Scratch_Size"] == 0
                assert call["SQ_WAVES_sum"] == int(meta["wave_count"])
                assert call["SQ_INSTS_TEX_LOAD_sum"] == int(meta["expected_loads"])
                assert call["SQ_INSTS_TEX_STORE_sum"] == int(meta["expected_stores"])
        rows.append(
            {
                "slot": i,
                **{
                    k: median(c[k] for c in calls)
                    for k in (
                        "FETCH_SIZE",
                        "SQ_WAVES_sum",
                        "SQ_INSTS_ALL_sum",
                        "SQ_INSTS_TEX_LOAD_sum",
                        "SQ_INSTS_TEX_STORE_sum",
                        "LDS_Block_Size",
                        "VGPR_Count",
                    )
                },
            }
        )
        print(rows[-1])
    records(str(tag) + "_summary", rows)


if __name__ == "__main__":
    actions = {fn.__name__: fn for fn in (build, guard, freeze, verify, counters)}
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=actions)
    p.add_argument("--name", choices=("phase", "balance"), default="phase")
    args = p.parse_args()
    actions[args.action](args.name)
