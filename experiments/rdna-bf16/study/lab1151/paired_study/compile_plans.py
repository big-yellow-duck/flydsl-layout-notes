"""Offline spill and duplicate checks on the actual captured pair specializations."""

import argparse
import json
import os
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import flydsl.expr as fx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab1151.isa import inspect_code
from lab1151.paired_study.prepare import prepare
from nominate import F, read, write


def compile_spec(shape, spec, ts, seen):
    p = prepare(shape, spec)
    kernel = p.compile(ts, fx.Stream(None), compile_only=True)
    stats = inspect_code(kernel)
    assert stats["wavefront_size"] == 32
    assert stats["dot"] or stats["wmma"]
    assert stats["group_segment_fixed_size"] <= 65536
    bad = any(
        stats[k]
        for k in (
            "scratch",
            "private_segment_fixed_size",
            "vgpr_spill_count",
            "sgpr_spill_count",
        )
    )
    why = "spill" if bad else "duplicate" if stats["digest"] in seen else "keep"
    seen.add(stats["digest"])
    return dict(spec=spec, status=why, **stats)


def run(prefix):
    plans = read(F / f"{prefix}.json")
    counters = Counter()
    retained = {}
    with (
        torch.inference_mode(),
        patch.object(torch.cuda, "device", side_effect=nullcontext),
        patch.object(torch.cuda, "current_stream", return_value=None),
        (F / f"{prefix}.isa.jsonl").open("x") as out,
    ):
        for key, specs in plans.items():
            shape = tuple(map(int, key.split("/")[1:]))
            m, n, b, k, s, sb = shape
            x = torch.empty((m, k), dtype=torch.bfloat16)
            ts = (
                x,
                x.new_empty((n, s))[:, :k],
                x.new_empty((m, n)),
                x.new_empty((b, sb))[:, :k],
                x.new_empty((m, b)),
            )
            seen = set()
            valid = []
            for spec in specs:
                rec = compile_spec(shape, spec, ts, seen)
                print(json.dumps(dict(key=key, **rec)), file=out, flush=True)
                counters[rec["status"]] += 1
                if rec["status"] == "keep":
                    valid.append(spec)
            if valid:
                retained[key] = valid
            print(key, len(valid), counters, flush=True)
    write(F / f"{prefix}.valid.json", retained)


if __name__ == "__main__":
    assert os.environ["ROCR_VISIBLE_DEVICES"] == ""
    assert os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    p = argparse.ArgumentParser()
    p.add_argument("plan", nargs="+")
    for name in p.parse_args().plan:
        run(name)
