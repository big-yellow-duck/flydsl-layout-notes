"""Validate staged GDN stores against complete, previously compiled trial binaries."""

import argparse
import csv
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import sys

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--staging", type=Path)
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    if a.staging:
        sys.path.insert(0, str(a.staging.resolve()))
    import torch
    import flydsl.expr as fx
    from lab1151.isa import inspect_code
    from lab1100.rdna_linear import paired

    if a.staging:
        assert Path(paired.__file__).is_relative_to(a.staging.resolve())
    counters = Counter()
    with (
        torch.inference_mode(),
        patch.object(torch.cuda, "device", side_effect=nullcontext),
        patch.object(torch.cuda, "current_stream", return_value=None),
        a.dest.open("x") as out,
    ):
        for base in ("dual", "qsa"):
            with (ROOT / "runs" / f"{base}_tail_isa.csv").open() as f:
                for r in csv.DictReader(f):
                    if r["decision"] != "test":
                        continue
                    spec = json.loads(r["spec"])
                    mode = (
                        "uniform" if spec["config"].get("uniform_tail") else "separate"
                    )
                    shape = tuple(map(int, r["key"].split("/")[1:]))
                    m, n, aux, k, s, t = shape
                    which = (mode, spec["config"]["kernel"], n, aux, spec["order"])
                    try:
                        plan = paired.prepare(shape, spec)
                    except ValueError:
                        if mode == "uniform":
                            raise
                        counters["excluded_guard"] += 1
                        continue
                    if not a.all and mode != "uniform" and counters[which] >= 2:
                        continue
                    x = torch.empty((m, k), dtype=torch.bfloat16)
                    tensors = (
                        x,
                        x.new_empty((n, s))[:, :k],
                        x.new_empty((m, n)),
                        x.new_empty((aux, t))[:, :k],
                        x.new_empty((m, aux)),
                    )
                    stats = inspect_code(
                        plan.compile(tensors, fx.Stream(None), compile_only=True)
                    )
                    same = stats["digest"] == r["digest"]
                    assert not any(
                        stats[key]
                        for key in (
                            "vgpr_spill_count",
                            "sgpr_spill_count",
                            "private_segment_fixed_size",
                            "scratch",
                        )
                    )
                    result = dict(
                        key=r["key"],
                        spec=spec,
                        match=same,
                        reference=r["digest"],
                        **stats,
                    )
                    print(json.dumps(result, sort_keys=True), file=out, flush=True)
                    counters[which] += 1
                    counters["checked"] += 1
                    counters["matched"] += int(same)
            print(
                base,
                counters["checked"],
                counters["matched"],
                counters["excluded_guard"],
                flush=True,
            )
    assert counters["checked"] == counters["matched"] > 0


if __name__ == "__main__":
    main()
