"""Fixed BF16 snapshots and per-replay HIP events for the 272-output HC projection."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from hc_gated import bench as clock
from lab1151 import graph_events

from . import bench
from .grid import ROOT, RUNS, read

FOLDER = RUNS / "dec31/down"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get_input(m):
    root = RUNS / "dec31" / ("bf16" if m <= 512 else "bf16_hc")
    meta, *rows = map(json.loads, (root / "capture.jsonl").read_text().splitlines())
    assert meta["kv"] == "bfloat16" and meta["dtype"] == "torch.bfloat16"
    (row,) = [r for r in rows if r["m"] == m]
    assert row["qsa_bf16"][str(m)] == 10
    path = root / "hc" / f"{m}.safetensors"
    digest = sha(path)
    assert digest == row["sha256"]["hc"]
    return path, digest


def main(args):
    FOLDER.mkdir(exist_ok=True)
    snapshot = FOLDER / "hc_inputs"
    snapshot.mkdir(exist_ok=True)
    sources = {
        f.name: sha(f)
        for f in (
            Path(__file__),
            Path(bench.__file__),
            Path(graph_events.__file__),
            Path(clock.__file__),
            ROOT / (args.plan + ".json"),
        )
    }
    inputs = {}
    for key in read(args.plan):
        m = int(key.split("/")[1])
        path, inputs[key] = get_input(m)
        link = snapshot / path.name
        if not link.exists():
            link.symlink_to(path)
        assert link.samefile(path)
    base_trial = clock.trial

    def trial(*a, **kw):
        return {**base_trial(*a, **kw), "clock": graph_events.CLOCK}

    args.tag = str(FOLDER / args.tag)
    with (
        patch.object(bench, "RUNS", FOLDER),
        patch.object(clock, "sample", graph_events.sample),
        patch.object(clock, "trial", trial),
    ):
        if args.plan in ("visit_grid", "visit_hold"):
            # This family stores the matching origin separately for a
            # byte comparison before timing each workgroup order.
            from . import event_graph, visit, visit_strip

            assert args.hold == (args.plan == "visit_hold")
            for module in (visit, visit_strip):
                path = Path(module.__file__)
                sources[path.name] = sha(path)
            with patch.object(event_graph, "trial", trial):
                visit.run(args)
        elif args.plan == "rows_grid":
            from . import rows_control

            for module in (rows_control, rows_control.partial):
                path = Path(module.__file__)
                sources[path.name] = sha(path)
            rows_control.run(args)
        else:
            bench.run(args)
    output = Path(args.tag + ".jsonl")
    with Path(args.tag + ".manifest.json").open("x") as f:
        json.dump(
            {"inputs": inputs, "source": sources, "results": sha(output)}, f, indent=2
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("plan")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--hold", action="store_true")
    p.add_argument("--profile", action="store_true")
    main(p.parse_args())
