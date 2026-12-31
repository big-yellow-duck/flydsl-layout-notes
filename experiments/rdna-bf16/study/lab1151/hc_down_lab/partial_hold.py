"""Replay only the guarded partial-row finalists through the private resolver."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from lab1151.rdna_linear.execute import reuse_launch

from rdna_linear import ops

from . import anchor, controlled, rows_control
from .grid import read
from .strip_package import partial


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int, choices=(0, 1))
    idx = parser.parse_args().index
    name = "partial_tiles"
    plan = read(str(anchor.BASE / name))
    guards = list(
        map(json.loads, (anchor.BASE / "rows.guard.jsonl").read_text().splitlines())
    )
    assert len(plan) == 5
    for key, row in plan.items():
        assert any(
            g["key"] == key
            and g["spec"] == row["candidate"]
            and 0 <= g["max_rel"] < 0.003
            for g in guards
        )
    args = argparse.Namespace(
        tag=name + str(idx),
        plan=name,
        hold=True,
        profile=False,
        reverse=bool(idx),
        seed=(499721, 734219)[idx],
    )
    paths = [Path(__file__), Path(partial.__file__), Path(rows_control.__file__)]
    hashes = {str(p): controlled.sha(p) for p in paths}
    base = ops.resolve

    def resolve(spec):
        if spec["kernel"] == "strip_down":
            return reuse_launch(partial.matmul_strip_down), rows_control.parameters(spec)
        return base(spec)

    with patch.object(ops, "resolve", resolve):
        anchor.run(args)
    assert all(controlled.sha(Path(p)) == sha for p, sha in hashes.items())
    anchor.write(name + str(idx) + ".private", hashes)


if __name__ == "__main__":
    main()
