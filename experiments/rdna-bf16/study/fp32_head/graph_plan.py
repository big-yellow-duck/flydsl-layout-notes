"""Freeze FP32 Inkling 2 head candidates independently of graph confirmations."""

import csv
import hashlib
import json
from pathlib import Path
from .search import SIZES, ROWS

ROOT = Path(__file__).resolve().parents[1]
ARCHES = ("gfx1100", "gfx1151", "gfx1201")


def keys(arch):
    return {
        f"{arch}/{m}/{n}/{k}/{k}": sid for sid, (n, k) in SIZES.items() for m in ROWS
    }


def generate(arch):
    home = ROOT / ("lab" + arch[3:]) / "runs"

    def records(tag):
        with (home / tag / "results.csv").open() as f:
            return {r["key"]: json.loads(r["spec"]) for r in csv.DictReader(f)}

    raw, caps = records("fp32"), records("capped")
    assert raw.keys() == keys(arch).keys() and caps.keys() <= raw.keys()
    plan = {}
    for key, spec in raw.items():
        fused = caps.get(
            key, dict(spec, kernel=spec["kernel"].replace("head_", "capped_"))
        )
        assert fused["kernel"].startswith("capped_")
        plan[key] = {"plain": spec, "cap": fused}
    out = home / "captured_heads"
    out.mkdir(exist_ok=True)
    dest = out / "plan.json"
    data = json.dumps(plan, sort_keys=True, indent=2) + "\n"
    if dest.exists():
        assert dest.read_text() == data
    else:
        dest.write_text(data)
    print(arch, len(plan), hashlib.sha256(data.encode()).hexdigest()[:10])


def fingerprint(plan, root=ROOT):
    sha = hashlib.sha256(plan.read_bytes())
    for f in [
        "lab1151/graph_events.py",
        "fp32_head/graphs.py",
        "fp32_head/ops.py",
        "fp32_head/softcap.py",
        "lab1151/rdna_linear/dot.py",
        "lab1151/rdna_linear/packed.py",
        "lab1151/rdna_linear/projection.py",
        "lab1151/rdna_linear/execute.py",
    ]:
        sha.update((root / f).read_bytes())
    return sha.hexdigest()


if __name__ == "__main__":
    for arch in ARCHES:
        generate(arch)
