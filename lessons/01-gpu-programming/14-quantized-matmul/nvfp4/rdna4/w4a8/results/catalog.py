"""Reuse the archived RDNA 3 vLLM projection and small-batch catalog."""

import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[2] / "rdna3/w4a16/results"


def archive(name):
    with gzip.open(ARCHIVE / f"gfx1151-vllm-{name}.json.gz", "rt") as f:
        return json.load(f)


def sizes(section):
    return sorted({row["mnk"][0] for row in section["rows"]})


prior = archive("pr-ready")
MAIN = sizes(prior["listed"])
SMALL = sizes(prior["listed-small"])
EXTRA = [32, 64, 256, 1024, 4096]
TOKENS = sorted(set(MAIN + SMALL + EXTRA))
QWEN = archive("model-shapes")["qwen38_pr_checkpoint"]
PARTS = {(s["n"], s["k"]): s["checkpoint_parts"] for s in QWEN["shapes"]}
PROJECTIONS = {}
for row in prior["listed"]["rows"]:
    _, n, k = row["mnk"]
    prefix = "Qwen3.8-27B " if (n, k) in PARTS else ""
    PROJECTIONS[n, k] = prefix + row["projection"]
for section, ms in (("listed", MAIN), ("listed-small", SMALL)):
    assert {(m, n, k) for m in ms for n, k in PROJECTIONS} == {
        tuple(r["mnk"]) for r in prior[section]["rows"]
    }
