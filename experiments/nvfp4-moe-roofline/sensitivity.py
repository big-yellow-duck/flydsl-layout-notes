"""Retest the close Qwen4 MEDIUM/MIXED crossover on two recorded route lists."""

import json
import runpy
import sys
from pathlib import Path

from measure_layer import MOE, TRACES, digest, metadata
from neighbors import case

if __name__ == "__main__":
    m = runpy.run_path(str(MOE))
    doc = {
        "device": metadata(),
        "source": digest(Path(__file__)),
        "lesson": digest(MOE),
        "cases": [],
    }
    for quantile in ("p50", "p95"):
        TRACES[632] = "mixed-513-1023-" + quantile
        doc["cases"].append({"routing": quantile, **case(m, 632, ["MIXED"])})
    Path(sys.argv[1]).write_text(json.dumps(doc, indent=1) + "\n")
