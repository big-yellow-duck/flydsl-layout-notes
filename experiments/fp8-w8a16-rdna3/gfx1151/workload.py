"""TP=1 projection shapes, measured roofline and hardware comparison."""

import hashlib
import json

from fetch import HERE, MODELS

RESULTS = HERE / "results"
CONTROLS = {
    "base": HERE.parent / "adaptive/adaptive-repack/solution.py",
    "lesson": HERE.parents[2]
    / "lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/03-dispatch/solution.py",
    "shared": HERE.parent / "adaptive/tuned.py",
}
CAL = json.loads((RESULTS / "calibration.json").read_text())
BW = max(x["gbps"] for x in CAL["read"])
TF = max(x["tflops"] for x in CAL["compute"])

# AMD Ryzen AI Max+ 395 with LPDDR5x-8000. See README for sources.
PEAK_BW = 8000 * 256 / 8 / 1000
PEAK_TF = 40 * 512 * 2.9 / 1000

MS = (
    1,
    4,
    8,
    12,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    768,
    1024,
    2048,
    4096,
    8192,
)
# Extra prefill buckets, between the common benchmark points. At 769
# rows a 256-row schedule would execute another whole tile for one row.
PREFILLS = (640, 800, 832, 896, 960, 1152, 1280, 1408, 1536, 1664, 1792, 1920)
CASES = {
    key + "." + name: case
    for key, meta in MODELS.items()
    for name, case in meta["cases"].items()
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan_digest(tiles, rows):
    """Hash the candidate set independently of the timing data in its archive."""
    plan = [(r["key"], r["m"], r["panel"], sorted(r["tiles"])) for r in rows]
    return hashlib.sha256(
        json.dumps([tiles, plan], sort_keys=True).encode()
    ).hexdigest()


def rows_for(key, observations=None):
    """The eager four-request vLLM traces also contain a 33-token prefill."""
    if key not in CASES:
        raise KeyError(key)
    backends = (observations or {}).get(key.split(".")[0], {})
    observed = {int(m) for counts in backends.values() for m in counts}
    return sorted({*MS, 33, *observed})


def trial_rows(key, observations=None):
    return sorted({*rows_for(key, observations), *PREFILLS})


def work(m, n, k, channels):
    """Read A, packed B and the scales once, write C once. Count useful MACs."""
    return n * k + 2 * m * (n + k) + 4 * channels, 2 * m * n * k


def roof(m, n, k, channels, *, bandwidth=BW, compute=TF):
    """Ideal time in microseconds, using decimal GB/s and BF16 TFLOP/s."""
    byte_count, flops = work(m, n, k, channels)
    return max(byte_count / (bandwidth * 1e3), flops / (compute * 1e6))
