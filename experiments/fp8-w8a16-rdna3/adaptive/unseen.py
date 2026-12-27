"""Exercise the shape rule on a checkpoint crop outside the calibration set."""

import json

import torch
from bench import HERE, ROTATION, SNAPSHOT, projection
from policy import MIXES
from replay import SEEDS, replay

if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    n, k = 3073, 5079
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    profiles = json.loads((HERE / "profiles.json").read_text())
    assert f"{arch}/{n}/{k}" not in profiles
    weights = []
    for i in range(ROTATION):
        b, s = projection("qkv", SNAPSHOT, i)
        weights.append((b[:n, :k].contiguous(), s))
    result = {
        "shape": [n, k],
        "source": "qkv",
        "arch": arch,
        "seeds": SEEDS,
        "mixes": MIXES,
        "cases": {},
    }
    for mix, counts in MIXES.items():
        r = replay(weights, counts)
        result["cases"][mix] = r
        print(mix, r["layout"], r["us_per_call"], r["comparisons"]["rows"], flush=True)
    (HERE / "results" / "unseen.json").write_text(json.dumps(result, indent=2) + "\n")
