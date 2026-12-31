"""Select compact logits on two screens, then check fresh inputs and top tokens."""

import hashlib
import json
import os
import sys
from pathlib import Path
from statistics import median
from unittest.mock import patch

from .grid import BASE, resolve, write


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(rows, i, controls):
    gains = []
    for r in rows:
        for mode in ("stream", "warm"):
            t = r[mode]
            for j in controls:
                gains.append(1 - median(t[i]) / median(t[j]))
    return min(gains)


def freeze():
    path = BASE / "screen.json"
    grid = json.loads(path.read_bytes())
    passes = []
    seeds = set()
    for idx in range(2):
        meta = json.loads((BASE / f"ab{idx}.json").read_bytes())
        assert meta["plan_hash"] == digest(path) and meta["reverse"] == bool(idx)
        assert meta["full"] and meta["duplicate"] and "gfx1151" in meta["device"]
        seeds.add(meta["seed"])
        rows = list(map(json.loads, (BASE / f"ab{idx}.jsonl").read_text().splitlines()))
        assert len(rows) == len(grid) and {r["route"] for r in rows} == set(grid)
        for r in rows:
            assert r["specs"] == ["vllm", *grid[r["route"]]]
            assert r["clock"] == "hip_event_per_replay" and r["rounds"] == 12
            assert all(a < 0.003 and b < 0.006 for a, b in r["errors"])
            for mode in ("stream", "warm"):
                assert len(r[mode]) == len(r["specs"]) + 1
                assert all(len(t) == 12 and min(t) > 0 for t in r[mode])
        passes.append({r["route"]: r for r in rows})
    assert len(seeds) == 2
    plan = {}
    for key, specs in grid.items():
        rows = [p[key] for p in passes]
        prior = [i for i, c in enumerate(specs, 1) if c["kernel"] != "compact_bf16_dot"]
        gain, best = max(
            (score(rows, i, [0, -1, *prior]), i)
            for i in range(1, len(specs) + 1)
            if i not in prior
        )
        print(key, best, round(100 * gain, 2))
        if gain >= 0.02:
            plan[key] = [specs[i - 1] for i in [*prior, best]]
    if plan:
        write(BASE / "finalists.json", plan)


def hold(idx):
    import torch
    from safetensors import safe_open
    from vllm.config import VllmConfig, set_current_vllm_config

    import common
    import evaluate as ev

    seed = (619771, 936331)[idx]
    path = BASE / "finalists.json"
    plan = json.loads(path.read_bytes())
    keys = sorted(plan, reverse=bool(idx))
    original = ev.accuracy
    top = []

    def check(graphs, xs, ws, full):
        errors = original(graphs, xs, ws, full)
        for graph, ys in graphs:
            (y,) = ys
            assert torch.isfinite(y).all()
            saved = y.clone()
            y.fill_(float("nan"))
            graph.replay()
            assert torch.equal(saved.view(torch.int16), y.view(torch.int16))
            top.append(y.argmax(1).tolist())
        return errors

    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(common, "resolve", resolve(common.resolve)),
        patch.object(ev, "accuracy", check),
        (BASE / f"held{idx}.jsonl").open("x") as out,
    ):
        assert (
            torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151"
        )
        torch.manual_seed(seed)
        evict = torch.randn(24 << 20, device="cuda")
        root = Path(os.environ["MODEL_PATH"])
        index = json.loads((root / "model.safetensors.index.json").read_bytes())
        shard = root / index["weight_map"]["lm_head.weight"]
        with safe_open(shard, framework="pt", device="cpu") as f:
            ws = [f.get_tensor("lm_head.weight").cuda()]
        assert ws[0].dtype == torch.bfloat16
        assert ws[0].shape == (248320, 2048) and ws[0].stride() == (2048, 1)
        for key in keys:
            top.clear()
            m = int(key.split("/")[1])
            r = ev.race(
                ["vllm", *plan[key]], ws, m, evict, 24, seed + m, True, True, True
            )
            r.update(
                key=key, seed=seed, top=top, plan_hash=digest(path), model=root.name
            )
            print(json.dumps(r, allow_nan=False), file=out, flush=True)


def report():
    path = BASE / "finalists.json"
    plan = json.loads(path.read_bytes())
    passes = []
    for idx in range(2):
        data = list(
            map(json.loads, (BASE / f"held{idx}.jsonl").read_text().splitlines())
        )
        assert [r["key"] for r in data] == sorted(plan, reverse=bool(idx))
        for r in data:
            assert r["clock"] == "hip_event_per_replay" and r["plan_hash"] == digest(
                path
            )
            assert (
                r["rounds"] == 24
                and r["duplicate"]
                and r["seed"] == (619771, 936331)[idx]
            )
            assert r["specs"] == ["vllm", *plan[r["key"]]]
            assert len(r["top"]) == len(r["specs"])
        passes.append({r["key"]: r for r in data})
    for k in plan:
        rows = [p[k] for p in passes]
        assert rows[0]["model"] == rows[1]["model"]
        i = len(plan[k])
        gain = score(rows, i, [-1, *range(i)])
        changes = sum(
            a != b for r in rows for a, b in zip(r["top"][0], r["top"][i], strict=True)
        )
        print(
            k,
            "min saving %",
            round(100 * gain, 2),
            "top changes",
            changes,
            "read us",
            [[round(median(t), 2) for t in r["stream"]] for r in rows],
        )


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] == "report":
        report()
    else:
        hold(int(sys.argv[1]))
