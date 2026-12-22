"""Audit M = 64 task ownership in a separate, untimed graph.

Expand the three Int32 task fields with one workgroup ID and one visit
counter per wave32. The measured kernel never does these diagnostic stores.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import runpy
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from sample import participating_workers

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures.zip"
FIELDS = ["expert", "first", "rows", "group0", "group1", "visits0", "visits1"]


def probe_source(source):
    """Add two independent observations, one per wave of the projection group."""
    field = '("tiles", (capacity, 3), torch.int32)'
    start = "            expert = jobs[task, 0]"
    assert source.count(field) == source.count(start) == 1
    return source.replace(field, field.replace("capacity, 3", "capacity, 7")).replace(
        start,
        """            if lane == 0:
                jobs[task, 3 + wave] = worker
                fx.atomic_add(
                    fx.get_iter(jobs) + task * 7 + 5 + wave,
                    1,
                    syncscope=fx.rocdl.SyncScope.Agent,
                )
"""
        + start,
    )


def routes():
    with zipfile.ZipFile(FIXTURES) as z:
        for manifest in z.namelist():
            if not manifest.endswith("manifest.csv"):
                continue
            directory = manifest.split("/")[0]
            for row in csv.DictReader(io.StringIO(z.read(manifest).decode())):
                if int(row["m"]) != 64:
                    continue
                label = directory + "/" + row["case"]
                with np.load(io.BytesIO(z.read(label + ".npz"))) as data:
                    yield label, data["topk_ids"], data["topk_weights"]


def expected(ids):
    counts = np.bincount(ids.ravel(), minlength=256)
    workers = participating_workers(int(((counts + 15) // 16).sum()))
    first, tasks = 0, []
    for expert, count in enumerate(counts.tolist()):
        for offset in range(0, count, 16):
            group = len(tasks) % workers
            tasks.append(
                [expert, first + offset, min(16, count - offset), group, group, 1, 1]
            )
        first += count
    assert first == 512
    return tasks


def metadata(source):
    return {
        "source": hashlib.sha256(source.encode()).hexdigest(),
        "probe": hashlib.sha256(probe_source(source).encode()).hexdigest(),
        "fixtures": hashlib.sha256(FIXTURES.read_bytes()).hexdigest(),
        "columns": FIELDS,
    }


def check(report, source):
    for name, value in metadata(source).items():
        assert report[name] == value, name
    cases = report["tasks"]
    number, total = 0, 0
    for label, ids, _ in routes():
        assert cases[label] == expected(ids), label
        total += len(cases[label])
        number += 1
    assert number == len(cases) == report["identical_outputs"]
    print(f"{number} M = 64 calls, {total} tasks, {2 * total} wave visits verified")


def replay(module, probe, seed):
    import torch
    from compare import E, H, I, K, tensors

    shape = (64, H, E, I, K)
    x, pair, down = tensors(seed)
    ids = torch.zeros((64, K), device="cuda", dtype=torch.int32)
    coeffs = torch.zeros((64, K), device="cuda", dtype=torch.float32)
    inputs = x[:64], pair, down, coeffs, ids

    def prepare(lesson):
        assert lesson["_schedule"](shape, None) == 2
        storage = {
            name: torch.empty(dims, dtype=dtype, device="cuda")
            for name, dims, dtype in lesson["_workspace_spec"](shape)
        }
        result = torch.empty_like(inputs[0])

        def launch():
            lesson["moe_bf16"](*inputs, workspace=storage, out=result)

        return launch, storage, result

    plain, keep, out = prepare(module)
    traced, storage, observed = prepare(probe)
    assert keep["tiles"].shape[1] == 3 and storage["tiles"].shape[1] == 7
    plain()
    traced()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        plain()
        traced()
    tasks = {}
    tiles = storage["tiles"]
    for label, choices, weights in routes():
        ids.copy_(torch.from_numpy(choices))
        coeffs.copy_(torch.from_numpy(weights))
        tiles.fill_(-1)
        tiles[:, 5:].zero_()
        out.fill_(float("nan"))
        observed.fill_(float("nan"))
        graph.replay()
        assert torch.equal(out, observed), label
        size = storage["tile_count"].item()
        rows = tiles.cpu().numpy()
        assert rows[:size].tolist() == expected(choices), label
        assert (rows[size:, :5] == -1).all() and (rows[size:, 5:] == 0).all()
        tasks[label] = rows[:size].tolist()
    return tasks


def record(output, seed):
    import importlib.metadata

    import torch
    from compare import COUNTED

    source = COUNTED.read_text()
    report = metadata(source)
    report.update(
        device=torch.cuda.get_device_name(),
        arch=torch.cuda.get_device_properties(0).gcnArchName,
        flydsl=importlib.metadata.version("flydsl"),
        torch=torch.__version__,
        hip=torch.version.hip,
        seed=seed,
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "workgroup_observations.py"
        path.write_text(probe_source(source))
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            tasks = replay(
                runpy.run_path(str(COUNTED)), runpy.run_path(str(path)), seed
            )
    report.update(tasks=tasks, identical_outputs=len(tasks))
    check(report, source)
    output.write_bytes(gzip.compress(json.dumps(report).encode(), mtime=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2053)
    args = p.parse_args()
    record(args.output, args.seed)
