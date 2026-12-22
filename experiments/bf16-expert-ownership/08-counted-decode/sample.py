"""Extract disjoint step/layer pairs from the saved vLLM capture without text."""

import argparse
import csv
import gzip
import io
import itertools
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

NOTES = Path(__file__).resolve().parents[3]
ROUTING = NOTES.parent / "qwen4-bf16-comparison" / "routing"
TAG = "full-queue-1"
FIELDS = ("case", "tag", "step", "layer", "m", "active", "peak")


def bundle(root, target, output):
    """Store only the recorded IDs, coefficients and per-call identifiers."""
    groups = (
        "queue1",
        "small",
        "additional",
        "heldout",
        "ranges",
        "validation",
        "replication",
        "confirmation",
        "audit",
    )
    seen = set()
    with zipfile.ZipFile(output, "w") as dest:
        for group in groups:
            base = root / "replays" if group in ("queue1", "small") else target
            source = base / group
            manifest = io.StringIO()
            writer = csv.DictWriter(
                manifest, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n"
            )
            writer.writeheader()
            with (source / "manifest.csv").open() as file:
                for row in csv.DictReader(file):
                    if int(row["m"]) > 128:
                        continue
                    key = row["tag"], row["step"], row["layer"]
                    assert key not in seen, key
                    seen.add(key)
                    writer.writerow(row)
                    filename = row["case"] + ".npz"
                    with np.load(source / filename) as data:
                        assert set(data.files) == {"topk_ids", "topk_weights"}
                    dest.writestr(
                        zipfile.ZipInfo(f"{group}/{filename}"),
                        (source / filename).read_bytes(),
                        compress_type=zipfile.ZIP_DEFLATED,
                    )
            dest.writestr(
                zipfile.ZipInfo(f"{group}/manifest.csv"),
                manifest.getvalue(),
                compress_type=zipfile.ZIP_DEFLATED,
            )
    print(f"{len(seen)} unique step/layer calls saved to {output}")


def participating_workers(count):
    """Projection workgroups that take at least one batch at Qwen4 decode sizes."""
    return (count + 1) // 2 + 6 if 141 <= count <= 184 else count


def histogram(root, counts, output):
    """How often would the default schedule use each stride? No timings here."""
    with gzip.open(root / "results/queue1/steps.csv.gz", "rt") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len(counts)
    bins = Counter()
    for step, r in enumerate(rows):
        m = int(r["m"])
        assert r["tag"] == TAG and int(r["step"]) == step
        if m > 128:
            continue
        block = 1 if m == 1 else 8 if m <= 16 else 16
        per_expert = counts[step].astype(np.int32)
        assert per_expert.shape == (40, 256)
        assert (per_expert.sum(axis=1) == m * 8).all()
        assert 0 <= per_expert.min() and per_expert.max() <= m
        tiles = (per_expert + block - 1) // block
        per_layer = zip(
            tiles.sum(1).tolist(),
            tiles.max(1).tolist(),
            np.count_nonzero(per_expert, axis=1).tolist(),
            strict=True,
        )
        for count, busiest, active in per_layer:
            workers = participating_workers(count)
            assert 1 <= workers <= 320
            bins[r["phase"], r["queue_stage"], m, count, workers, busiest, active] += 1
    with output.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            (
                "phase",
                "stage",
                "m",
                "batches",
                "workers",
                "busiest_batches",
                "active_experts",
                "calls",
            )
        )
        for key, n in sorted(bins.items()):
            writer.writerow((*key, n))


def sample(root, target, seed, distribution):
    with (root / "replays/queue1/manifest.csv").open() as stream:
        excluded = {int(r["step"]) for r in csv.DictReader(stream)}
    excluded.update([100, 614])
    with np.load(root / "runs/full" / f"{TAG}.npz") as source:
        offsets, ids, weights, decode = (
            source[k] for k in ("offsets", "ids", "weights", "decode")
        )
    with np.load(root / "results/queue1/counts.npz") as source:
        counts = source[TAG]
    if distribution:
        histogram(root, counts, distribution)
    rng = np.random.default_rng(seed)
    choices = []
    for j in np.flatnonzero(np.diff(offsets) == 64):
        start, end = offsets[j : j + 2]
        if j not in excluded and decode[start:end].all():
            choices.append(j)
    steps = rng.permutation(choices)

    def write_set(group, pairs):
        directory = target / group
        directory.mkdir(parents=True, exist_ok=True)
        rows = []
        used = set()
        for layer, step in pairs:
            assert step not in excluded
            used.add(step)
            start, end = offsets[step : step + 2]
            route = ids[start:end, layer].astype(np.int32)
            weight = weights[start:end, layer].astype(np.float32)
            c = np.bincount(route.ravel(), minlength=256)
            assert np.array_equal(c, counts[step, layer])
            m = int(end - start)
            assert route.shape == weight.shape == (m, 8) and np.allclose(
                weight.sum(1), 1
            )
            label = f"m{m}-layer{layer:02d}-step{step:04d}"
            np.savez(directory / (label + ".npz"), topk_ids=route, topk_weights=weight)
            rows.append(
                {
                    "case": label,
                    "tag": TAG,
                    "step": step,
                    "layer": layer,
                    "m": m,
                    "active": (c > 0).sum(),
                    "peak": c.max(),
                }
            )
        with (directory / "manifest.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        excluded.update(used)
        print(group, len(rows), "calls from", len(used), "steps")

    # The first holdout revealed a loss. Keep it for regression testing and
    # reserve new steps for the independent comparison after tuning.
    for group in ("additional", "heldout"):
        write_set(group, enumerate(steps[:40]))
        steps = steps[40:]

    # Stratify by the number of live 16-row tiles. Sparse bins can occur
    # only on the same early synchronized step and are intentionally reused.
    start = steps[:200]
    steps = steps[200:]
    sizes = ((counts[steps].astype(np.int32) + 15) // 16).sum(2)
    picks = []
    edges = [*range(40, 112, 8), *range(112, 214, 3)]
    for lo, hi in itertools.pairwise(edges):
        candidates = np.argwhere((sizes >= lo) & (sizes < hi))
        if len(candidates):
            j, layer = candidates[rng.integers(len(candidates))]
            picks.append((layer, steps[j]))
    write_set("ranges", picks)
    write_set("validation", ((i % 40, step) for i, step in enumerate(start[:120])))
    write_set("replication", ((i % 40, step) for i, step in enumerate(start[120:])))
    # Leave the four complete M = 64 steps in steps.npz untouched. The
    # confirmation set uses one more independent step per layer.
    excluded.update([4, 948, 331, 393])
    fresh = [j for j in steps if j not in excluded]
    write_set("confirmation", enumerate(fresh[:40]))

    # An additional test across token counts. Reserve the other five full
    # step graphs, then take one unused step per available M. Balance layers
    # without selecting on the routing histogram or on measured latency.
    excluded.update([9088, 2809, 2204, 1651, 426])
    groups = {}
    for step, m in enumerate(np.diff(offsets)):
        if step not in excluded and 1 <= m <= 128:
            groups.setdefault(int(m), []).append(step)
    assert len(groups) == 80
    layers = rng.permutation(np.repeat(np.arange(40), 2))
    audit = [int(rng.choice(groups[m])) for m in sorted(groups)]
    write_set("audit", zip(layers, audit, strict=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    p.add_argument("--routing", type=Path, default=ROUTING)
    p.add_argument("--seed", type=int, default=20261222)
    p.add_argument("--bundle", type=Path)
    p.add_argument("--histogram", type=Path)
    args = p.parse_args()
    sample(args.routing, args.target, args.seed, args.histogram)
    if args.bundle is not None:
        bundle(args.routing, args.target, args.bundle)
