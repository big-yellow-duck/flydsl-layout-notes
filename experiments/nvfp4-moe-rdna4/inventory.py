"""Count screened cases and match the source and input digests in the run headers."""

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

from common import HERE, LESSONS, MOE, digest
from records import materialize
from tune import rows


def sources(paths, tree):
    objects = {}
    for file in [
        *paths.values(),
        *HERE.rglob("*.py"),
        *tree.rglob("*.py"),
        *MOE.parent.rglob("*.py"),
        *(LESSONS / "14-quantized-matmul/nvfp4/rdna4/w4a8").glob("03-*/solution.py"),
    ]:
        objects.setdefault(digest(file), set()).add(file.name)
    expected = json.loads(paths["calibration"].read_text())["device"]
    assert expected["arch"].startswith("gfx1201") and expected["rocr"] == "1"
    for name, p in paths.items():
        data = json.loads(p.read_text()) if p.suffix == ".json" else next(rows(p))
        if "device" in data:
            if name == "standalone":
                # These isolated correctness runs use the other R9700.
                assert all(
                    data["device"][k] == v
                    for k, v in expected.items()
                    if k not in ("pci_bus", "rocr")
                )
                assert all(
                    run["pass"] for item in list(rows(p))[1:] for run in item["runs"]
                )
            else:
                assert data["device"] == expected, name
        for sha in re.findall(r'"([0-9a-f]{64})"', json.dumps(data)):
            assert sha in objects, (name, sha)
    return objects


def counts(stem, p, objects):
    data = rows(p)
    header = next(data)
    cases = list(data)
    if not cases:
        return
    metadata = stem.endswith("-isa")
    if metadata:
        if stem in ("limits-isa", "presets-isa", "strip-isa"):
            return
        spill = sum(
            any(
                r[k]
                for k in (
                    "private_segment_fixed_size",
                    "sgpr_spill_count",
                    "vgpr_spill_count",
                )
            )
            for r in cases
        )
        kind = "offline"
        if stem.endswith("-initial-isa"):
            kind = "superseded"
        metrics = {"layouts": len(cases), "spills": spill}
    elif (
        "runs" in cases[0]
        and cases[0]["runs"]
        and ("plan" in cases[0]["runs"][0] or "config" in cases[0]["runs"][0])
    ):
        stats = Counter()
        trial = cases[0]["runs"][0]
        kind = "layer" if "plan" in trial else "projection"
        if "changes" in cases[0]:
            kind = "confirmation"
        if "switch" in cases[0]:
            kind = "boundary"
        for record in cases:
            for entry in record.get("skipped", ()):
                assert entry["reason"] and "us" not in entry
                stats["skipped"] += 1
            for run in record["runs"]:
                stats["layouts"] += 1
                if "us" in run:
                    times = run["us"]
                    assert times and all(math.isfinite(v) and v > 0 for v in times)
                    stats["samples"] += len(times)
                    if "rounds" in header:
                        assert len(times) == header["rounds"], stem
                    if kind != "projection":
                        assert 0 <= run["check"]["relative_l2"] < 0.002
                else:
                    assert "failure" in run["check"]
                    stats["failed"] += 1
            if "changes" in record:
                stats["changes"] += int(record["changes"]["selector"] is not None)
        metrics = dict(stats)
    else:
        return
    if stem.endswith("-interrupted"):
        kind = "interrupted"
    # Some sweeps change only the layouts. The same kernel then has
    # several byte-identical source snapshots in the archive.
    sha = header["source"]
    names = objects[sha]
    preferred = stem.split("-", 1)[0] + "_all.py"
    src = preferred if preferred in names else min(names)
    return {
        "study": stem,
        "type": kind,
        "source": src,
        "source_sha256": sha,
        "records": len(cases),
        "blocked": len(header.get("blocked", [])) if not metadata else "",
        "layouts": metrics["layouts"],
        "spills": metrics.get("spills", ""),
        "skipped": metrics.get("skipped", 0) if not metadata else "",
        "failed": metrics.get("failed", 0) if not metadata else "",
        "samples": metrics.get("samples", ""),
        "changes": metrics.get("changes", ""),
    }


def latest_table(paths):
    """Prefer the release. During tuning, include only complete tables."""
    if "shipped" in paths:
        return "shipped"
    for p in sorted(paths.values(), key=lambda p: p.stat().st_mtime_ns, reverse=True):
        if p.suffix != ".jsonl":
            continue
        data = rows(p)
        header = next(data, {})
        if (
            "baseline" in header
            and ("patches" in header or "check" in header)
            and sum(1 for _ in data) == 70
        ):
            return p.stem
    return "rank"


def decision_files(paths, last):
    """Read the table's own history, excluding unrelated screens and pilots."""
    lookup = {digest(path): path for path in paths.values()}
    table = paths[last]
    links = []
    seen = set()
    while table != paths["rank"]:
        if table in seen:
            raise ValueError("Circular table history")
        seen.add(table)
        head = next(rows(table))
        checks = head["patches"] if "patches" in head else [head["check"]]
        parent = lookup[head["baseline"]]
        previous = parent
        for sha in checks:
            record = next(rows(lookup[sha]))
            assert record.get("baseline", record.get("base")) == digest(previous)
            previous = lookup[sha]
        links.append((table, [lookup[sha] for sha in checks]))
        table = parent
    return reversed(links)


def explain(paths, key, show_all, last="shipped"):
    """Reconstruct one selector row. Every time pair is from the same experiment."""
    from statistics import median

    from common import paired
    from confirm import choose, decisions
    from neighbors import crossing
    from tune import restore

    baseline = decisions(paths["rank"])[key]
    print(f"{key[0]}, M = {key[1]} through {last}   (timings in microseconds)")
    print(
        f"{'Study':<24} {'Action':<10} {'Before':>10} {'Tested':>10} {'Saved':>9} {'Wins':>8}   Checks   Settings tested"
    )
    changed = tested = 0
    for table, checks in decision_files(paths, last):
        for path in checks:
            records = rows(path)
            meta = next(records)
            item = next((r for r in records if (r["model"], r["m"]) == key), None)
            if item is None:
                continue
            times = {restore(r["plan"]): r["us"] for r in item["runs"] if "us" in r}
            if meta.get("crossings"):
                decision = crossing(item, baseline)
                before, after = baseline
                action = "confirmed" if decision["switch"] else "reverted"
                assert decision["versus"] == item["versus"]
            else:
                decision = choose(item, baseline)
                assert decision["changes"] == item["changes"]
                before = baseline[1]
                after = decision["selector"]
                action = "promoted" if before != after else "kept"
                if action == "kept" and len(times) > 1:
                    after = min(
                        (p for p in times if p != before),
                        key=lambda p: median(times[p]),
                    )
            baseline = decision["specialist"], decision["selector"]
            assert baseline == (restore(item["specialist"]), restore(item["selector"]))
            if before == after:
                continue
            tested += 1
            changed += action in ("promoted", "reverted")
            if action == "kept" and not show_all:
                continue
            result = paired(times[before], times[after])
            wins = f"{result['wins']}/{result['rounds']}"
            mid = result["rounds"] // 2
            passed = "".join(
                "Y" if paired(times[before][span], times[after][span])["pass"] else "N"
                for span in (slice(None), slice(mid), slice(mid, None))
            )
            parts = ", ".join(
                name
                for name, left, right in zip(
                    ("gate/up", "down", "routing", "setup or finish"),
                    before,
                    after,
                    strict=True,
                )
                if left != right
            )
            print(
                f"{path.stem:<24} {action:<10}"
                f" {result['old_us']:10.2f} {result['new_us']:10.2f}"
                f" {result['saved_pct']:8.3f}% {wins:>8}   {passed:<8} {parts}"
            )
        assert baseline == decisions(table)[key], (key, table.stem)
    print(
        f"{tested} comparisons, {changed} selector changes since the initial ranking."
    )
    print(
        "Checks show a win overall, in the first half, and in the second half, in that order."
    )
    return baseline


def write(dest, items):
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(items)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", type=Path)
    parser.add_argument(
        "--sources",
        type=Path,
        help="Use this directory before archiving prototype sources.",
    )
    parser.add_argument(
        "--case",
        nargs=2,
        metavar=("MODEL", "M"),
        help="Trace the selector's measured replacements.",
    )
    parser.add_argument(
        "--unchanged",
        action="store_true",
        help="Include the fastest rejected challenger in each comparison that kept the incumbent.",
    )
    parser.add_argument(
        "--table", help="End the trace at this decision table, for example boundary."
    )
    args = parser.parse_args()
    if (args.unchanged or args.table) and not args.case:
        parser.error("--unchanged and --table require --case")
    if args.case:
        from common import SHAPES

        name, amount = args.case
        if name not in SHAPES or amount not in {str(1 << j) for j in range(14)}:
            parser.error("Use a measured model and power of two from 1 through 8192.")
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    with materialize() as (paths, tree):
        if args.case:
            last = args.table or latest_table(paths)
            head = (
                next(rows(paths[last]), {})
                if last in paths and paths[last].suffix == ".jsonl"
                else {}
            )
            if last != "rank" and not (
                "baseline" in head and ("patches" in head or "check" in head)
            ):
                parser.error("Use a decision table name without the .jsonl extension.")
            explain(paths, (name, int(amount)), args.unchanged, last)
            if not args.write:
                return
        objects = sources(paths, args.sources or tree)
        records = []
        for name, p in sorted(paths.items()):
            if p.suffix == ".jsonl":
                result = counts(name, p, objects)
                if result:
                    records.append(result)
        if args.write:
            write(args.write, records)
        for group in sorted({r["type"] for r in records}):
            checks = [r for r in records if r["type"] == group]
            print(
                group,
                *(
                    f"{k}={sum(r[k] or 0 for r in checks)}"
                    for k in (
                        "layouts",
                        "spills",
                        "blocked",
                        "skipped",
                        "failed",
                        "samples",
                        "changes",
                    )
                ),
            )


if __name__ == "__main__":
    main()
