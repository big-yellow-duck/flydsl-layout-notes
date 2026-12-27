"""Run two rocprofv3 counter passes in small batches using the active ROCm env."""

import argparse
import gzip
import json
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import median

from counters import collect, summarize
from report import HERE

METRICS = {"FETCH_SIZE": ["SQ_WAVES_sum", "SQ_INSTS_ALL_sum"], "WRITE_SIZE": []}


def groups(screen):
    _, *cases = map(json.loads, (HERE / "samples.jsonl").read_text().splitlines())
    names = {}
    if screen:
        _, *rows = map(json.loads, screen.read_text().splitlines())
        for r in rows:
            times = {k: median(v) for k, v in r["us"].items()}
            choices = [next(iter(times)), min(times, key=times.get)]
            if r["m"] in (128, 512, 1024, 2048):
                choices.append("MEDIUM")
            if r["m"] == 1024:
                choices.append("LONG")
            names[r["case"]] = list(dict.fromkeys(choices))
    batches = defaultdict(dict)
    for c in cases:
        model, m = c["model"], c["m"]
        key = f"{model}-{m}"
        batches[model, m < 256][key] = names[key] if screen else ["auto"]
    return list(batches.values())


def run(batch, screen, exe):
    with tempfile.TemporaryDirectory(prefix="nvfp4-profile-") as root:
        folder = Path(root)
        if screen:
            plan = folder / "choices.json"
            plan.write_text(json.dumps(batch))
            args = ["--choices", str(plan)]
        else:
            args = ["--cases", *batch]
        for metric, extra in METRICS.items():
            cmd = [
                sys.executable,
                exe,
                "--selected-regions",
                "-d",
                str(folder / metric),
                "-o",
                "counter",
                "--output-format",
                "csv",
                "--pmc",
                metric,
                *extra,
                "--",
                sys.executable,
                str(HERE / "collect.py"),
                str(folder / (metric + ".json")),
                *args,
            ]
            with (folder / "rocprof.log").open("w+") as log:
                try:
                    subprocess.run(
                        ["timeout", "-k", "5", "120", *cmd],
                        check=True,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                except subprocess.CalledProcessError as e:
                    if e.returncode in (124, 137) and len(batch) > 1:
                        keys = list(batch)
                        for part in (keys[: len(keys) // 2], keys[len(keys) // 2 :]):
                            yield from run({k: batch[k] for k in part}, screen, exe)
                        return
                    log.seek(0)
                    print(log.read()[-2400:], file=sys.stderr)
                    raise
        data = collect(folder)
        assert len(data["records"]) == sum(map(len, batch.values()))
        summarize(data)
        yield data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--screen", type=Path, help="Reprofile the baseline schedule sweep JSONL"
    )
    args = parser.parse_args()
    exe = shutil.which("rocprofv3")
    if not exe:
        parser.error("rocprofv3 must be in PATH")
    result = {"records": [], "FETCH_SIZE": [], "WRITE_SIZE": []}
    for batch in groups(args.screen):
        for shard in run(batch, args.screen, exe):
            assert result.setdefault("files", shard["files"]) == shard["files"]
            for key in ("records", *METRICS):
                result[key].extend(shard[key])
        print(
            len(result["records"]),
            "configurations",
            len(summarize(result)),
            "kernels",
            flush=True,
        )
    with gzip.open(args.output, "wt") as f:
        json.dump(result, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
