"""Check the solution, unfinished starter and temporary completion in isolation."""

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from common import MOE, ROOT, device, digest
from tune import rows


def complete():
    helper = ROOT / "tools/check_lesson_style.py"
    spec = importlib.util.spec_from_file_location("_lesson_style", helper)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.complete_practice


def check(folder, complete_practice):
    solution = folder / "solution.py"
    practice = folder / "practice.py"
    src = solution.read_text()
    starter = practice.read_text()
    record = {
        "folder": folder.name,
        "solution": digest(solution),
        "practice": digest(practice),
        "runs": [],
    }
    for kind, content in [
        ("solution", src),
        ("practice", starter),
        ("completed", complete_practice(starter, src)),
    ]:
        with TemporaryDirectory(prefix="standalone-gfx1201-") as d:
            script = Path(d) / ("solution.py" if kind == "solution" else "practice.py")
            script.write_text(content)
            assert list(Path(d).iterdir()) == [script]
            result = subprocess.run(
                [sys.executable, "-I", "-B", script.name],
                cwd=d,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=360,
            )
        if kind == "practice":
            ok = (
                result.returncode == 1
                and "Practice not finished:" in result.stdout
                and "Traceback" not in result.stdout
            )
        else:
            ok = result.returncode == 0 and "Exercise passed:" in result.stdout
        msg = result.stdout.strip().splitlines()
        record["runs"].append(
            {
                "kind": kind,
                "exit": result.returncode,
                "pass": ok,
                "output": msg[-1] if ok else result.stdout[-1800:],
            }
        )
        print(folder.name, kind, ok, record["runs"][-1]["output"], flush=True)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--lessons", type=Path, default=MOE)
    parser.add_argument("--from-lesson", type=int, default=0)
    args = parser.parse_args()
    header = {"device": device(), "source": digest(__file__)}
    if args.out.exists():
        raise ValueError("Choose a fresh result file")
    folders = [next((MOE.parent / "format").glob("04-*"))]
    folders.extend(
        next((MOE if j < 5 else args.lessons).glob(f"{j:02d}-*")) for j in range(1, 9)
    )
    fn = complete()
    with args.out.open("x") as f:
        print(json.dumps(header), file=f, flush=True)
        for folder in folders[args.from_lesson :]:
            record = check(folder, fn)
            print(json.dumps(record), file=f, flush=True)
    if not all(r["pass"] for item in rows(args.out) for r in item.get("runs", [])):
        raise SystemExit("See failed checks in the result file.")


if __name__ == "__main__":
    main()
