"""Host-only fixtures for all optional pair dispatch branches.

Compare the launch constants of every candidate in the extracted fixture and
the experimental harness. No candidate is admitted based on this check.
"""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from adapter import ARCH, MODULES, code_delta
from stage import baseline, install, manifest, verify

from review import LAB, F, family, obj, sha


def fixtures():
    from lab1151.paired_study.prepare import prepare

    all_specs = {}
    for name in ("joined", "exact_upper"):
        for key, choices in obj(F / f"{name}.valid.json").items():
            all_specs.setdefault(key, []).extend(choices)
    checked = []
    groups = {"gdn": {}, "qsa": {}}
    counts = Counter()
    for key, choices in all_specs.items():
        shape = tuple(map(int, key.split("/")[1:]))
        for spec in choices:
            kind = spec["config"]["kernel"]
            if kind not in MODULES:
                continue
            plan = prepare(shape, spec)
            checked.append(
                [shape, spec, plan.args, plan.align_k, plan.align_n, plan.fixed]
            )
            if key not in groups[family(key)] or counts[kind] == 0:
                groups[family(key)][key] = spec
            counts[kind] += 1
    assert set(counts) == MODULES.keys()
    assert {
        s["config"]["kernel"] for d in groups.values() for s in d.values()
    } == MODULES.keys()
    print("Reference plans", counts, flush=True)
    return checked, groups


def check():
    assert os.environ["ROCR_VISIBLE_DEVICES"] == ""
    assert os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    checked, groups = fixtures()
    files = baseline(F / "base.zip")
    sources = {}
    for folder in ("paired_study", "rdna_linear"):
        for path in (LAB / folder).glob("*.py"):
            sources[path.relative_to(LAB.parent).as_posix()] = sha(path)
    files.update(code_delta(files, sorted(MODULES), {"fixture": sources}))
    for name, table in groups.items():
        files[ARCH + name + "_pair_routes.json"] = (
            json.dumps(table, sort_keys=True, indent=2) + "\n"
        ).encode()
    files["SHA256SUMS"] = manifest(files)
    with TemporaryDirectory(dir=F) as temp:
        root = Path(temp)
        dest = root / "worker"
        install(dest, files)
        verify(dest)
        plans = root / "plans.json"
        plans.write_text(json.dumps(checked))
        subprocess.run(
            [sys.executable, "-B", "-I", "-c", CHECK, str(dest), str(plans)],
            cwd=dest,
            check=True,
        )


CHECK = """
import json, sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from lab1151.rdna_linear.paired import prepare
plans=json.loads(Path(sys.argv[2]).read_text())
for shape, spec, args, k, n, fixed in plans:
    p=prepare(tuple(shape),spec)
    assert (p.align_k, p.align_n, p.fixed)==(k,n,fixed)
    assert json.loads(json.dumps(p.args))==args, (shape, spec)
print("Identical prepared parameters",len(plans))
"""


if __name__ == "__main__":
    check()
