"""Stage previously smoke-tested pair plans in an isolated package for a model trace."""

from pathlib import Path
import json
import runpy
import sys

lab = Path(__file__).resolve().parent
sys.path.insert(0, str(lab.parent))
import bundle

stage = lab / "runs" / "probe_package"
files = bundle.collect()
for family, prefix in [("gdn", "dual"), ("qsa", "qsa")]:
    file = family + "_pair_routes.json"
    data = json.loads((lab / "runs" / (prefix + "_sample") / file).read_text())
    selected = {k: v for k, v in data.items() if k.split("/")[1] == "1"}
    assert len(selected) == 1
    files["lab1151/rdna_linear/" + file] = json.dumps(selected).encode()
for key, value in files.items():
    dest = stage / key
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(value)
sys.path.insert(0, str(stage))
import integration

assert Path(integration.__file__).resolve().is_relative_to(stage)
runpy.run_path(str(lab / "profile_model.py"), run_name="__main__")
result = json.loads((Path(sys.argv[1]) / "dispatch_done.json").read_text())[0]
for family in ("gdn", "qsa"):
    dispatch = result[family + "_pair"]
    assert (
        dispatch["graph_routes"] == len(dispatch["captured"]) == 1
        and not dispatch["missed"]
    ), dispatch
