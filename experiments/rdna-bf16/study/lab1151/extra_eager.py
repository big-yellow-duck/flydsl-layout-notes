"""Include earlier M=1..8 graph winners in separate eager confirmations."""

import json
from plans import dump, root, runs
from review import pair


def main():
    primary = json.loads((root / "priority.json").read_text())
    for group in list(primary["groups"]):
        if group.get("mode", "graph") != "graph":
            continue
        caller = group.get("caller", "vllm")
        plan = {
            r["key"]: json.loads(r["spec"])
            for r in pair(group)
            if r["status"] == "selected" and r["m"] < 16 and r["kind"] != "head"
        }
        if not plan:
            continue
        tag = "small_" + caller
        dump(tag, plan)
        primary["groups"].append(
            dict(mode="eager", caller=caller, plan=tag, runs=[tag + "_a", tag + "_b"])
        )
    (root / "priority_extra.json").write_text(json.dumps(primary, indent=2) + "\n")


if __name__ == "__main__":
    main()
