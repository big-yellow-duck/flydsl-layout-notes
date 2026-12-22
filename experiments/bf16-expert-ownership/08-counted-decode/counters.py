"""Attribute rocprofv3 dispatches to a replay case and kernel stage."""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from summarize_expert_profile import dispatches


def summarize(report, csv_path):
    pending = iter(dispatches(Path(csv_path)))
    for label, case in report["cases"].items():
        for name in case["order"]:
            for call in range(1, report["options"]["profile"] + 1):
                launches = []
                for k in pending:
                    launches.append(k)
                    if "_combine_impl" in k["kernel"]:
                        break
                stages = [v["kernel"].rsplit("_", 1)[0] for v in launches]
                assert stages[-2:] == ["_moe_bf16", "_combine_impl"], stages
                assert stages[:-2] in [
                    [],
                    ["_schedule_impl"],
                    ["_clear_impl", "_count_impl", "_index_impl", "_scatter_impl"],
                ], stages
                for i, k in enumerate(launches):
                    yield dict(case=label, backend=name, call=call, stage=i, **k)
    assert next(pending, None) is None


if __name__ == "__main__":
    rows = list(summarize(json.loads(Path(sys.argv[1]).read_text()), sys.argv[2]))
    out = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    out.writeheader()
    out.writerows(rows)
