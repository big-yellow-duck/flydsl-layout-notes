"""CPU tests for paired FP32 head timings and the effective tracker entry."""

import csv
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import measurements


class CappedReportTests(unittest.TestCase):
    key = "gfx1100/128/201024/2304/2304"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.lab = self.root / "lab1100"
        (self.lab / "rdna_linear").mkdir(parents=True)
        (self.lab / "results.csv").touch()
        self.enterContext(patch.object(measurements, "root", self.root))

    def add_head(self, source, kernel, latency, **extra):
        p = self.lab / "rdna_linear" / f"{source}_eager_routes.json"
        spec = {"kernel": kernel}
        p.write_text(json.dumps({self.key: spec}))
        row = dict(
            id=128,
            key=self.key,
            m=128,
            n=201024,
            k=2304,
            stride=2304,
            mode="eager",
            source=source,
            layers=1,
            status="selected",
            spec=json.dumps(spec),
            output_dtype="float32",
            soft_cap=30,
            rounds=24,
            run1="a",
            run2="b",
            control_us=100,
            dispatch_us=latency,
            warm_control_us=100,
            warm_candidate_us=latency,
            rel_l2_stock=4e-8,
            **extra,
        )
        dest = self.lab / "runs" / measurements.heads[source]
        dest.mkdir(parents=True)
        with (dest / "results.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=row)
            writer.writeheader()
            writer.writerow(row)

    def add_capped(self, prior="head_wmma", control=80, candidate=56):
        self.add_head(
            "capped",
            "capped_wmma",
            60,
            prior_us=control,
            prior_candidate_us=candidate,
            prior_kernel=prior,
        )

    def test_distinct_evidence_and_matched_controls(self):
        self.add_head("logits", "head_wmma", 80)
        self.assertEqual(len(measurements.gather("1100")), 1)
        self.add_capped()
        rows = {r["source"]: r for r in measurements.gather("1100")}
        self.assertEqual(rows["logits"]["saved_pct"], 20)
        self.assertEqual(rows["capped"]["saved_pct"], 40)
        self.assertEqual(rows["capped"]["vs_prior_pct"], 30)
        self.assertEqual(rows["capped"]["prior_kernel"], "head_wmma")
        self.assertEqual(rows["capped"]["rel_l2_stock"], 4e-8)
        self.assertEqual(rows["capped"]["output_dtype"], "float32")
        table = self.lab / "rdna_linear/capped_eager_routes.json"
        table.write_text(json.dumps({self.key: {"kernel": "capped_wmma", "stages": 2}}))
        with self.assertRaises(AssertionError):
            measurements.gather("1100")
        self.assertEqual(len(measurements.gather("1100", strict=False)), 1)

    def test_capped_over_stock(self):
        self.add_capped("stock", 100, 58)
        (row,) = measurements.gather("1100")
        self.assertEqual(row["prior_kernel"], "stock")
        self.assertEqual(row["vs_prior_pct"], 42)

    @unittest.skipUnless(find_spec("openpyxl"), "requires workbook environment")
    def test_only_one_example_per_shape(self):
        from openpyxl import Workbook

        from tuning_tracker import archs, home

        self.add_head("logits", "head_wmma", 80)
        self.add_capped()
        ws = Workbook().active
        models = [{"arch": arch, "model": arch} for arch in archs]
        with patch("tuning_tracker.calibrations", return_value=models):
            home(ws, measurements.gather("1100"))
        self.assertEqual((ws["K7"].value, ws["L7"].value), (1, 1))
        cells = [
            row[7]
            for row in ws.iter_rows(min_row=14)
            if row[9].value == 128 and row[3].value == 128
        ]
        self.assertEqual([c.value for c in cells], [0.4])
        self.assertIn("†", cells[0].number_format)
