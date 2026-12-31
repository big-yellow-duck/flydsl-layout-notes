"""Exercise both dual-output reports using synthetic runs of the offline exporter."""

import contextlib
import io
import itertools
import json
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import shape_coverage as coverage


def make_pair_fixture(root, family="gdn"):
    with patch.object(sys, "path", [str(Path(__file__).parent / "lab1100"), *sys.path]):
        from pair_export import publish

    base = root / "lab1100"
    package = base / "rdna_linear"
    package.mkdir(parents=True, exist_ok=True)
    dims, layers_count = (
        (("12288/64", "6144/32"), 30)
        if family == "gdn"
        else (("9216/640", "4608/640"), 10)
    )
    prior = {"kernel": "dot"}
    args = SimpleNamespace(
        family=family,
        routes=package / "routes.json",
        out=package / f"{family}_pair_routes.json",
        csv=base / f"runs/{family}_pair.csv",
        confirm=[base / f"{family}_single{i}.jsonl" for i in (0, 1)],
        rotate=[base / f"{family}_rotation{i}.jsonl" for i in (0, 1)],
        check=False,
    )
    routes = json.loads(args.routes.read_text()) if args.routes.is_file() else {}
    for m in (1, 2, 3):
        n = dims[int(m == 3)].split("/")[0]
        routes[f"gfx1100/{m}/{n}/2048/2112"] = prior
    args.routes.write_text(json.dumps(routes))
    for layers, files in ((1, args.confirm), (layers_count, args.rotate)):
        for i, path in enumerate(files):
            with path.open("w") as f:
                for m in (1, 2, 3):
                    if layers > 1 and m == 2:
                        continue
                    fail = m == 2 or (m == 3 and layers > 1)
                    row = {
                        "key": f"gfx1100/{m}/{dims[int(m == 3)]}/2048/2112/2112",
                        "aa": True,
                        "specs": [{"order": 1, "config": {"kernel": "stripe"}}],
                        "rounds": 24,
                        "layers": layers,
                        "seed": i + 1,
                        "reverse": bool(i),
                        "prior": [prior, None],
                        "errors": [[0.001, 0.002, 0.0001, 0.0002]] * 4,
                        "orders": list(itertools.permutations(range(4))),
                    }
                    for state in ("rotate",) if layers > 1 else ("read", "warm"):
                        offset = {"read": 0, "warm": -20, "rotate": 10}[state] + 2 * i
                        row[state] = [
                            [us + offset] * 24
                            for us in (100, 100, 90, 95 if fail else 70)
                        ]
                    print(json.dumps(row), file=f)
    with contextlib.redirect_stdout(io.StringIO()):
        publish(args)
    return args


class PairTrackerTests(unittest.TestCase):
    def test_joint_and_independent(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertEqual(coverage.pair_results(root), [])
            paths = make_pair_fixture(root)
            win, reject, rotate = coverage.pair_results(root)
            self.assertEqual(
                [r["decision"] for r in (win, reject, rotate)],
                ["pair", "independent_validation", "independent_rotation"],
            )
            self.assertEqual(win["timing"]["read"][:3], (101, 91, 71))
            self.assertEqual(win["timing"]["warm"][:3], (81, 71, 51))
            self.assertEqual(win["timing"]["rotate"][:3], (111, 101, 81))
            self.assertAlmostEqual(win["timing"]["rotate"][4], 100 * (1 - 81 / 101))
            self.assertEqual(win["prior"], ["dot", "stock"])
            self.assertEqual(win["errors"], [0.002, 0.0002])
            self.assertNotIn("rotate", reject["timing"])
            self.assertEqual(rotate["tp"], "TP2")
            self.assertEqual(rotate["timing"]["rotate"][4], 0)
            self.assertAlmostEqual(rotate["timing"]["read"][3], 100 * (1 - 91 / 101))
            paths.out.write_text("{}")
            with self.assertRaisesRegex(ValueError, "routing table"):
                coverage.pair_results(root)
            paths.routes.write_text("{}")
            with self.assertRaisesRegex(ValueError, "Independent"):
                coverage.pair_results(root)

    def test_qsa_routes_are_independent(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            qsa = make_pair_fixture(root, "qsa")
            win, _, tp2 = coverage.pair_results(root)
            self.assertEqual((win["ids"], win["layers"]), ("110 + 116", 10))
            self.assertEqual((tp2["ids"], tp2["tp"]), ("118 + 116", "TP2"))
            gdn = make_pair_fixture(root)
            self.assertEqual(len(coverage.pair_results(root)), 6)
            qsa.out.write_bytes(gdn.out.read_bytes())
            with self.assertRaisesRegex(ValueError, "qsa_pair.csv"):
                coverage.pair_results(root)
            qsa.csv.unlink()
            with self.assertRaisesRegex(ValueError, "Missing pair evidence"):
                coverage.pair_results(root)

    @unittest.skipUnless(find_spec("openpyxl"), "requires workbook environment")
    def test_sheet(self):
        from openpyxl import Workbook

        from tuning_tracker import mint, pair_sheet

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            make_pair_fixture(root)
            make_pair_fixture(root, "qsa")
            ws = Workbook().active
            pair_sheet(ws, coverage.pair_results(root))
            self.assertEqual(ws.auto_filter.ref, "A5:AH11")
            self.assertEqual(ws["G6"].value, "Pair")
            self.assertEqual(ws["J6"].fill.fgColor.rgb[-6:], mint)
            self.assertEqual(ws["T8"].fill.fgColor.rgb[-6:], mint)
            self.assertEqual(ws["U6"].value, 81)
            self.assertIsNone(ws["U7"].value)
            self.assertAlmostEqual(ws["V8"].value, 1 - 101 / 111)
            self.assertEqual(ws["W8"].value, 0)
            self.assertEqual((ws["B6"].value, ws["R6"].value), ("GDN", 30))
            self.assertEqual((ws["B9"].value, ws["R9"].value), ("QSA", 10))
