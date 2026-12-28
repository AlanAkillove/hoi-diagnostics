"""Per-image prediction budget sensitivity tests (public module + CLI)."""

import json
import tempfile
import unittest
from pathlib import Path

from hoi_diag.budget import parse_budgets, run_budget_analysis
from hoi_diag.cli import main as cli_main
from hoi_diag.diagnose import run_diagnosis
from hoi_diag.schema import load_ground_truth, load_predictions, load_taxonomy
from hoi_diag.synthetic import DEMO_TAXONOMY, demo_ground_truth, demo_predictions, write_demo_dataset


class BudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tax = load_taxonomy(DEMO_TAXONOMY)
        cls.gt = load_ground_truth(demo_ground_truth(), cls.tax)
        cls.preds = load_predictions(demo_predictions(), cls.tax)

    def _perfect(self, sizes):
        gt, pred = [], []
        for image, size in enumerate(sizes):
            for j in range(max(1, size)):
                row = dict(image_id=str(image), human_bbox=[0, 0, 10, 20],
                           object_bbox=[20+j*4, 0, 22+j*4, 2], object_category="cup", action="hold")
                if size:
                    gt.append(dict(row, ground_truth_id=f"g{image}-{j}"))
                pred.append(dict(row, prediction_id=f"p{image}-{j}", score=1.0))
        return run_budget_analysis(
            load_ground_truth({"interactions": gt}, self.tax),
            load_predictions({"predictions": pred}, self.tax), self.tax,
            [1, "ALL"], bootstrap=1000, seed=0)["metrics"]

    def test_unequal_support_perfect_recall(self):
        for sizes in ([1, 3], [1, 100, 0]):
            small, full = self._perfect(sizes)
            for end in ("low", "high"):
                self.assertEqual(full["recall_ci_" + end], 1)
                self.assertEqual(full["image_fraction_with_tp_ci_" + end], 1)
                self.assertEqual(small["image_fraction_with_tp_ci_" + end], 1)
            self.assertAlmostEqual(small["delta_recall_ci_low"], 1 / sizes[1] - 1)
            self.assertEqual(small["delta_recall_ci_high"], 0)

    def test_no_eligible_draws(self):
        for row in self._perfect([0, 0]):
            for key in ("recall", "image_fraction_with_tp", "delta_recall"):
                self.assertIsNone(row[key + "_ci_low"])
                self.assertIsNone(row[key + "_ci_high"])

    def test_parse_budgets(self):
        self.assertEqual(parse_budgets("1,2,5,ALL"), [1, 2, 5, "ALL"])
        self.assertEqual(parse_budgets(" all , 3 "), ["ALL", 3])
        for bad in ("0,5", "abc", "1,1", "", "-3", "1.5"):
            with self.assertRaises(ValueError, msg=bad):
                parse_budgets(bad)

    def test_demo_budget_consistency(self):
        res = run_budget_analysis(self.gt, self.preds, self.tax, [1, 2, 5, "ALL"])
        self.assertEqual(res["protocol"], "budget_sensitivity")
        rows = {str(r["budget"]): r for r in res["metrics"]}
        full = run_diagnosis(self.gt, self.preds, self.tax)["summary"]
        allrow = rows["ALL"]
        self.assertEqual(allrow["kept"], full["counts"]["predictions_classified"])  # 19
        self.assertEqual(allrow["tp"], full["error_counts"]["TP"]["count"])          # 5
        self.assertEqual(allrow["fn"], full["counts"]["missed_gt"])                  # 7
        self.assertEqual(allrow["tp_retention"], 1.0)
        self.assertEqual(allrow["compression_ratio"], 1.0)
        # 9 demo images carry non-null predictions -> K=1 keeps one row per such image
        r1 = rows["1"]
        self.assertEqual(r1["kept"], 9)
        self.assertEqual(r1["tp"] + r1["fp"], r1["kept"])
        self.assertEqual(r1["error_counts"]["TP"], r1["tp"])
        seq = [rows[str(k)]["tp"] for k in [1, 2, 5, "ALL"]]
        self.assertEqual(seq, sorted(seq))  # prefix property: TP monotone non-decreasing in K
        for r in res["metrics"]:
            self.assertEqual(r["tp"] + r["fn"], r["gt_nonnull"])
            self.assertEqual(sum(r["error_counts"].values()), r["kept"])
            self.assertAlmostEqual(sum(v for v in r["share_of_kept"].values() if v is not None), 1.0, places=9)
            self.assertIsNone(r["share_of_fp"]["TP"])
            if r["fp"]:
                self.assertAlmostEqual(sum(v for v in r["share_of_fp"].values() if v is not None), 1.0, places=9)
            self.assertEqual(r["prefix_label_mismatches_vs_all"], 0)
        self.assertEqual(res["prefix_check_mismatches_total"], 0)
        # breakdown rows exist for every budget and 7 prediction types + missed GT
        for k in ["1", "2", "5", "ALL"]:
            types = [b["error_type"] for b in res["error_breakdown"] if str(b["budget"]) == k]
            self.assertEqual(types, ["TP", "human_box", "object_box", "both_boxes", "association",
                                     "interaction", "duplicate", "missed_GT"])

    def test_budget_bootstrap_and_paired_deltas(self):
        res = run_budget_analysis(self.gt, self.preds, self.tax, [1, "ALL"], bootstrap=50, seed=7)
        self.assertEqual(res["bootstrap"]["resamples"], 50)
        for r in res["metrics"]:
            self.assertIsNotNone(r["precision_ci_low"])
            self.assertLessEqual(r["precision_ci_low"], r["precision_ci_high"])
            self.assertLessEqual(r["f1_ci_low"], r["f1_ci_high"])
        self.assertIn("delta_f1_vs_all", res["metrics"][0])
        self.assertEqual(res["metrics"][1]["delta_f1_vs_all"], 0.0)
        # without bootstrap the CI fields are absent
        res0 = run_budget_analysis(self.gt, self.preds, self.tax, [1])
        self.assertIsNone(res0["bootstrap"])
        self.assertNotIn("precision_ci_low", res0["metrics"][0])
        self.assertEqual(res0["all_reference"]["tp"], 5)

    def test_budget_with_gt_only_image(self):
        gt2 = demo_ground_truth()
        gt2["interactions"].append({"image_id": "img_10b", "human_bbox": [10, 10, 60, 200],
                                    "object_bbox": [100, 100, 150, 160], "object_category": "cup",
                                    "action": "hold"})
        tax = load_taxonomy(DEMO_TAXONOMY)
        g = load_ground_truth(gt2, tax)
        p = load_predictions(demo_predictions(), tax)
        res = run_budget_analysis(g, p, tax, [1, "ALL"])
        self.assertEqual(res["counts"]["images"], 11)
        self.assertEqual(res["metrics"][1]["gt_nonnull"], 13)
        self.assertEqual(res["metrics"][1]["fn"], 8)  # 7 missed + the GT-only image record
        self.assertEqual(res["metrics"][0]["tp"], 3)   # demo K=1 keeps img01/07/08 top rows
        self.assertEqual(res["metrics"][0]["fn"], 10)  # 13 GT - 3 TP (prefix property)

    def test_budget_cli_and_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            paths = write_demo_dataset(d / "data")
            out = d / "bout"
            rc = cli_main(["budget", "--gt", str(paths["ground_truth"]), "--pred", str(paths["predictions"]),
                           "--taxonomy", str(paths["taxonomy"]), "--output", str(out),
                           "--budgets", "1,5,ALL", "--bootstrap", "30", "--seed", "1"])
            self.assertEqual(rc, 0)
            for name in ["summary.json", "budget_metrics.csv", "budget_error_breakdown.csv",
                         "figures/precision_recall_by_budget.png", "figures/precision_recall_by_budget.svg",
                         "figures/error_composition_by_budget.png", "figures/fp_composition_by_budget.png"]:
                self.assertTrue((out / name).is_file(), name)
            s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(s["protocol"], "budget_sensitivity")
            self.assertEqual([m["budget"] for m in s["metrics"]], [1, 5, "ALL"])
            self.assertTrue(any("not detection mAP" in c for c in s["caveats"]))
            out2 = d / "bout2"
            rc2 = cli_main(["budget", "--gt", str(paths["ground_truth"]), "--pred", str(paths["predictions"]),
                            "--taxonomy", str(paths["taxonomy"]), "--output", str(out2),
                            "--budgets", "ALL", "--no-figures"])
            self.assertEqual(rc2, 0)
            self.assertFalse((out2 / "figures").exists())
            self.assertTrue((out2 / "budget_metrics.csv").is_file())

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            run_budget_analysis(self.gt, self.preds, self.tax, [1], bootstrap=-1)


if __name__ == "__main__":
    unittest.main()
