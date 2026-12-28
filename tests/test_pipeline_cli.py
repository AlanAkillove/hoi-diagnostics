"""End-to-end pipeline, CLI, report and demo regression tests."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from hoi_diag.cli import main as cli_main
from hoi_diag.pipeline import diagnose_to_directory
from hoi_diag.synthetic import DEMO_TAXONOMY, demo_ground_truth, demo_predictions

REPO_ROOT = Path(__file__).resolve().parents[1]


def _env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


class DemoAndCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls._tmp.name)
        rc = cli_main(["demo", "--output", str(cls.out)])
        assert rc == 0
        cls.run_dir = cls.out / "output"
        cls.summary = json.loads((cls.run_dir / "summary.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_demo_expected_counts(self):
        s = self.summary
        c = s["counts"]
        self.assertEqual(c["predictions_classified"], 19)
        self.assertEqual(c["predictions_null_excluded"], 8)
        self.assertEqual(c["predictions_total"], 27)
        self.assertEqual(c["gt_records_nonnull"], 12)
        self.assertEqual(c["gt_records_total"], 12)
        self.assertEqual(c["missed_gt"], 7)
        expected = {"TP": 5, "human_box": 2, "object_box": 2, "both_boxes": 3,
                    "association": 4, "interaction": 2, "duplicate": 1}
        self.assertEqual({k: v["count"] for k, v in s["error_counts"].items()}, expected)
        self.assertTrue(all(ch["pass"] for ch in s["conservation_checks"]))

    def test_demo_coverage_and_ranking(self):
        cov = self.summary["coverage"]["summary"]["nonnull"]
        self.assertEqual(cov["human_covered"]["numerator"], 9)
        self.assertEqual(cov["object_covered"]["numerator"], 8)
        self.assertEqual(cov["pair_geometry_covered"]["numerator"], 5)
        self.assertEqual(cov["pair_category_correct"]["numerator"], 5)
        self.assertEqual(cov["pair_category_correct"]["denominator"], 12)
        by_size = {r["size_bin"]: r for r in self.summary["coverage"]["by_size"] if r["scope"] == "nonnull"}
        self.assertEqual(by_size["small"]["records"], 1)
        self.assertEqual(by_size["medium"]["records"], 10)
        self.assertEqual(by_size["large"]["records"], 1)
        rk = self.summary["conditional_ranking"]
        self.assertEqual(rk["conditional_records"], 5)
        self.assertEqual(rk["legal_top_k"]["top1"]["numerator"], 3)
        self.assertEqual(rk["legal_top_k"]["top3"]["numerator"], 5)
        self.assertEqual(rk["legal_top_k"]["top5"]["numerator"], 5)
        self.assertEqual(rk["raw_all_top1"]["numerator"], 2)
        self.assertEqual(rk["raw_all_top1"]["denominator"], 4)
        self.assertEqual(rk["null_above_gt"]["numerator"], 0)
        am = self.summary["conditional_action_metrics"]
        self.assertTrue(am["applicable"])
        self.assertEqual(am["rows"], 5)
        self.assertEqual(am["macro_classes"], ["hold", "drink"])
        self.assertAlmostEqual(am["macro_AP"], 0.6104166666666666, places=10)

    def test_demo_files_exist(self):
        run = self.run_dir
        for name in ["summary.json", "cases.json", "action_metrics.json", "predictions.csv",
                     "ground_truth.csv", "coverage_records.csv", "ranking_records.csv",
                     "per_image.csv", "per_object_category.csv", "per_action.csv", "report.html"]:
            self.assertTrue((run / name).is_file(), name)
        self.assertTrue((self.out / "report.html").is_file())
        self.assertTrue((self.out / "data" / "taxonomy.json").is_file())
        for fig in ["error_distribution", "coverage_overview", "conditional_topk", "confidence_error_profile",
                    "interaction_schematic", "gt_vs_pred_scene1", "gt_vs_pred_scene2"]:
            self.assertTrue((run / "figures" / f"{fig}.png").is_file(), fig)
            self.assertTrue((run / "figures" / f"{fig}.svg").is_file(), fig)
        for t in ["TP", "human_box", "object_box", "both_boxes", "association", "interaction", "duplicate",
                  "missed_GT"]:
            self.assertTrue((run / "figures" / "cases" / f"case_{t}.png").is_file(), t)

    def test_report_is_self_contained(self):
        html = (self.run_dir / "report.html").read_text(encoding="utf-8")
        self.assertIn("data:image/png;base64,", html)
        self.assertNotIn("<script", html.lower())
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)
        self.assertNotIn("//cdn", html)
        self.assertIn("not detection mAP", html)
        self.assertEqual(html.count('class="card"'), 8)
        self.assertIn("association accounts for 4 of 14 false positives", html)
        self.assertIn("Missed ground-truth interactions: 7 of 12", html)
        for section in ("overview", "errors", "coverage", "confidence", "categories", "cases", "protocol"):
            self.assertIn(f'href="#{section}"', html)
            self.assertIn(f'id="{section}"', html)
        # section 4 tables name the support column and render both badge states
        self.assertIn("support</th>", html)
        self.assertIn("<span class='badge low'>low support</span>", html)
        self.assertIn("<span class='badge'>ok</span>", html)

    def test_report_command(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "rerender.html"
            rc = cli_main(["report", "--input", str(self.run_dir), "--output", str(target), "--title", "Re-rendered"])
            self.assertEqual(rc, 0)
            self.assertTrue(target.is_file())
            text = target.read_text(encoding="utf-8")
            self.assertIn("Re-rendered", text)
            self.assertIn("data:image/png;base64,", text)

    def test_diagnose_cli_with_jsonl_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "tax.json").write_text(json.dumps(DEMO_TAXONOMY), encoding="utf-8")
            with open(d / "gt.jsonl", "w", encoding="utf-8") as f:
                for rec in demo_ground_truth()["interactions"]:
                    f.write(json.dumps(rec) + "\n")
            with open(d / "pred.jsonl", "w", encoding="utf-8") as f:
                for rec in demo_predictions()["predictions"]:
                    f.write(json.dumps(rec) + "\n")
            out = d / "out"
            rc = cli_main(["diagnose", "--gt", str(d / "gt.jsonl"), "--pred", str(d / "pred.jsonl"),
                           "--taxonomy", str(d / "tax.json"), "--output", str(out), "--note", "jsonl re-run"])
            self.assertEqual(rc, 0)
            s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(s["counts"], self.summary["counts"])
            self.assertEqual({k: v["count"] for k, v in s["error_counts"].items()},
                             {k: v["count"] for k, v in self.summary["error_counts"].items()})

    def test_cli_help_via_subprocess(self):
        r = subprocess.run([sys.executable, "-m", "hoi_diag", "--help"], capture_output=True, text=True, env=_env())
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("demo", r.stdout)
        self.assertIn("diagnose", r.stdout)
        self.assertIn("report", r.stdout)
        r2 = subprocess.run([sys.executable, "-m", "hoi_diag", "demo", "--help"], capture_output=True, text=True, env=_env())
        self.assertEqual(r2.returncode, 0, r2.stderr)

    def test_custom_dataset_counts_are_computed(self):
        tax = {
            "objects": ["person", "cup"],
            "actions": ["hold", "no_interaction"],
            "legal_actions": {"person": ["hold", "no_interaction"], "cup": ["hold", "no_interaction"]},
            "human_category": "person",
            "null_action": "no_interaction",
        }
        gt = [{"image_id": "x", "human_bbox": [0, 0, 10, 10], "object_bbox": [20, 0, 30, 10],
               "object_category": "cup", "action": "hold"}]
        pred = [{"image_id": "x", "human_bbox": [0, 0, 10, 10], "object_bbox": [20, 0, 30, 10],
                 "object_category": "cup", "action": "hold", "score": 0.7}]
        with tempfile.TemporaryDirectory() as td:
            info = diagnose_to_directory(gt, pred, tax, td, make_figures_flag=True, make_report=True)
            s = info["result"]["summary"]
            self.assertEqual(s["counts"]["predictions_classified"], 1)
            self.assertEqual(s["error_counts"]["TP"]["count"], 1)
            self.assertEqual(s["counts"]["missed_gt"], 0)
            self.assertEqual(s["coverage"]["summary"]["nonnull"]["pair_category_correct"]["numerator"], 1)
            self.assertTrue((Path(td) / "report.html").is_file())

    def test_empty_dataset_does_not_crash(self):
        tax = {
            "objects": ["person", "cup"],
            "actions": ["hold", "no_interaction"],
            "legal_actions": {"person": ["no_interaction"], "cup": ["hold", "no_interaction"]},
            "human_category": "person",
            "null_action": "no_interaction",
        }
        with tempfile.TemporaryDirectory() as td:
            info = diagnose_to_directory({"interactions": []}, {"predictions": []}, tax, td,
                                         make_figures_flag=True, make_report=True)
            s = info["result"]["summary"]
            self.assertEqual(s["counts"]["predictions_classified"], 0)
            self.assertEqual(s["coverage"]["summary"]["nonnull"]["human_covered"]["applicable"], False)
            self.assertTrue((Path(td) / "report.html").is_file())
            self.assertFalse((Path(td) / "action_metrics.json").exists())

    def test_action_metrics_not_applicable_branches(self):
        tax = {
            "objects": ["person", "cup"],
            "actions": ["hold", "no_interaction"],
            "legal_actions": {"person": ["no_interaction"], "cup": ["hold", "no_interaction"]},
            "human_category": "person",
            "null_action": "no_interaction",
        }
        gt = [{"image_id": "x", "human_bbox": [0, 0, 10, 10], "object_bbox": [20, 0, 30, 10],
               "object_category": "cup", "action": "hold"}]
        # (a) scores outside [0, 1] -> probability metrics not applicable
        pred_oob = [{"image_id": "x", "human_bbox": [0, 0, 10, 10], "object_bbox": [20, 0, 30, 10],
                     "object_category": "cup", "action_scores": {"hold": 5.0, "no_interaction": 0.1}}]
        with tempfile.TemporaryDirectory() as td:
            info = diagnose_to_directory(gt, pred_oob, tax, td, make_figures_flag=False, make_report=False)
            am = info["result"]["summary"]["conditional_action_metrics"]
            self.assertFalse(am["applicable"])
            self.assertIn("outside [0, 1]", am["reason"])
            self.assertFalse((Path(td) / "action_metrics.json").exists())
        # (b) no category-correct pair -> no conditional rows, no action metrics
        pred_far = [{"image_id": "x", "human_bbox": [200, 0, 210, 10], "object_bbox": [220, 0, 230, 10],
                     "object_category": "cup", "action": "hold", "score": 0.5}]
        with tempfile.TemporaryDirectory() as td:
            info = diagnose_to_directory(gt, pred_far, tax, td, make_figures_flag=False, make_report=False)
            am = info["result"]["summary"]["conditional_action_metrics"]
            self.assertFalse(am["applicable"])
            self.assertIn("category-correct", am["reason"])
            self.assertEqual(info["result"]["summary"]["conditional_ranking"]["conditional_records"], 0)

    def test_cli_flags_and_background_image(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "tax.json").write_text(json.dumps(DEMO_TAXONOMY), encoding="utf-8")
            (d / "gt.json").write_text(json.dumps(demo_ground_truth()), encoding="utf-8")
            (d / "pred.json").write_text(json.dumps(demo_predictions()), encoding="utf-8")
            img_dir = d / "imgs"
            img_dir.mkdir()
            Image.new("RGB", (640, 480), (230, 235, 240)).save(img_dir / "img_01.png")
            out = d / "out_full"
            rc = cli_main(["diagnose", "--gt", str(d / "gt.json"), "--pred", str(d / "pred.json"),
                           "--taxonomy", str(d / "tax.json"), "--output", str(out),
                           "--gt-context", "all", "--top-cases", "1", "--image-dir", str(img_dir)])
            self.assertEqual(rc, 0)
            s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(s["protocols"]["classification"]["gt_context"], "all")
            cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))
            self.assertEqual(cases["top_cases_per_type"], 1)
            self.assertTrue(all(len(v) == 1 for v in cases["by_error_type"].values()))
            self.assertEqual(len(cases["missed_gt"]), 1)
            self.assertTrue((out / "report.html").is_file())
            self.assertTrue((out / "figures" / "cases" / "case_TP.png").is_file())
            # --no-figures --no-report
            out2 = d / "out_min"
            rc2 = cli_main(["diagnose", "--gt", str(d / "gt.json"), "--pred", str(d / "pred.json"),
                            "--taxonomy", str(d / "tax.json"), "--output", str(out2),
                            "--no-figures", "--no-report"])
            self.assertEqual(rc2, 0)
            self.assertTrue((out2 / "summary.json").is_file())
            self.assertFalse((out2 / "figures").exists())
            self.assertFalse((out2 / "report.html").exists())


if __name__ == "__main__":
    unittest.main()
