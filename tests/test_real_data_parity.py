"""Guarded real-data regression: re-diagnose the frozen Phase15 512-source cache.

Set ``HOI_DIAG_PARITY_REPO`` to a local read-only checkout of the CoViR-HOI
archive (the one holding ``reports/`` and ``cache/phase15``).  Without the
variable these tests are skipped and have no external dependency.

Expected values are the archived Phase16 counts (also reproduced by the
independent recompute of the recovery phase); they are regression constants,
not values read from the archive at diagnosis time.
"""

import os
import unittest
from pathlib import Path

from hoi_diag.adapters import covir_phase15_dataset
from hoi_diag.diagnose import run_diagnosis
from hoi_diag.schema import load_ground_truth, load_predictions, load_taxonomy

PARITY_REPO = os.environ.get("HOI_DIAG_PARITY_REPO")

EXPECTED_ERRORS = {"TP": 1106, "human_box": 44373, "object_box": 48917, "both_boxes": 137976,
                   "association": 20685, "interaction": 6537, "duplicate": 235}


@unittest.skipUnless(PARITY_REPO and Path(PARITY_REPO).is_dir(),
                     "set HOI_DIAG_PARITY_REPO to the frozen CoViR-HOI checkout to run the real-data regression")
class RealDataParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = covir_phase15_dataset(PARITY_REPO)
        cls.tax = load_taxonomy(data["taxonomy"])
        cls.gt = load_ground_truth(data["ground_truth"], cls.tax)
        cls.preds = load_predictions(data["predictions"], cls.tax)
        cls.result = run_diagnosis(cls.gt, cls.preds, cls.tax,
                                   note="local parity regression on consumed HICO train sources, not an independent test set")

    def test_phase16_regression_counts(self):
        s = self.result["summary"]
        self.assertEqual(s["counts"]["predictions_classified"], 259829)
        self.assertEqual({k: v["count"] for k, v in s["error_counts"].items()}, EXPECTED_ERRORS)
        self.assertEqual(s["counts"]["missed_gt"], 270)
        self.assertEqual(s["counts"]["gt_records_total"], 1753)
        self.assertEqual(s["counts"]["gt_records_nonnull"], 1376)
        self.assertEqual(s["counts"]["gt_records_null"], 377)
        self.assertEqual(len(self.gt.images), 512)
        self.assertEqual(len(self.preds.pair_order), 29383)

    def test_coverage_counts(self):
        cov = self.result["summary"]["coverage"]["summary"]["nonnull"]
        self.assertEqual(cov["human_covered"]["numerator"], 1272)
        self.assertEqual(cov["object_covered"]["numerator"], 1239)
        self.assertEqual(cov["pair_geometry_covered"]["numerator"], 1147)
        self.assertEqual(cov["pair_category_correct"]["numerator"], 1108)
        for m in ("human_covered", "object_covered", "pair_geometry_covered", "pair_category_correct"):
            self.assertEqual(cov[m]["denominator"], 1376)

    def test_conditional_ranking_counts(self):
        rk = self.result["summary"]["conditional_ranking"]
        self.assertEqual(rk["conditional_records"], 1108)
        self.assertEqual(rk["legal_top_k"]["top1"]["numerator"], 596)
        self.assertEqual(rk["legal_top_k"]["top3"]["numerator"], 1031)
        self.assertEqual(rk["legal_top_k"]["top5"]["numerator"], 1097)
        self.assertEqual(rk["raw_all_top1"]["numerator"], 469)
        self.assertEqual(rk["raw_all_top1"]["denominator"], 1108)
        self.assertEqual(rk["null_above_gt"]["numerator"], 10)
        self.assertEqual(rk["null_above_gt"]["denominator"], 1108)

    def test_conservation_checks_pass(self):
        checks = self.result["summary"]["conservation_checks"]
        self.assertTrue(checks)
        self.assertTrue(all(c["pass"] for c in checks), [c for c in checks if not c["pass"]])


if __name__ == "__main__":
    unittest.main()
