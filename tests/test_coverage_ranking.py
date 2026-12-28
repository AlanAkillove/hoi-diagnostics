"""Coverage and conditional ranking tests."""

import unittest

from hoi_diag.coverage import compute_coverage
from hoi_diag.ranking import conditional_action_ranking
from hoi_diag.schema import load_ground_truth, load_predictions, load_taxonomy

TAX = {
    "name": "test-taxonomy",
    "objects": ["person", "cup", "chair"],
    "actions": ["hold", "drink", "sit_on", "no_interaction"],
    "human_category": "person",
    "null_action": "no_interaction",
    "legal_actions": {
        "person": ["hold", "no_interaction"],
        "cup": ["hold", "drink", "no_interaction"],
        "chair": ["sit_on", "no_interaction"],
    },
}
H = [0, 0, 10, 10]
O = [20, 0, 30, 10]
IMG = [{"image_id": "img", "width": 100, "height": 100}]


def build(gt_recs, pred_recs, images="default"):
    tax = load_taxonomy(TAX)
    imgs = IMG if images == "default" else images
    data = {"interactions": gt_recs}
    if imgs:
        data["images"] = imgs
    gt = load_ground_truth(data, tax)
    pr = load_predictions({"predictions": pred_recs}, tax)
    return tax, gt, pr


def gt_rec(gt_id="g1", hbox=H, obox=O, obj="cup", action="hold", image_id="img"):
    return {"image_id": image_id, "ground_truth_id": gt_id, "human_bbox": hbox,
            "object_bbox": obox, "object_category": obj, "action": action}


class CoverageTests(unittest.TestCase):
    def test_size_bins_and_fractions(self):
        H1 = [10, 10, 20, 20]
        H2 = [30, 30, 40, 40]
        O_small = [0, 0, 5, 5]     # 25 / 10000 = 0.25% -> small
        O_medium = [0, 0, 20, 20]  # 400 / 10000 = 4%  -> medium
        O_large = [0, 0, 50, 50]   # 2500 / 10000 = 25% -> large
        gts = [gt_rec("g_small", H1, O_small), gt_rec("g_medium", H2, O_medium), gt_rec("g_large", H1, O_large)]
        pairs = [
            {"image_id": "img", "pair_id": "a", "human_bbox": H1, "object_bbox": O_small,
             "object_category": "cup", "action_scores": {"hold": 0.9}},
            {"image_id": "img", "pair_id": "b", "human_bbox": H2, "object_bbox": O_medium,
             "object_category": "cup", "action_scores": {"hold": 0.8}},
        ]
        tax, gt, pr = build(gts, pairs)
        cov = compute_coverage(gt, pr, tax)
        s = cov["summary"]["nonnull"]
        self.assertEqual(s["human_covered"]["numerator"], 3)   # H1 matched by a; H2 by b; g_large shares H1
        self.assertEqual(s["object_covered"]["numerator"], 2)
        self.assertEqual(s["pair_geometry_covered"]["numerator"], 2)
        self.assertEqual(s["pair_category_correct"]["numerator"], 2)
        self.assertEqual(s["human_covered"]["denominator"], 3)
        self.assertTrue(cov["size_bins_available"])
        by_size = {(r["size_bin"]): r for r in cov["by_size"] if r["scope"] == "nonnull"}
        self.assertEqual(by_size["small"]["records"], 1)
        self.assertEqual(by_size["small"]["pair_category_correct"]["numerator"], 1)
        self.assertEqual(by_size["medium"]["pair_category_correct"]["numerator"], 1)
        self.assertEqual(by_size["large"]["pair_category_correct"]["numerator"], 0)
        self.assertEqual([r["size_bin"] for r in cov["rows"]], ["small", "medium", "large"])

    def test_no_image_sizes_means_no_size_bins(self):
        tax, gt, pr = build([gt_rec()], [], images=None)
        cov = compute_coverage(gt, pr, tax)
        self.assertFalse(cov["size_bins_available"])
        self.assertEqual(cov["by_size"], [])
        self.assertIsNone(cov["rows"][0]["size_bin"])
        s = cov["summary"]["nonnull"]
        self.assertEqual(s["human_covered"]["numerator"], 0)
        self.assertEqual(s["human_covered"]["denominator"], 1)

    def test_geometry_versus_category(self):
        # geometry matches with the wrong object category: object-cov & pair-geom
        # count, pair_category_correct does not
        preds = [{"image_id": "img", "human_bbox": H, "object_bbox": O, "object_category": "person",
                  "action": "hold", "score": 0.9}]
        tax, gt, pr = build([gt_rec()], preds)
        cov = compute_coverage(gt, pr, tax)["summary"]["nonnull"]
        self.assertEqual(cov["human_covered"]["numerator"], 1)
        self.assertEqual(cov["object_covered"]["numerator"], 1)
        self.assertEqual(cov["pair_geometry_covered"]["numerator"], 1)
        self.assertEqual(cov["pair_category_correct"]["numerator"], 0)

    def test_null_scope_and_empty(self):
        gts = [gt_rec("g1", action="no_interaction"), gt_rec("g2", hbox=[50, 50, 60, 60])]
        tax, gt, pr = build(gts, [])
        cov = compute_coverage(gt, pr, tax)
        self.assertIn("null", cov["summary"])
        self.assertEqual(cov["summary"]["null"]["records"], 1)
        self.assertEqual(cov["summary"]["nonnull"]["records"], 1)
        self.assertEqual(cov["summary"]["all"]["records"], 2)
        self.assertEqual(cov["summary"]["all"]["human_covered"]["numerator"], 0)
        # degenerate empty GT
        tax2 = load_taxonomy(TAX)
        gt_empty = load_ground_truth({"interactions": []}, tax2)
        pr_empty = load_predictions({"predictions": []}, tax2)
        cov2 = compute_coverage(gt_empty, pr_empty, tax2)
        self.assertEqual(cov2["rows"], [])
        self.assertFalse(cov2["summary"]["nonnull"]["human_covered"]["applicable"])


class RankingTests(unittest.TestCase):
    def test_legal_rank_vs_raw_rank_and_null(self):
        pair = {"image_id": "img", "pair_id": "p", "human_bbox": H, "object_bbox": O, "object_category": "cup",
                "action_scores": {"hold": 0.82, "drink": 0.21, "no_interaction": 0.04},
                "raw_action_scores": {"hold": 0.55, "drink": 0.30, "sit_on": 0.60, "no_interaction": 0.03}}
        tax, gt, pr = build([gt_rec()], [pair])
        rk = conditional_action_ranking(gt, pr, tax)
        row = rk["rows"][0]
        self.assertEqual(row["legal_rank"], 1)
        self.assertEqual(row["legal_nonnull_rank"], 1)
        self.assertEqual(row["raw_all_rank"], 2)  # illegal sit_on (0.60) ranks above hold (0.55)
        self.assertFalse(row["null_above_gt"])
        self.assertEqual(row["top_predicted_legal_action"], "hold")
        self.assertEqual(rk["summary"]["conditional_records"], 1)
        self.assertEqual(rk["summary"]["legal_top_k"]["top1"]["numerator"], 1)
        self.assertEqual(rk["summary"]["raw_all_top1"]["numerator"], 0)
        self.assertEqual(rk["summary"]["raw_all_top1"]["denominator"], 1)

    def test_null_above_gt_flags(self):
        pair = {"image_id": "img", "pair_id": "p", "human_bbox": H, "object_bbox": O, "object_category": "cup",
                "action_scores": {"hold": 0.2, "no_interaction": 0.5}}
        tax, gt, pr = build([gt_rec()], [pair])
        rk = conditional_action_ranking(gt, pr, tax)
        self.assertTrue(rk["rows"][0]["null_above_gt"])
        self.assertEqual(rk["rows"][0]["legal_rank"], 2)
        self.assertFalse(rk["summary"]["raw_all_top1"]["applicable"])

    def test_unscored_gt_action_counts_as_miss(self):
        pair = {"image_id": "img", "pair_id": "p", "human_bbox": H, "object_bbox": O, "object_category": "cup",
                "action_scores": {"drink": 0.8, "no_interaction": 0.1}}
        tax, gt, pr = build([gt_rec()], [pair])
        rk = conditional_action_ranking(gt, pr, tax)
        self.assertIsNone(rk["rows"][0]["legal_rank"])
        self.assertEqual(rk["summary"]["legal_top_k"]["top1"]["numerator"], 0)
        self.assertEqual(rk["summary"]["legal_top_k"]["top1"]["denominator"], 1)

    def test_representative_pair_chosen_by_iou_not_score(self):
        # pair A: slightly shifted boxes (min IoU 0.8), GT action ranked #1
        # pair B: exact boxes (min IoU 1.0), GT action ranked #2 -> representative must be B
        A_h = [0, 0, 8, 10]
        A_o = [20, 0, 29, 10]
        pairs = [
            {"image_id": "img", "pair_id": "A", "human_bbox": A_h, "object_bbox": A_o, "object_category": "cup",
             "action_scores": {"hold": 0.50, "drink": 0.20, "no_interaction": 0.05}},
            {"image_id": "img", "pair_id": "B", "human_bbox": H, "object_bbox": O, "object_category": "cup",
             "action_scores": {"hold": 0.05, "drink": 0.30, "no_interaction": 0.02}},
        ]
        tax, gt, pr = build([gt_rec()], pairs)
        rk = conditional_action_ranking(gt, pr, tax)
        row = rk["rows"][0]
        self.assertEqual(row["representative_human_bbox"], [float(v) for v in H])
        self.assertEqual(row["legal_rank"], 2)
        self.assertAlmostEqual(row["max_min_iou"], 1.0)
        self.assertEqual(row["matching_pairs"], 2)

    def test_triplet_only_input(self):
        preds = [{"image_id": "img", "human_bbox": H, "object_bbox": O, "object_category": "cup",
                  "action": "hold", "score": 0.9}]
        tax, gt, pr = build([gt_rec()], preds)
        rk = conditional_action_ranking(gt, pr, tax)
        self.assertEqual(rk["rows"][0]["legal_rank"], 1)
        self.assertIsNone(rk["rows"][0]["raw_all_rank"])
        self.assertFalse(rk["summary"]["raw_all_top1"]["applicable"])
        self.assertEqual(rk["summary"]["raw_all_top1"]["denominator"], 0)

    def test_ranking_tie_break_uses_taxonomy_action_order(self):
        # hold precedes drink in TAX actions; tied scores rank by that order
        pair = {"image_id": "img", "pair_id": "p", "human_bbox": H, "object_bbox": O, "object_category": "cup",
                "action_scores": {"hold": 0.5, "drink": 0.5, "no_interaction": 0.1}}
        tax, gt, pr = build([gt_rec(action="hold")], [dict(pair)])
        self.assertEqual(conditional_action_ranking(gt, pr, tax)["rows"][0]["legal_rank"], 1)
        tax2, gt2, pr2 = build([gt_rec(action="drink")], [dict(pair)])
        self.assertEqual(conditional_action_ranking(gt2, pr2, tax2)["rows"][0]["legal_rank"], 2)
        # same tie rule for the raw all-action table
        pair_raw = dict(pair, raw_action_scores={"hold": 0.6, "drink": 0.6, "sit_on": 0.1, "no_interaction": 0.2})
        tax3, gt3, pr3 = build([gt_rec(action="hold")], [pair_raw])
        self.assertEqual(conditional_action_ranking(gt3, pr3, tax3)["rows"][0]["raw_all_rank"], 1)

    def test_no_category_correct_pair_no_row(self):
        preds = [{"image_id": "img", "human_bbox": [100, 0, 110, 10], "object_bbox": O,
                  "object_category": "cup", "action": "hold", "score": 0.9}]
        tax, gt, pr = build([gt_rec()], preds)
        rk = conditional_action_ranking(gt, pr, tax)
        self.assertEqual(rk["rows"], [])
        self.assertEqual(rk["summary"]["conditional_records"], 0)
        self.assertFalse(rk["summary"]["legal_top_k"]["top1"]["applicable"])


if __name__ == "__main__":
    unittest.main()
