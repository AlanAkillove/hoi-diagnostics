"""Taxonomy classification tests (protocol ``diag_hoi``) on synthetic scenes."""

import unittest

from hoi_diag.schema import load_ground_truth, load_predictions, load_taxonomy
from hoi_diag.taxonomy import ERROR_TYPES, classify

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
IMG = [{"image_id": "img", "width": 100, "height": 100}]
H = [0, 0, 10, 10]
O = [20, 0, 30, 10]
H2 = [40, 0, 50, 10]
O2 = [60, 0, 70, 10]


def gt_hold(**over):
    rec = {"image_id": "img", "human_bbox": H, "object_bbox": O, "object_category": "cup", "action": "hold"}
    rec.update(over)
    return rec


def pred(score=0.9, **over):
    rec = {"image_id": "img", "human_bbox": H, "object_bbox": O, "object_category": "cup",
           "action": "hold", "score": score}
    rec.update(over)
    return rec


def run(gt_recs, pred_recs, gt_context="nonnull", images=None):
    tax = load_taxonomy(TAX)
    gt = load_ground_truth({"images": images if images is not None else IMG, "interactions": gt_recs}, tax)
    pr = load_predictions({"predictions": pred_recs}, tax)
    return classify(gt, pr, tax, gt_context=gt_context), gt, pr


def types_of(res):
    return [r["error_type"] for r in res.rows]


class TaxonomyTests(unittest.TestCase):
    def test_tp(self):
        res, _, _ = run([gt_hold()], [pred(0.9)])
        self.assertEqual(types_of(res), ["TP"])
        self.assertEqual(res.missed_gt_ids, [])
        self.assertEqual(res.rows[0]["matched_ground_truth_id"], "gt:img:0")
        self.assertTrue(all(c["pass"] for c in res.checks))

    def test_human_box_error(self):
        res, _, _ = run([gt_hold()], [pred(human_bbox=[100, 0, 110, 10])])
        self.assertEqual(types_of(res), ["human_box"])
        self.assertEqual(len(res.missed_gt_ids), 1)

    def test_object_box_error(self):
        res, _, _ = run([gt_hold()], [pred(object_bbox=[100, 0, 110, 10])])
        self.assertEqual(types_of(res), ["object_box"])

    def test_both_boxes_error(self):
        res, _, _ = run([gt_hold()], [pred(human_bbox=[100, 0, 110, 10], object_bbox=[120, 0, 130, 10])])
        self.assertEqual(types_of(res), ["both_boxes"])

    def test_wrong_object_category_is_object_box_error(self):
        # "hold" is legal for both cup and person; predicting the wrong category
        # makes the category-aware object node fail while the human box matches
        res, _, _ = run([gt_hold()], [pred(object_category="person")])
        self.assertEqual(types_of(res), ["object_box"])

    def test_association(self):
        gts = [gt_hold(ground_truth_id="g1"), gt_hold(ground_truth_id="g2", human_bbox=H2, object_bbox=O2)]
        res, _, _ = run(gts, [pred(0.8, prediction_id="p1", object_bbox=O2),
                              pred(0.5, prediction_id="p2", human_bbox=H2, object_bbox=O)])
        self.assertEqual(types_of(res), ["association", "association"])
        self.assertTrue(all(r["matched_ground_truth_id"] is None for r in res.rows))
        self.assertEqual(res.rows[0]["subject_matched_gt_ids"], ["g1"])
        self.assertEqual(res.rows[0]["object_matched_gt_ids"], ["g2"])

    def test_interaction(self):
        res, _, _ = run([gt_hold()], [pred(action="drink")])
        self.assertEqual(types_of(res), ["interaction"])
        self.assertEqual(res.rows[0]["subject_matched_gt_ids"], ["gt:img:0"])
        self.assertEqual(res.rows[0]["object_matched_gt_ids"], ["gt:img:0"])
        self.assertEqual(len(res.missed_gt_ids), 1)

    def test_duplicate_keeps_first_by_score_then_input_order(self):
        res, _, _ = run([gt_hold()], [pred(0.8, prediction_id="lo"), pred(0.9, prediction_id="hi")])
        # sorted by score descending: "hi" is processed first -> TP, "lo" -> duplicate
        self.assertEqual(types_of(res), ["duplicate", "TP"])  # rows stay in input order
        by_id = {r["prediction_id"]: r for r in res.rows}
        self.assertEqual(by_id["hi"]["error_type"], "TP")
        self.assertEqual(by_id["lo"]["error_type"], "duplicate")
        self.assertEqual(by_id["lo"]["occupied_by_prediction_id"], "hi")

    def test_equal_scores_tie_keeps_input_order(self):
        res, _, _ = run([gt_hold()], [pred(0.5, prediction_id="a"), pred(0.5, prediction_id="b")])
        by_id = {r["prediction_id"]: r for r in res.rows}
        self.assertEqual(by_id["a"]["error_type"], "TP")
        self.assertEqual(by_id["b"]["error_type"], "duplicate")

    def test_no_gt_image_all_both_boxes(self):
        res, _, _ = run([], [pred(0.7)])
        self.assertEqual(types_of(res), ["both_boxes"])
        self.assertEqual(res.n_nonnull_gt, 0)

    def test_empty_predictions_all_missed(self):
        res, _, _ = run([gt_hold(), gt_hold(ground_truth_id="g2", object_bbox=O2)], [])
        self.assertEqual(res.rows, [])
        self.assertEqual(len(res.missed_gt_ids), 2)
        self.assertEqual(sum(res.counts.values()), 0)

    def test_multilabel_gt_same_boxes_two_actions(self):
        gts = [gt_hold(ground_truth_id="gh"), gt_hold(ground_truth_id="gd", action="drink")]
        res, _, _ = run(gts, [pred(0.8, prediction_id="ph", action="hold"),
                              pred(0.3, prediction_id="pd", action="drink")])
        self.assertEqual(types_of(res), ["TP", "TP"])
        self.assertEqual(res.missed_gt_ids, [])
        matched = sorted(r["matched_ground_truth_id"] for r in res.rows)
        self.assertEqual(matched, ["gd", "gh"])

    def test_iou_exact_half_boundary_matches(self):
        # [0,0,10,10] vs [0,0,5,10] has IoU exactly 0.5 -> match (>= 0.5)
        res, _, _ = run([gt_hold()], [pred(human_bbox=[0, 0, 5, 10])])
        self.assertEqual(types_of(res), ["TP"])

    def test_iou_below_half_does_not_match(self):
        res, _, _ = run([gt_hold()], [pred(human_bbox=[0, 0, 4.999, 10])])
        self.assertEqual(types_of(res), ["human_box"])

    def test_one_pixel_box_matches_continuous_iou(self):
        # continuous half-open IoU of a 1x1 box with itself is 1.0 (the historical
        # Diag-HOI inclusive implementation short-circuits such boxes to 0; the
        # public protocol deliberately uses continuous IoU)
        res, _, _ = run([gt_hold(human_bbox=[0, 0, 1, 1])], [pred(human_bbox=[0, 0, 1, 1])])
        self.assertEqual(types_of(res), ["TP"])

    def test_duplicate_gt_rows_no_fallback_to_free_gt(self):
        # two identical GT rows: the first prediction claims the earliest GT,
        # the duplicate is NOT reassigned to the still-free second GT row
        gts = [gt_hold(ground_truth_id="g1"), gt_hold(ground_truth_id="g2")]
        res, _, _ = run(gts, [pred(0.9, prediction_id="p1"), pred(0.8, prediction_id="p2")])
        by_id = {r["prediction_id"]: r for r in res.rows}
        self.assertEqual(by_id["p1"]["error_type"], "TP")
        self.assertEqual(by_id["p1"]["matched_ground_truth_id"], "g1")
        self.assertEqual(by_id["p2"]["error_type"], "duplicate")
        self.assertEqual(by_id["p2"]["matched_ground_truth_id"], "g1")
        self.assertEqual(res.missed_gt_ids, ["g2"])

    def test_exact_quality_tie_prefers_earliest_gt(self):
        # two slightly different GT boxes both exact-match; equal min-IoU tie -> earliest
        gts = [gt_hold(ground_truth_id="g1"),
               gt_hold(ground_truth_id="g2", human_bbox=H, object_bbox=[20, 0, 30, 10])]
        res, _, _ = run(gts, [pred(0.9, prediction_id="p1")])
        self.assertEqual(res.rows[0]["error_type"], "TP")
        self.assertEqual(res.rows[0]["matched_ground_truth_id"], "g1")

    def test_cross_role_person_object_can_match_human_node(self):
        # GT object is a "person" box; a prediction whose *object* box is the GT
        # human box (category person) matches that human node -> human_box error
        gts = [gt_hold(ground_truth_id="g1", object_category="person", human_bbox=H2, object_bbox=O2,
                       action="hold")]
        res, _, _ = run(gts, [pred(0.9, human_bbox=[100, 0, 110, 10], object_bbox=H2,
                                   object_category="person", action="hold")])
        self.assertEqual(types_of(res), ["human_box"])

    def test_gt_context_all_uses_null_record_boxes_as_nodes(self):
        gts = [gt_hold(ground_truth_id="gnull", human_bbox=H2, object_bbox=O2,
                       action="no_interaction"),
               gt_hold(ground_truth_id="gmain")]
        preds = [pred(human_bbox=H2, object_bbox=O2, prediction_id="p")]
        res_nonnull, _, _ = run(gts, preds, gt_context="nonnull")
        self.assertEqual(types_of(res_nonnull), ["both_boxes"])
        self.assertEqual(res_nonnull.n_null_gt, 1)
        self.assertEqual(res_nonnull.n_nonnull_gt, 1)
        res_all, _, _ = run(gts, preds, gt_context="all")
        self.assertEqual(types_of(res_all), ["association"])
        self.assertEqual(res_all.missed_gt_ids, ["gmain"])

    def test_null_predictions_excluded_from_classification(self):
        pr = {"image_id": "img", "pair_id": "p0", "human_bbox": H, "object_bbox": O,
              "object_category": "cup",
              "action_scores": {"hold": 0.8, "drink": 0.3, "no_interaction": 0.1}}
        res, _, _ = run([gt_hold()], [pr])
        self.assertEqual(res.n_null_excluded, 1)
        self.assertEqual(res.n_classified, 2)
        self.assertEqual(sorted(types_of(res)), ["TP", "interaction"])

    def test_input_order_invariance_for_distinct_scores(self):
        gts = [gt_hold()]
        a = pred(0.9, prediction_id="p1")
        b = pred(0.4, human_bbox=[100, 0, 110, 10], prediction_id="p2")
        res1, _, _ = run(gts, [a, b])
        res2, _, _ = run(gts, [b, a])
        self.assertEqual(res1.counts, res2.counts)
        self.assertEqual(types_of(res1), ["TP", "human_box"])
        self.assertEqual(sorted(types_of(res2)), ["TP", "human_box"])

    def test_error_type_constants(self):
        self.assertEqual(ERROR_TYPES, ("TP", "human_box", "object_box", "both_boxes",
                                       "association", "interaction", "duplicate"))


if __name__ == "__main__":
    unittest.main()
