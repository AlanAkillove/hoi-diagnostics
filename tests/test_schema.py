"""Schema / loader validation tests."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from hoi_diag.schema import (
    SchemaError,
    load_ground_truth,
    load_predictions,
    load_taxonomy,
    parse_bbox,
)

TAX = {
    "name": "tiny",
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

GT = {
    "images": [{"image_id": "img1", "width": 100, "height": 80}],
    "interactions": [
        {"image_id": "img1", "ground_truth_id": "g1", "human_bbox": [0, 0, 10, 10],
         "object_bbox": [20, 0, 30, 10], "object_category": "cup", "action": "hold"},
    ],
}


class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.tax = load_taxonomy(TAX)

    def test_taxonomy_from_dict_and_validation(self):
        self.assertEqual(len(self.tax.objects), 3)
        self.assertTrue(self.tax.is_legal("cup", "drink"))
        self.assertFalse(self.tax.is_legal("chair", "drink"))
        self.assertTrue(self.tax.is_null("no_interaction"))
        with self.assertRaises(SchemaError):
            load_taxonomy({**TAX, "legal_actions": {"cup": ["hold"]}})
        with self.assertRaises(SchemaError):
            load_taxonomy({**TAX, "human_category": "robot"})
        with self.assertRaises(SchemaError):
            load_taxonomy({**TAX, "null_action": "nope"})
        with self.assertRaises(SchemaError):
            load_taxonomy({**TAX, "legal_actions": {**TAX["legal_actions"], "cup": ["fly"]}})
        with self.assertRaises(SchemaError):
            load_taxonomy({**TAX, "objects": ["person", "person", "cup", "chair"],
                           "legal_actions": {**TAX["legal_actions"], "person": ["hold", "no_interaction"]}})

    def test_taxonomy_roundtrip(self):
        again = load_taxonomy(self.tax.to_dict())
        self.assertEqual(again.to_dict(), self.tax.to_dict())

    def test_parse_bbox(self):
        self.assertEqual(parse_bbox([0, 0, 10, 10], "b"), (0.0, 0.0, 10.0, 10.0))
        for bad in ([0, 0, 10], [0, 0, 10, 10, 1], [10, 0, 10, 10], [0, 10, 10, 5],
                    [0, 0, float("nan"), 10], [0, 0, float("inf"), 10], ["a", 0, 1, 1], "nope", None):
            with self.assertRaises(SchemaError, msg=str(bad)):
                parse_bbox(bad, "b")

    def test_gt_shapes_and_ids(self):
        gt = load_ground_truth(GT, self.tax)
        self.assertEqual(len(gt.records), 1)
        self.assertEqual(gt.records[0].ground_truth_id, "g1")
        self.assertEqual(gt.images["img1"].width, 100)
        # plain list form, auto ids
        rec_no_id = {k: v for k, v in GT["interactions"][0].items() if k != "ground_truth_id"}
        gt2 = load_ground_truth([rec_no_id], self.tax)
        self.assertEqual(gt2.records[0].ground_truth_id, "gt:img1:0")
        with self.assertRaises(SchemaError):
            load_ground_truth([GT["interactions"][0], GT["interactions"][0]], self.tax)  # duplicate id
        with self.assertRaises(SchemaError):
            load_ground_truth([{**GT["interactions"][0], "ground_truth_id": None,
                                "object_category": "rocket"}], self.tax)

    def test_gt_illegal_and_missing_fields(self):
        rec = dict(GT["interactions"][0])
        with self.assertRaises(SchemaError):
            load_ground_truth([{**rec, "action": "drink", "object_category": "chair"}], self.tax)
        with self.assertRaises(SchemaError):
            load_ground_truth([{k: v for k, v in rec.items() if k != "human_bbox"}], self.tax)
        with self.assertRaises(SchemaError):
            load_ground_truth([{**rec, "image_width": 100}], self.tax)  # height missing
        with self.assertRaises(SchemaError):
            load_ground_truth({"images": [{"image_id": "a", "width": 10, "height": 10},
                                          {"image_id": "a", "width": 10, "height": 10}]}, self.tax)
        with self.assertRaises(SchemaError):
            load_ground_truth({"images": [{"image_id": "a", "width": 0, "height": 10}]}, self.tax)

    def test_predictions_triplet_and_expansion(self):
        preds = load_predictions({
            "predictions": [
                {"image_id": "img1", "prediction_id": "t1", "human_bbox": [40, 0, 50, 10],
                 "object_bbox": [60, 0, 70, 10], "object_category": "cup", "action": "hold", "score": 0.9},
                {"image_id": "img1", "pair_id": "p0", "human_bbox": [0, 0, 10, 10],
                 "object_bbox": [20, 0, 30, 10], "object_category": "cup",
                 "action_scores": {"drink": 0.4, "hold": 0.2, "no_interaction": 0.1},
                 "raw_action_scores": {"hold": 0.5, "drink": 0.6, "sit_on": 0.7, "no_interaction": 0.1}},
            ]
        }, self.tax)
        self.assertEqual(preds.n_records_read, 2)
        self.assertEqual(len(preds.rows), 4)  # 1 triplet + 3 expanded legal actions (incl. null)
        expanded = [r for r in preds.rows if r.kind == "pair"]
        # legal order of "cup" is hold, drink, no_interaction
        self.assertEqual([r.action for r in expanded], ["hold", "drink", "no_interaction"])
        self.assertEqual([r.prediction_id for r in expanded], ["p0:hold", "p0:drink", "p0:no_interaction"])
        self.assertEqual([r.score for r in expanded], [0.2, 0.4, 0.1])
        self.assertTrue(expanded[2].is_null)
        self.assertFalse(expanded[0].is_null)
        self.assertEqual(len(preds.pair_order), 2)  # distinct box pairs stay separate
        key = preds.rows[1].pair_key
        self.assertEqual(preds.pair_scores[key]["hold"], 0.2)
        self.assertEqual(set(preds.raw_pair_scores[key]), {"hold", "drink", "sit_on", "no_interaction"})

    def test_prediction_errors(self):
        base = {"image_id": "img1", "human_bbox": [0, 0, 10, 10], "object_bbox": [20, 0, 30, 10],
                "object_category": "cup", "action": "hold", "score": 0.5}
        with self.assertRaises(SchemaError):
            load_predictions([{**base, "action": "walk"}], self.tax)  # unknown action
        with self.assertRaises(SchemaError):
            load_predictions([{**base, "object_category": "chair"}], self.tax)  # illegal combo
        with self.assertRaises(SchemaError):
            load_predictions([{**base, "score": float("nan")}], self.tax)
        with self.assertRaises(SchemaError):
            load_predictions([{**base, "prediction_id": "dup"}, {**base, "prediction_id": "dup"}], self.tax)
        with self.assertRaises(SchemaError):
            load_predictions([{**base, "action_scores": {"hold": 0.3}}], self.tax)  # mixes kinds
        with self.assertRaises(SchemaError):
            load_predictions([{k: v for k, v in base.items() if k not in ("action", "score")}], self.tax)
        with self.assertRaises(SchemaError):
            load_predictions([{**base, "action": None}], self.tax)
        pair = {"image_id": "img1", "human_bbox": [0, 0, 10, 10], "object_bbox": [20, 0, 30, 10],
                "object_category": "cup", "action_scores": {"hold": 0.3, "walk": 0.2}}
        with self.assertRaises(SchemaError):  # illegal action in action_scores
            load_predictions([pair], self.tax)
        with self.assertRaises(SchemaError):  # duplicate pair records
            load_predictions([{**pair, "action_scores": {"hold": 0.3}}, {**pair, "action_scores": {"hold": 0.4}}], self.tax)
        with self.assertRaises(SchemaError):
            load_predictions([{**pair, "action_scores": {}}], self.tax)

    def test_triplet_and_pair_record_may_share_a_pair_key(self):
        base = {"image_id": "img1", "human_bbox": [0, 0, 10, 10], "object_bbox": [20, 0, 30, 10],
                "object_category": "cup"}
        triplet = {**base, "prediction_id": "t1", "action": "hold", "score": 0.9}
        pair = {**base, "pair_id": "p0", "action_scores": {"hold": 0.2, "drink": 0.5}, "raw_action_scores": {"hold": 0.4}}
        for records in ([triplet, pair], [pair, triplet]):  # order-independent acceptance
            preds = load_predictions(records, self.tax)
            self.assertEqual(len(preds.pair_order), 1)
            key = preds.pair_order[0]
            # first score seen per action wins for the pair-level lookup table
            first = records[0]
            if "action" in first:
                self.assertEqual(preds.pair_scores[key]["hold"], 0.9)
                self.assertEqual(preds.pair_scores[key]["drink"], 0.5)
            else:
                self.assertEqual(preds.pair_scores[key]["hold"], 0.2)
            self.assertEqual(preds.raw_pair_scores[key]["hold"], 0.4)

    def test_files_jsonl_and_gzip(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tax_path = d / "tax.json"
            tax_path.write_text(json.dumps(TAX), encoding="utf-8")
            gt_path = d / "gt.jsonl"
            gt_path.write_text("\n".join(json.dumps(r) for r in GT["interactions"]) + "\n", encoding="utf-8")
            pred_path = d / "pred.jsonl.gz"
            rec = {"image_id": "img1", "human_bbox": [0, 0, 10, 10], "object_bbox": [20, 0, 30, 10],
                   "object_category": "cup", "action": "hold", "score": 0.5}
            with gzip.open(pred_path, "wt", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
                f.write("not json\n")
            tax = load_taxonomy(tax_path)
            gt = load_ground_truth(gt_path, tax)
            self.assertEqual(len(gt.records), 1)
            with self.assertRaises(SchemaError):
                load_predictions(pred_path, tax)  # malformed JSONL line
            pred_path2 = d / "pred.jsonl"
            pred_path2.write_text(json.dumps(rec) + "\n", encoding="utf-8")
            preds = load_predictions(pred_path2, tax)
            self.assertEqual(len(preds.rows), 1)
            with self.assertRaises(SchemaError):
                load_taxonomy(d / "missing.json")
            bad = d / "bad.json"
            bad.write_text("{oops", encoding="utf-8")
            with self.assertRaises(SchemaError):
                load_taxonomy(bad)

    def test_optional_instance_ids_preserved(self):
        preds = load_predictions([
            {"image_id": "img1", "human_bbox": [0, 0, 10, 10], "object_bbox": [20, 0, 30, 10],
             "object_category": "cup", "action": "hold", "score": 0.5,
             "human_instance_id": "h0", "object_instance_id": "o1"},
        ], self.tax)
        self.assertEqual(preds.rows[0].human_instance_id, "h0")
        self.assertEqual(preds.rows[0].object_instance_id, "o1")


if __name__ == "__main__":
    unittest.main()
