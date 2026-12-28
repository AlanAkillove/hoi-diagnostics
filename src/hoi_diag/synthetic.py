"""Deterministic synthetic demo dataset (no external data, no photos).

The demo taxonomy has five object categories (including ``person`` as the
human category) and six actions, one of which is the null action
``no_interaction``.  Ten synthetic "scenes" (640x480 canvases) exercise every
error type of the taxonomy plus multi-label GT, missed GT, an image without
GT, an image without predictions, negative predictions, illegal-action raw
scores and a raw-vs-legal rank flip.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

W, H = 640, 480

DEMO_TAXONOMY: dict[str, Any] = {
    "name": "hoi-diag synthetic demo taxonomy",
    "objects": ["person", "cup", "chair", "laptop", "dog"],
    "actions": ["hold", "sit_on", "type_on", "walk", "drink", "no_interaction"],
    "human_category": "person",
    "null_action": "no_interaction",
    "legal_actions": {
        "person": ["hold", "no_interaction"],
        "cup": ["hold", "drink", "no_interaction"],
        "chair": ["sit_on", "no_interaction"],
        "laptop": ["type_on", "no_interaction"],
        "dog": ["walk", "no_interaction"],
    },
}

_IMAGES = [
    ("img_01", "fruit table (tiny cup)"),
    ("img_02", "human box shifted"),
    ("img_03", "object box shifted"),
    ("img_04", "both boxes shifted"),
    ("img_05", "two people, two cups (association)"),
    ("img_06", "wrong top action (interaction)"),
    ("img_07", "duplicate prediction"),
    ("img_08", "multi-label cup pair + missed chair"),
    ("img_09", "no GT, predictions only"),
    ("img_10", "GT only, no predictions"),
]


def demo_ground_truth() -> dict[str, Any]:
    images = [{"image_id": i, "width": W, "height": H} for i, _d in _IMAGES]
    p1 = [80, 90, 240, 430]
    c_tiny = [300, 300, 330, 335]
    p2 = [100, 80, 260, 420]
    c2 = [330, 300, 390, 370]
    p3 = [90, 90, 250, 430]
    c3 = [320, 300, 380, 370]
    p4 = [60, 80, 200, 420]
    p4b = [360, 80, 500, 420]
    c4a = [220, 310, 280, 370]
    c4b = [520, 310, 580, 370]
    p6 = [100, 90, 260, 430]
    c6 = [310, 300, 370, 370]
    p7 = [80, 100, 240, 430]
    c7 = [300, 320, 360, 390]
    p8 = [70, 90, 230, 430]
    c8 = [280, 310, 340, 380]
    chair = [400, 200, 580, 440]
    p10 = [120, 90, 280, 430]
    laptop = [330, 300, 440, 390]
    recs = [
        dict(image_id="img_01", ground_truth_id="g01", human_bbox=p1, object_bbox=c_tiny, object_category="cup", action="hold"),
        dict(image_id="img_02", ground_truth_id="g02", human_bbox=p2, object_bbox=c2, object_category="cup", action="hold"),
        dict(image_id="img_03", ground_truth_id="g03", human_bbox=p3, object_bbox=c3, object_category="cup", action="hold"),
        dict(image_id="img_04", ground_truth_id="g04", human_bbox=p3, object_bbox=c3, object_category="cup", action="hold"),
        dict(image_id="img_05", ground_truth_id="g05a", human_bbox=p4, object_bbox=c4a, object_category="cup", action="hold"),
        dict(image_id="img_05", ground_truth_id="g05b", human_bbox=p4b, object_bbox=c4b, object_category="cup", action="hold"),
        dict(image_id="img_06", ground_truth_id="g06", human_bbox=p6, object_bbox=c6, object_category="cup", action="hold"),
        dict(image_id="img_07", ground_truth_id="g07", human_bbox=p7, object_bbox=c7, object_category="cup", action="hold"),
        dict(image_id="img_08", ground_truth_id="g08a", human_bbox=p8, object_bbox=c8, object_category="cup", action="hold"),
        dict(image_id="img_08", ground_truth_id="g08b", human_bbox=p8, object_bbox=c8, object_category="cup", action="drink"),
        dict(image_id="img_08", ground_truth_id="g08c", human_bbox=p8, object_bbox=chair, object_category="chair", action="sit_on"),
        dict(image_id="img_10", ground_truth_id="g10", human_bbox=p10, object_bbox=laptop, object_category="laptop", action="type_on"),
    ]
    return {"images": images, "interactions": recs}


def _pair(image_id: str, pid: str, hb, ob, obj: str, legal: dict[str, float], raw: dict[str, float] | None) -> dict[str, Any]:
    r: dict[str, Any] = {
        "image_id": image_id, "pair_id": pid,
        "human_bbox": hb, "object_bbox": ob, "object_category": obj,
        "action_scores": legal,
    }
    if raw is not None:
        r["raw_action_scores"] = raw
    return r


def demo_predictions() -> dict[str, Any]:
    p1 = [80, 90, 240, 430]
    c_tiny = [300, 300, 330, 335]
    p2 = [100, 80, 260, 420]
    c2 = [330, 300, 390, 370]
    p3 = [90, 90, 250, 430]
    c3 = [320, 300, 380, 370]
    p4 = [60, 80, 200, 420]
    p4b = [360, 80, 500, 420]
    c4a = [220, 310, 280, 370]
    c4b = [520, 310, 580, 370]
    p6 = [100, 90, 260, 430]
    c6 = [310, 300, 370, 370]
    p7 = [80, 100, 240, 430]
    c7 = [300, 320, 360, 390]
    p8 = [70, 90, 230, 430]
    c8 = [280, 310, 340, 380]
    p9 = [100, 100, 260, 420]
    dog9 = [360, 300, 480, 410]
    records: list[dict[str, Any]] = [
        # img_01: TP (hold) + interaction (drink on the same pair).  The raw
        # score table contains an illegal action (sit_on) above the GT action,
        # so the raw all-action rank of "hold" is 2 while its legal rank is 1.
        _pair("img_01", "img01_p0", p1, c_tiny, "cup",
              {"hold": 0.82, "drink": 0.21, "no_interaction": 0.04},
              {"hold": 0.55, "drink": 0.30, "sit_on": 0.60, "type_on": 0.02, "walk": 0.01, "no_interaction": 0.03}),
        # img_02: human box shifted -> human_box errors
        _pair("img_02", "img02_p0", [420, 100, 560, 400], c2, "cup",
              {"hold": 0.72, "drink": 0.18, "no_interaction": 0.02},
              {"hold": 0.70, "drink": 0.25, "sit_on": 0.05, "type_on": 0.04, "walk": 0.03, "no_interaction": 0.02}),
        # img_03: object box shifted -> object_box errors
        _pair("img_03", "img03_p0", p3, [500, 320, 560, 390], "cup",
              {"hold": 0.66, "drink": 0.14, "no_interaction": 0.02},
              {"hold": 0.64, "drink": 0.20, "sit_on": 0.04, "type_on": 0.03, "walk": 0.02, "no_interaction": 0.02}),
        # img_04: both shifted -> both_boxes errors
        _pair("img_04", "img04_p0", [420, 100, 560, 400], [500, 320, 560, 390], "cup",
              {"hold": 0.61, "drink": 0.09, "no_interaction": 0.02},
              {"hold": 0.58, "drink": 0.15, "sit_on": 0.05, "type_on": 0.02, "walk": 0.02, "no_interaction": 0.02}),
        # img_05: crossed pairs -> association errors
        _pair("img_05", "img05_p0", p4, c4b, "cup",
              {"hold": 0.77, "drink": 0.12, "no_interaction": 0.03},
              {"hold": 0.74, "drink": 0.16, "sit_on": 0.05, "type_on": 0.02, "walk": 0.02, "no_interaction": 0.03}),
        _pair("img_05", "img05_p1", p4b, c4a, "cup",
              {"hold": 0.51, "drink": 0.08, "no_interaction": 0.02},
              {"hold": 0.49, "drink": 0.12, "sit_on": 0.07, "type_on": 0.03, "walk": 0.02, "no_interaction": 0.02}),
        # img_06: same boxes, top legal action "drink" is an interaction error;
        # the low-scored legal "hold" row is the TP of this GT record
        _pair("img_06", "img06_p0", p6, c6, "cup",
              {"hold": 0.12, "drink": 0.88, "no_interaction": 0.03},
              {"hold": 0.95, "drink": 0.88, "sit_on": 0.02, "type_on": 0.01, "walk": 0.01, "no_interaction": 0.03}),
        # img_07: duplicate triplet rows (same pair and action)
        {"image_id": "img_07", "prediction_id": "img07_a", "human_bbox": p7, "object_bbox": c7,
         "object_category": "cup", "action": "hold", "score": 0.90},
        {"image_id": "img_07", "prediction_id": "img07_b", "human_bbox": p7, "object_bbox": c7,
         "object_category": "cup", "action": "hold", "score": 0.80},
        # img_08: multi-label GT pair (hold + drink both legal, both TP) and a
        # missed chair interaction (no pair covers the chair)
        _pair("img_08", "img08_p0", p8, c8, "cup",
              {"hold": 0.80, "drink": 0.35, "no_interaction": 0.05},
              {"hold": 0.70, "drink": 0.45, "sit_on": 0.06, "type_on": 0.03, "walk": 0.02, "no_interaction": 0.05}),
        # img_09: predictions without any GT in this image
        {"image_id": "img_09", "prediction_id": "img09_a", "human_bbox": p9, "object_bbox": dog9,
         "object_category": "dog", "action": "walk", "score": 0.70},
    ]
    return {"predictions": records}


def write_demo_dataset(directory: Path | str) -> dict[str, Path]:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    paths = {
        "taxonomy": d / "taxonomy.json",
        "ground_truth": d / "ground_truth.json",
        "predictions": d / "predictions.json",
    }
    paths["taxonomy"].write_text(json.dumps(DEMO_TAXONOMY, indent=2) + "\n", encoding="utf-8")
    paths["ground_truth"].write_text(json.dumps(demo_ground_truth(), indent=2) + "\n", encoding="utf-8")
    paths["predictions"].write_text(json.dumps(demo_predictions(), indent=2) + "\n", encoding="utf-8")
    return paths
