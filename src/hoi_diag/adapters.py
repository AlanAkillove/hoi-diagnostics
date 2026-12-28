"""Optional adapters turning external prediction caches into hoi_diag inputs.

These adapters only read plain JSON/NPZ artifacts (no third-party research
code is imported).  They exist so that historical CoViR-HOI Phase15 caches
can be re-diagnosed with the new tool for local parity regression; the
public demo and custom-input users never need them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _inverse(mapping: list[int]) -> dict[int, int]:
    return {value: index for index, value in enumerate(mapping)}


def covir_phase15_dataset(repo_root: str | Path, limit: int | None = None) -> dict[str, Any]:
    """Build hoi_diag inputs from the frozen CoViR-HOI Phase15 512-source cache.

    Returns ``{"taxonomy": dict, "ground_truth": dict, "predictions": dict}``
    ready for :func:`hoi_diag.schema.load_taxonomy` and friends:

    * taxonomy: 80 UPT/COCO-order object names (``person`` first), 117 verb
      names, legal action lists per object, null action ``no_interaction``.
    * ground truth: native records of the 512 sources (stage2 indices mapped
      to UPT names; boxes stay zero-based half-open; image sizes attached).
    * predictions: one pair record per cached pair.  ``action_scores`` are
      the cached final scores of the legal actions (``scores``), and
      ``raw_action_scores`` are ``sigmoid(logits)`` over all 117 actions
      (monotonic in the cached logits, used for the raw-vs-legal ranking).
    """
    root = Path(repo_root)
    tax14 = json.loads((root / "reports/phase14/taxonomy.json").read_text(encoding="utf-8"))
    objects = list(tax14["objects"])
    verbs = list(tax14["verbs"])
    objects_to_covir = list(tax14["objects_to_covir"])
    verbs_to_covir = list(tax14["verbs_to_covir"])
    object_to_verb = tax14["object_to_verb"]
    ci = _inverse(objects_to_covir)  # stage2 category -> UPT object index
    vi = _inverse(verbs_to_covir)    # stage2 verb -> UPT verb index
    null_action = "no_interaction"
    assert verbs.index(null_action) == 57
    assert objects.index("person") == 0

    taxonomy = {
        "name": "covir-phase14-taxonomy",
        "objects": objects,
        "actions": verbs,
        "legal_actions": {objects[i]: [verbs[v] for v in object_to_verb[i]] for i in range(len(objects))},
        "human_category": "person",
        "null_action": null_action,
    }

    manifest = json.loads((root / "reports/phase15/source_manifest.json").read_text(encoding="utf-8"))["sources"]
    if limit is not None:
        manifest = manifest[:limit]
    native = json.loads((root / "reports/phase13/native_gt.json").read_text(encoding="utf-8"))
    ground = {s["source_id"]: s["records"] for s in native["sources"]}

    images = [{"image_id": s["source_id"], "width": s["width"], "height": s["height"]} for s in manifest]
    gt_records: list[dict[str, Any]] = []
    for s in manifest:
        image_id = s["source_id"]
        for g in ground[image_id]:
            gt_records.append({
                "image_id": image_id,
                "ground_truth_id": f"{image_id}#{g['rid']}",
                "human_bbox": [float(v) for v in g["h"]],
                "object_bbox": [float(v) for v in g["o"]],
                "object_category": objects[ci[g["category"]]],
                "action": verbs[vi[g["verb"]]],
            })

    pred_records: list[dict[str, Any]] = []
    for s in manifest:
        image_id = s["source_id"]
        path = root / "cache/phase15/features" / f"{image_id}.npz"
        with np.load(path, allow_pickle=False) as z:
            boxes = z["original_boxes"].astype(np.float64)
            hi = z["hi"]; oi = z["oi"]; objs = z["objects"]; scores = z["scores"]
            logits = z["logits"].astype(np.float64)
            legal = z["legal"]
        prob = 1.0 / (1.0 + np.exp(-logits))
        P = len(hi)
        for p in range(P):
            obj = int(objs[p])
            li = object_to_verb[obj]
            mask = np.zeros(len(verbs), dtype=bool)
            mask[li] = True
            if not np.array_equal(legal[p], mask):
                raise ValueError(f"{image_id} pair {p}: cached legal mask differs from taxonomy legal list")
            pred_records.append({
                "image_id": image_id,
                "pair_id": f"{image_id}:{p}",
                "human_bbox": boxes[int(hi[p])].tolist(),
                "object_bbox": boxes[int(oi[p])].tolist(),
                "object_category": objects[obj],
                "action_scores": {verbs[v]: float(scores[p, v]) for v in li},
                "raw_action_scores": dict(zip(verbs, prob[p].tolist())),
            })

    return {
        "taxonomy": taxonomy,
        "ground_truth": {"images": images, "interactions": gt_records},
        "predictions": {"predictions": pred_records},
    }
