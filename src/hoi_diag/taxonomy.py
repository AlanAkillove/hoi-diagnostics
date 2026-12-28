"""Diag-HOI-style error taxonomy classification (protocol ``diag_hoi``).

Protocol (named ``diag_hoi``; not to be confused with pure geometric coverage)

* GT box nodes are built from the GT records selected by ``gt_context``
  (default ``"nonnull"``: only non-null records; ``"all"``: boxes from all
  records including null-only ones, while GT *rows* stay non-null).  Each
  record contributes a human-role node ``(human_bbox, human_category)`` and an
  object-role node ``(object_bbox, object_category)``.  Nodes are keyed by
  ``(box, category)``; a prediction box matches a node when the categories
  are equal and the continuous half-open IoU is ``>= 0.5``.  Because the
  human role uses ``taxonomy.human_category`` (e.g. ``"person"``) and that
  category is also an object category in HICO-DET, a predicted *object* box
  of category ``person`` can match a GT human node (and a predicted human box
  can match a GT object node of category ``person``) - human-human pairs.
* Predictions (non-null rows) are processed per image in order of descending
  ``score``; ties keep the input order (stable).
* ``exact`` candidates are unbilled GT rows whose human node is matched by the
  prediction's human box, whose object node is matched by the prediction's
  object box, and whose action equals the predicted action.  Among ``exact``
  candidates the one with the largest ``min(IoU_h, IoU_o)`` wins
  (ties: earliest GT record).  If that GT is free -> ``TP``; if already
  claimed -> ``duplicate`` (never falls back to a lower-quality GT).
* Otherwise, when both boxes match *some* GT node:
  ``interaction`` if a GT row exists whose two nodes are both matched by this
  prediction (same annotated pair, different action), else ``association``.
* Only the human box matches -> ``object_box``; only the object box matches
  -> ``human_box``; neither matches -> ``both_boxes``.
* ``missed_GT`` is a GT-level statistic: non-null GT rows that never received
  a ``TP`` (withheld from the prediction-side denominators).

``TP``, ``duplicate`` and box/association/interaction counts are mutually
exclusive per prediction.  Box-type errors can include object-category errors
because object nodes are category-aware.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .matching import box_iou
from .schema import GroundTruth, Predictions, Taxonomy

ERROR_TYPES = (
    "TP",
    "human_box",
    "object_box",
    "both_boxes",
    "association",
    "interaction",
    "duplicate",
)
PROTOCOL_NAME = "diag_hoi"
IOU_THRESHOLD = 0.5


@dataclass
class ClassificationResult:
    rows: list[dict[str, Any]]
    gt_rows: list[dict[str, Any]]
    missed_gt_ids: list[str]
    counts: dict[str, int]
    checks: list[dict[str, Any]]
    n_classified: int
    n_null_excluded: int
    n_nonnull_gt: int
    n_null_gt: int


def classify(
    gt: GroundTruth,
    preds: Predictions,
    tax: Taxonomy,
    gt_context: str = "nonnull",
) -> ClassificationResult:
    """Classify every non-null prediction and every non-null GT record."""
    if gt_context not in ("nonnull", "all"):
        raise ValueError(f"gt_context must be 'nonnull' or 'all', got {gt_context!r}")
    obj_idx = {o: i for i, o in enumerate(tax.objects)}
    act_idx = {a: i for i, a in enumerate(tax.actions)}
    human_idx = obj_idx[tax.human_category]
    thr = IOU_THRESHOLD

    classified = [r for r in preds.rows if not r.is_null]
    n_null_excluded = len(preds.rows) - len(classified)
    outcomes: list[dict[str, Any] | None] = [None] * len(classified)

    gt_by_image: dict[str, list] = {}
    for rec in gt.records:
        gt_by_image.setdefault(rec.image_id, []).append(rec)
    pred_by_image: dict[str, list[tuple[int, Any]]] = {}
    for pos, r in enumerate(classified):
        pred_by_image.setdefault(r.image_id, []).append((pos, r))

    image_order = list(dict.fromkeys(list(gt_by_image.keys()) + list(pred_by_image.keys())))
    gt_rows: list[dict[str, Any]] = []
    missed_ids: list[str] = []
    n_nonnull_gt = 0
    n_null_gt = 0

    for image_id in image_order:
        recs = gt_by_image.get(image_id, [])
        img_preds = pred_by_image.get(image_id, [])
        J = len(recs)
        nonnull = np.array([not tax.is_null(r.action) for r in recs], dtype=bool) if J else np.zeros(0, bool)
        n_nonnull_gt += int(nonnull.sum())
        n_null_gt += int(J - nonnull.sum())

        if J == 0 or not img_preds:
            # no GT for this image -> every prediction is both_boxes
            for pos, r in img_preds:
                outcomes[pos] = _row(r, "both_boxes")
            for j, rec in enumerate(recs):
                if nonnull[j]:
                    missed_ids.append(rec.ground_truth_id)
                    gt_rows.append(_gt_row(rec, None))
                else:
                    gt_rows.append(_gt_row(rec, None, outcome="null_excluded"))
            continue

        GH = np.asarray([r.human_bbox for r in recs], dtype=np.float64)
        GO = np.asarray([r.object_bbox for r in recs], dtype=np.float64)
        GCAT = np.asarray([obj_idx[r.object_category] for r in recs], dtype=np.int64)
        GACT = np.asarray([act_idx[r.action] for r in recs], dtype=np.int64)
        ctx = nonnull if gt_context == "nonnull" else np.ones(J, dtype=bool)

        # unique prediction pairs of this image (order of first appearance)
        pair_keys: list[tuple] = []
        key_to_p: dict[tuple, int] = {}
        for _pos, r in img_preds:
            if r.pair_key not in key_to_p:
                key_to_p[r.pair_key] = len(pair_keys)
                pair_keys.append(r.pair_key)
        PH = np.asarray([k[1] for k in pair_keys], dtype=np.float64)
        PO = np.asarray([k[2] for k in pair_keys], dtype=np.float64)
        PCAT = np.asarray([obj_idx[k[3]] for k in pair_keys], dtype=np.int64)

        h_iou = box_iou(PH, GH)
        o_iou = box_iou(PO, GO)
        # same-role node matching restricted to the GT context
        hm_pure = (h_iou >= thr) & ctx[None, :]                                    # human box vs GT human node
        om_pure = (o_iou >= thr) & (PCAT[:, None] == GCAT[None, :]) & ctx[None, :]  # object box vs GT object node
        # "node matched" flags used for the box/association branches also accept
        # cross-role matches through the human category (HICO-DET lists person
        # as an object category): a human box can hit a person-category object
        # node and a person-category object box can hit a GT human node.
        hm = hm_pure
        om = om_pure
        if (GCAT == human_idx).any():
            hm = hm | ((box_iou(PH, GO) >= thr) & (GCAT == human_idx)[None, :] & ctx[None, :])
        if (PCAT == human_idx).any():
            om = om | ((box_iou(PO, GH) >= thr) & (PCAT == human_idx)[:, None] & ctx[None, :])
        sub_matched = hm.any(axis=1)
        obj_matched = om.any(axis=1)
        # an annotated pair exists for this prediction pair only when the same
        # GT row has its human node hit by the human box AND its object node hit
        # by the object box (same-role matches)
        pair_has = (hm_pure & om_pure & nonnull[None, :]).any(axis=1)
        quality = np.minimum(h_iou, o_iou)

        # exact-match candidate lookup: (pair, action) -> record indices
        candidates: dict[tuple[int, int], list[int]] = {}
        for p in range(len(pair_keys)):
            idx = np.flatnonzero(hm_pure[p] & om_pure[p] & nonnull)
            for j in idx:
                candidates.setdefault((p, int(GACT[j])), []).append(int(j))

        used = np.zeros(J, dtype=bool)
        owner: list[Any] = [None] * J
        ordered = sorted(img_preds, key=lambda item: (-item[1].score, item[1].order))
        for pos, r in ordered:
            p = key_to_p[r.pair_key]
            a = act_idx[r.action]
            if sub_matched[p] and obj_matched[p]:
                cand = candidates.get((p, a))
                if cand:
                    q = quality[p, cand]
                    best = cand[int(np.argmax(q))]
                    rec_best = recs[best]
                    if not used[best]:
                        used[best] = True
                        owner[best] = r
                        outcomes[pos] = _row(r, "TP", matched_gt=rec_best.ground_truth_id,
                                             quality=float(q[int(np.argmax(q))]))
                    else:
                        outcomes[pos] = _row(
                            r, "duplicate",
                            matched_gt=rec_best.ground_truth_id,
                            occupied_by=owner[best].prediction_id,
                            quality=float(q[int(np.argmax(q))]),
                        )
                else:
                    typ = "interaction" if pair_has[p] else "association"
                    rows_hm = [recs[j].ground_truth_id for j in np.flatnonzero(hm_pure[p] & nonnull)]
                    rows_om = [recs[j].ground_truth_id for j in np.flatnonzero(om_pure[p] & nonnull)]
                    outcomes[pos] = _row(r, typ, related={"subject_matched_gt_ids": rows_hm,
                                                          "object_matched_gt_ids": rows_om})
            elif sub_matched[p]:
                rows_hm = [recs[j].ground_truth_id for j in np.flatnonzero(hm[p] & nonnull)]
                outcomes[pos] = _row(r, "object_box", related={"subject_matched_gt_ids": rows_hm})
            elif obj_matched[p]:
                rows_om = [recs[j].ground_truth_id for j in np.flatnonzero(om[p] & nonnull)]
                outcomes[pos] = _row(r, "human_box", related={"object_matched_gt_ids": rows_om})
            else:
                outcomes[pos] = _row(r, "both_boxes")

        for j, rec in enumerate(recs):
            if nonnull[j]:
                matched_by = owner[j].prediction_id if owner[j] is not None else None
                gt_rows.append(_gt_row(rec, matched_by))
                if matched_by is None:
                    missed_ids.append(rec.ground_truth_id)
            else:
                gt_rows.append(_gt_row(rec, None, outcome="null_excluded"))

    rows = [o for o in outcomes if o is not None]
    counts = Counter(r["error_type"] for r in rows)
    error_counts = {t: int(counts.get(t, 0)) for t in ERROR_TYPES}
    n = len(rows)
    missed = len(missed_ids)
    checks = [
        _check("error_types_sum_to_classified",
               "sum(error_counts) == number of classified non-null predictions",
               sum(error_counts.values()) == n, f"{sum(error_counts.values())} == {n}"),
        _check("tp_plus_missed_equals_gt",
               "TP + missed_GT == number of non-null GT records",
               error_counts["TP"] + missed == n_nonnull_gt,
               f"{error_counts['TP']} + {missed} == {n_nonnull_gt}"),
        _check("tp_at_most_gt", "TP <= non-null GT records",
               error_counts["TP"] <= n_nonnull_gt, f"{error_counts['TP']} <= {n_nonnull_gt}"),
    ]
    return ClassificationResult(
        rows=rows,
        gt_rows=gt_rows,
        missed_gt_ids=missed_ids,
        counts=error_counts,
        checks=checks,
        n_classified=n,
        n_null_excluded=n_null_excluded,
        n_nonnull_gt=n_nonnull_gt,
        n_null_gt=n_null_gt,
    )


def _row(r, error_type: str, matched_gt: str | None = None, occupied_by: str | None = None,
         quality: float | None = None, related: dict | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "prediction_id": r.prediction_id,
        "image_id": r.image_id,
        "error_type": error_type,
        "score": float(r.score),
        "object_category": r.object_category,
        "action": r.action,
        "matched_ground_truth_id": matched_gt,
        "occupied_by_prediction_id": occupied_by,
        "quality": quality,
    }
    if related:
        out.update(related)
    return out


def _gt_row(rec, matched_by: str | None, outcome: str | None = None) -> dict[str, Any]:
    if outcome is None:
        outcome = "TP" if matched_by is not None else "missed"
    return {
        "ground_truth_id": rec.ground_truth_id,
        "image_id": rec.image_id,
        "object_category": rec.object_category,
        "action": rec.action,
        "matched_by_prediction_id": matched_by,
        "outcome": outcome,
    }


def _check(cid: str, description: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"id": cid, "description": description, "pass": bool(ok), "detail": detail}
