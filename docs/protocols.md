# Protocols

`hoi-diag` keeps four analyses under **separate named protocols**. They answer different questions and
must never be mixed or reported as one number (in particular: none of them is detection mAP).

Every ratio in the outputs is a `{"numerator", "denominator", "value", "applicable", "note"}` object so the
support and applicability travel with the value.

## 1. `diag_hoi` — classification error taxonomy

Files: `src/hoi_diag/taxonomy.py`; counts in `summary.json → error_counts`.

**GT box nodes.** Each non-null GT record contributes a human node `(human_bbox, human_category)` and an
object node `(object_bbox, object_category)`. Under `gt_context="nonnull"` (default) only non-null records
contribute nodes; under `gt_context="all"` boxes from null records also act as nodes while GT *rows* remain
non-null. A prediction box matches a node when the categories are equal and continuous IoU `>= 0.5`.
Because the human role uses `human_category` (e.g. `"person"`) and HICO-DET also lists `person` as an object
category, a person-category *object* box can match a GT human node and a human box can match a person-category
object node (human–human pairs).

**Decision order.** Non-null predictions are processed per image by `(-score, input order)`:

| outcome | condition |
|---|---|
| `TP` | an **exact** GT row exists (its human node matched by the human box, its object node matched by the object box, same action), chosen by largest `min(IoU_h, IoU_o)` (ties → earliest GT record), and that GT row is free |
| `duplicate` | same, but the chosen GT row was already claimed — **no fallback** to a lower-quality exact GT |
| `interaction` | no exact row; both boxes match nodes and some GT row has both of its nodes matched by this prediction (same annotated pair, different action) |
| `association` | no exact row; both boxes match nodes but no single GT row has both nodes matched |
| `object_box` | only the human box matches (any node of `human_category`) |
| `human_box` | only the object box matches (any node of the predicted category) |
| `both_boxes` | neither box matches any node |

`missed_GT` is GT-side: non-null GT rows that never received a TP. It is **not** added to prediction
denominators. Box-type errors can contain object-category errors because object nodes are category-aware.

`sum(error_counts) == classified predictions`, `TP + missed_GT == non-null GT records`: these conservation
checks are computed and stored in `summary.json → conservation_checks`.

**Derived detection-style metrics** (`detection_metrics`): `TP`, `FP = classified − TP`,
`FN = missed_GT`, micro precision / recall / F1, fraction of GT-images with at least one TP. These are
denominator-disciplined counts on hard predictions — not AP.

## 2. `geometric_coverage` — GT coverage

Files: `src/hoi_diag/coverage.py`; `summary.json → coverage`, `coverage_records.csv`.

For each GT record (null records are also listed and separately scoped) and the set of unique predicted
*pairs* (box pairs from the prediction rows):

| metric | definition |
|---|---|
| `human_covered` | ∃ predicted pair with `IoU(human_box, GT human box) >= 0.5` (category-agnostic) |
| `object_covered` | ∃ pair with `IoU(object_box, GT object box) >= 0.5` (category-agnostic) |
| `pair_geometry_covered` | ∃ pair with both of the above |
| `pair_category_correct` | ∃ geometrically matching pair whose predicted object category equals the GT category |

Scopes: `nonnull` (primary, denominator = non-null GT records), `all`, and `null` when null GT rows exist.
Size bins (`small < 1%`, `medium < 10%`, `large >= 10%` of GT object-box area / image area) are reported
only when image sizes are available. `pair_category_correct` implies `pair_geometry_covered` (checked).

## 3. `conditional_action_ranking` — does the right action rank high on a correct pair?

Files: `src/hoi_diag/ranking.py`; `summary.json → conditional_ranking`, `ranking_records.csv`.

For every non-null GT record with at least one *category-correct* pair, one **representative pair** is
chosen by geometry only: largest `min(IoU_h, IoU_o)` (ties: earliest pair in input order). Inside that pair:

| rank | computed among |
|---|---|
| `legal_rank` | scored legal actions of the pair (null action included when legal & scored) |
| `legal_nonnull_rank` | same, null action removed |
| `raw_all_rank` | all scored actions in the pair's `raw_action_scores` (requires pair-level raw scores) |
| `null_above_gt` | null action outscores the GT action in the raw table (or legal scores if raw is absent) |

Rank ties follow taxonomy action order. A GT action that was never scored on the representative pair has
rank `None` and counts as a miss. The primary outputs are Top-1/3/5 fractions over the
`conditional_records` denominator (== count of GT records with a category-correct pair), plus
`raw_all_top1` and `null_above_gt` fractions with their own applicability flags.

## 4. `conditional_action_multilabel` — multi-label action metrics on representative pairs

Files: `src/hoi_diag/metrics.py` (and `diagnose.py::_conditional_action_metrics`); `action_metrics.json`.

Only produced when pair-level `action_scores` exist and lie in `[0, 1]`. Rows = GT records with a
category-correct pair; columns = non-null actions legal for the GT object category (masked to actions that
were scored). Reports per-class entries/positives/negatives, AP and F1@0.5 only for classes with **both**
positives and negatives (undefined → `null`, never silently zeroed), macro over an explicitly fixed class
list (actions with ≥ 1 positive; undefined primary classes listed), micro pooled over the mask, and pooled
BCE / Brier / ECE (15 equal-width bins). AP is tie-aware step-interpolated average precision (identical to
scikit-learn's `average_precision_score`).

## 5. `budget_sensitivity` — per-image prediction budget sweep

Files: `src/hoi_diag/budget.py`, `src/hoi_diag/cli.py` (`hoi-diag budget`), figures in
`visualization.py`; outputs `summary.json`, `budget_metrics.csv`, `budget_error_breakdown.csv`.

* **K** = number of non-null predicted triplets kept per image after sorting by descending `score`
  (ties: input order); `ALL` keeps everything. K counts final triplet predictions, **not** proposals,
  and does not affect inference cost.
* For every K the `diag_hoi` classification is **re-run from scratch** on the truncated set
  (labels are never sliced from a full run). `prefix_label_mismatches_vs_all` checks that the retained
  rows keep their `ALL`-run labels.
* Metrics per K: `kept`, `tp`, `fp = kept − tp`, `fn = missed GT`, micro precision (`tp/kept`),
  recall (`tp / non-null GT`), F1 (`2·tp / (2·tp + fp + fn)`), `images_with_at_least_one_tp`,
  `tp_retention = tp(K)/tp(ALL)`, `compression_ratio = kept(K)/kept(ALL)`, per-type counts and shares of
  `kept` and of `fp`. An internal `ALL` reference is always computed for retention/compression.
* Optional image-level paired bootstrap (`--bootstrap B --seed S`): the same resampled image indices are
  reused across budgets (paired); percentile intervals are reported for precision/recall/F1/image coverage
  and paired differences against `ALL` when `ALL` is among the budgets.
  Each draw uses the sum of TP + FN for recall and the number of sampled images with
  non-null GT for image coverage, counting repeats. Delta fields average paired differences
  over valid draws. Zero denominators exclude that draw for the affected metric only.
  With no valid draws, the estimate and interval are undefined (null).
* Typed error messages for invalid budgets (`0`, duplicates, non-integers). Caveats embedded in the output:
  K is not an inference acceleration; the F1-maximising K is a descriptive property of the supplied score
  distribution, not a deployment recommendation; none of these numbers is detection mAP.

## What these are not

- **Not detection mAP.** There is no 600-class AP over ranked predictions; no official HICO-DET protocol
  (Default/Known-Object, 11-point AP, duplicate best-IoU assignment, undefined classes counted as zero) is
  implemented.
- **Not an accuracy score.** Coverage and conditional Top-k count *existence* and *rank of the GT action*;
  hard error types are mutually exclusive counts.
- **Not a generalization claim.** Dataset provenance, consumption and independence are the caller's
  responsibility; `summary.json → protocols.caveats` repeats this inside every output.
- **Tie-breaking is fixed** (see above); results are deterministic for a given input file order.
