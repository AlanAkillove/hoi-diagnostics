# Data format (`hoi_diag.schema`)

All inputs are plain JSON or JSON Lines (`.jsonl`); files ending in `.gz` are read transparently.
Nothing in the format depends on any external dataset layout.

## Coordinates

- Every box is `[x1, y1, x2, y2]` in image pixels, **zero-based, half-open**
  (pixel `i` occupies `[i, i + 1)`; this is the PyTorch/torchvision convention).
- A box must be finite and satisfy `x2 > x1` and `y2 > y1`; otherwise a `SchemaError` is raised.
- Continuous IoU is used everywhere (`inter / union`); boxes never get the inclusive `+1` treatment.

Historical note: the original Diag-HOI code used inclusive endpoints (right/bottom minus 1) and
short-circuits boxes whose overlap is at most one pixel to IoU 0. On the 512-source archive the two
conventions agree on every match (345,490 comparisons, no threshold flip), but synthetic 1-pixel boxes
would differ — this package follows the continuous definition.

## Scores

`score` is an arbitrary **finite** number used as an ordering key (often a model confidence). It does not
need to be a probability. Probability-based outputs (F1 threshold, BCE, Brier, ECE) are only computed when
scores lie in `[0, 1]`; otherwise the affected section reports `applicable: false` with a reason.

## Taxonomy file

```json
{
  "objects": ["person", "cup", "chair"],
  "actions": ["hold", "drink", "sit_on", "no_interaction"],
  "human_category": "person",
  "null_action": "no_interaction",
  "legal_actions": {
    "person": ["hold", "no_interaction"],
    "cup": ["hold", "drink", "no_interaction"],
    "chair": ["sit_on", "no_interaction"]
  }
}
```

| Field | Rules |
|---|---|
| `objects` | non-empty, unique; must contain `human_category` (HICO-DET lists `person` as an object category, which is what enables human–human interactions) |
| `actions` | non-empty, unique; **list order is the tie-break order for ranking** |
| `human_category` | default `"person"`; the category tag of GT human box nodes |
| `null_action` | default `"no_interaction"`; must be in `actions` if not `null`. Null predictions / null GT rows are kept in the data but excluded from the primary taxonomy |
| `legal_actions` | must have exactly one entry per object; each action must be in `actions`; unknown or illegal `(object_category, action)` combinations in GT/predictions raise `SchemaError` |

## Ground truth file

`{"images": [...], "interactions": [...]}`, a bare JSON list of records, or JSONL.

Images (optional, enables small/medium/large coverage bins):

```json
{"image_id": "img_01", "width": 640, "height": 480}
```

Records:

```json
{"image_id": "img_01", "ground_truth_id": "g1",
 "human_bbox": [80, 90, 240, 430], "object_bbox": [300, 300, 330, 335],
 "object_category": "cup", "action": "hold"}
```

- Required: `image_id`, `human_bbox`, `object_bbox`, `object_category`, `action`.
- Optional: `ground_truth_id` (auto `gt:<image>:<n>`), per-record `image_width`/`image_height`.
- Records with `action == null_action` are *null GT records*: they are counted, excluded from the
  non-null GT denominator, and their boxes only act as match nodes under `--gt-context all`.
- Duplicate explicit `ground_truth_id` or conflicting image sizes raise `SchemaError`.

## Predictions file

`{"predictions": [...]}`, a bare JSON list, or JSONL. Two record kinds can be mixed.

### 1. Triplet record

```json
{"image_id": "img_01", "prediction_id": "p1",
 "human_bbox": [80, 90, 240, 430], "object_bbox": [300, 300, 330, 335],
 "object_category": "cup", "action": "hold", "score": 0.82}
```

| Field | Notes |
|---|---|
| `prediction_id` | optional; auto `pred:<image>:<n>`; explicit ids must be unique |
| `action`, `score` | required here |
| `human_instance_id`, `object_instance_id` | optional free-form descriptors, preserved on rows |

### 2. Pair record (multi-label / pair-level scores)

```json
{"image_id": "img_01", "pair_id": "pair0",
 "human_bbox": [80, 90, 240, 430], "object_bbox": [300, 300, 330, 335],
 "object_category": "cup",
 "action_scores": {"hold": 0.82, "drink": 0.21, "no_interaction": 0.04},
 "raw_action_scores": {"hold": 0.55, "drink": 0.30, "sit_on": 0.60, "no_interaction": 0.03}}
```

- `action_scores` keys must be **legal** actions for the object category (illegal actions belong in
  `raw_action_scores`). The record is expanded into one triplet prediction per listed legal action,
  in taxonomy order, with id `<pair_id>:<action>` (default `pair:<image>:<n>`).
- `raw_action_scores` (optional) may cover *all* actions, including illegal ones. It is used only for the
  raw-vs-legal ranking contrast (`raw_all_rank`, raw all-action Top-1); it never creates predictions.
- At most one pair record is allowed per `(image_id, human_bbox, object_bbox, object_category)` key
  (ambiguous pair-level scores). Triplet rows may reuse the same key; the pair-level lookup table keeps the
  first score seen per action. Triplet rows may repeat the same boxes (duplicates are diagnosed as `duplicate`).

### Expansion, order and tie-breaks

Predictions get a global input `order` (triplet records in file order; pair records expand in taxonomy
legal-action order). Inside every image the classification processes predictions by
`(-score, order)` — equal scores keep input order. Pair keys are
`(image_id, human_bbox, object_bbox, object_category)` in order of first appearance.

### JSONL and gzip

Each line is one record (a JSON object). `.jsonl.gz` / `.json.gz` are accepted. Malformed lines raise
`SchemaError` with the line number. Image entries are only supported in the top-level JSON object form.

## Errors

All validation problems raise `hoi_diag.schema.SchemaError` (a `ValueError` subclass) with the offending
record position and field, e.g. `predictions[3].action_scores: action 'walk' is not legal for object 'cup'`.
