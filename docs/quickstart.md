# Quickstart

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -e .
```

Tested on Python 3.10 and 3.12; needs `numpy` and `matplotlib`. Everything runs on CPU. No dataset,
model or network access is required for the demo.

## 1. The synthetic demo (no data required)

```bash
hoi-diag demo --output demo_output
```

This generates a deterministic synthetic dataset (10 abstract scenes on 640×480 canvases, five object
categories including `person`, six actions including `no_interaction`) into `demo_output/data/`, runs the
full diagnosis and writes:

```text
demo_output/output/
  summary.json                 all scalars, fractions and protocol descriptions
  predictions.csv              per-prediction error type, score, matched GT, occupied-by
  ground_truth.csv             per-GT outcome (TP / missed / null_excluded)
  coverage_records.csv         per-GT coverage flags and pair counts
  ranking_records.csv          per-GT representative-pair action ranks
  per_image.csv / per_object_category.csv / per_action.csv
  action_metrics.json          conditional action multi-label metrics (AP/F1/BCE/Brier/ECE)
  cases.json                   top case per error type + closest missed GT
  figures/                     error_distribution, coverage_overview, conditional_topk,
                               confidence_error_profile, interaction_schematic,
                               gt_vs_pred_scene{1,2}, cases/case_<type>.png (+ .svg)
  report.html                  self-contained report (inline CSS + base64 PNG, no JS)
demo_output/report.html        the same report after the extra demo figures (notation schematic +
                               two synthetic scene comparisons) are added
```

Expected demo counts (asserted by the tests): 19 classified predictions, TP 5, human_box 2, object_box 2,
both_boxes 3, association 4, interaction 2, duplicate 1, missed GT 7, category-correct coverage 5 / 12,
conditional Top-1 3 / 5, raw all-action Top-1 2 / 4.

## 2. Diagnose your own predictions

```bash
hoi-diag diagnose \
  --gt ground_truth.json --pred predictions.json --taxonomy taxonomy.json \
  --output my_report/ \
  --note "my detector v1 on my validation split"
```

Options:

| option | effect |
|---|---|
| `--gt-context {nonnull,all}` | GT box-node context for classification (default `nonnull`) |
| `--top-cases N` | number of example cases exported per error type (default 5) |
| `--note TEXT` | provenance note stored in `summary.json` and shown in the report |
| `--image-dir DIR` | optional directory with local images (`<image_id>` / `.jpg` / `.png`) used as case-figure backgrounds (repeatable); without it case figures are drawn on a synthetic canvas |
| `--no-figures`, `--no-report` | skip figure / report generation |

The command prints a compact JSON summary (`classified_predictions`, `error_counts`, `missed_gt`,
`pair_category_correct`, `conditional_top1`, `checks_all_pass`).

## 3. Prediction budget sweep

```bash
hoi-diag budget \
  --gt ground_truth.json --pred predictions.json --taxonomy taxonomy.json \
  --output my_budget/ \
  --budgets 1,2,3,5,10,20,50,100,ALL \
  --bootstrap 1000 --seed 0
```

For every budget K the top-K non-null predictions per image are kept (score descending, ties keep input
order) and the full `diag_hoi` classification is re-run from scratch. Options:

| option | effect |
|---|---|
| `--budgets` | comma-separated K values and/or `ALL` (default `1,2,3,5,10,20,50,100,ALL`) |
| `--bootstrap B` | image-level paired bootstrap resamples (default 0 = off); adds 95% intervals and paired deltas vs `ALL` |
| `--seed S` | bootstrap seed |
| `--no-figures` | skip the three figures |

Outputs: `summary.json`, `budget_metrics.csv`, `budget_error_breakdown.csv`, and
`figures/{precision_recall_by_budget,error_composition_by_budget,fp_composition_by_budget}.png|.svg`.
Metrics include `kept`, `tp`, `fp`, `fn`, precision/recall/F1, TP retention vs `ALL`, compression ratio,
and per-type shares of kept predictions and of FP. See
[protocols.md](protocols.md#5-budget_sensitivity--per-image-prediction-budget-sweep).
K only trims the output list — it does not accelerate inference; the F1-maximising budget is a
descriptive property of the supplied predictions, not a deployment recommendation.

## 4. Re-render a report

```bash
hoi-diag report --input my_report/ --output my_report/report.html --title "My HOI diagnosis"
```

(Most often you just open the `report.html` already written by `diagnose` / `demo`.)

## 5. Working with pair-level scores

To get the full conditional-ranking analysis (raw all-action rank, null-above-GT, conditional action
multi-label metrics) supply **pair records**:

```json
{"image_id": "img_01", "pair_id": "p0",
 "human_bbox": [80, 90, 240, 430], "object_bbox": [300, 300, 330, 335], "object_category": "cup",
 "action_scores": {"hold": 0.82, "drink": 0.21, "no_interaction": 0.04},
 "raw_action_scores": {"hold": 0.55, "drink": 0.30, "sit_on": 0.60, "no_interaction": 0.03}}
```

`action_scores` holds the scored **legal** actions (expanded into predictions in taxonomy order);
`raw_action_scores` optionally holds scores for **all** actions (e.g. pre-mask logits) and is used only for
the raw-vs-legal ranking contrast. With plain triplet predictions the analysis still runs; the raw columns
are simply reported as not applicable.

## 6. Using the library

```python
from hoi_diag import load_taxonomy, load_ground_truth, load_predictions, run_diagnosis, run_budget_analysis

tax = load_taxonomy("taxonomy.json")
gt = load_ground_truth("ground_truth.json", tax)
preds = load_predictions("predictions.json", tax)
result = run_diagnosis(gt, preds, tax, gt_context="nonnull", top_cases=5, note="...")
result["summary"]["error_counts"]["TP"]["count"]

budget = run_budget_analysis(gt, preds, tax, [1, 3, 5, 10, "ALL"], bootstrap=200, seed=0)
```

Or call the full pipeline (`hoi_diag.pipeline.diagnose_to_directory`) which also writes the tables,
figures and HTML report; `hoi_diag.budget.write_budget_outputs` writes the budget tables.

## 7. Output conventions

- Mutable numeric outputs are fractions: `{"numerator", "denominator", "value", "applicable"}`.
- `null_excluded` predictions (action == `null_action`) and null GT records are counted in `counts` but kept
  out of the primary taxonomy / non-null GT denominators.
- Every run stores `protocols` (names, thresholds, ordering rules) and `conservation_checks` in
  `summary.json`; `checks_all_pass` in the CLI output is `true` for consistent results.
- CSV files use UTF-8, `true`/`false` booleans, `;`-joined lists and empty strings for missing values.

## 8. Tests

```bash
python -m unittest discover -s tests -v
```

77 tests, no GPU, no external data (a scikit-learn cross-check and the 4 real-data parity tests skip
automatically when scikit-learn / `HOI_DIAG_PARITY_REPO` are absent).

Real-data parity (optional, local archive checkout):

```bash
# Windows PowerShell: $env:HOI_DIAG_PARITY_REPO = "D:\path\to\covir-hoi-archive"
HOI_DIAG_PARITY_REPO=/path/to/covir-hoi-archive python -m unittest tests.test_real_data_parity -v
```

See [history_and_validation.md](history_and_validation.md) for what that regression checks and why its
numbers are *diagnostics on consumed train sources*, not a benchmark. Worked examples of the budget and
TF32 analyses: [case_studies/prediction_budget.md](case_studies/prediction_budget.md),
[case_studies/tf32_stability.md](case_studies/tf32_stability.md).
