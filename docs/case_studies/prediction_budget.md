# Case study: how many predictions per image should you keep?

*What does the `hoi-diag budget` sweep tell you about a HOI detector's score distribution?*

![Precision / recall / F1 vs per-image prediction budget](../../assets/case_studies/prediction_budget/precision_recall_curve.png)

## 1. Research question

A HOI model emits a ranked list of `(human box, object box, object category, action)` predictions per image.
Most diagnostics evaluate the *full* list. But practical pipelines often keep only a handful of predictions
per image. **How do precision, recall, F1 and the error-type composition change as the per-image prediction
budget K shrinks — and where does the trade-off sit?**

## 2. Experimental setup

- **Data** (historical analysis): the frozen output cache of the official UPT-R50 model on **512 consumed
  HICO-DET train sources** — 259,829 non-null predictions, 1,376 non-null GT interaction records over 443
  images. These are *consumed training sources* (the upstream model was pretrained on HICO-DET train data);
  they are **not** an independent test set. The cache, images and weights are external assets and are not
  included in this repository.
- **Budget definition**: K = number of **non-null predicted HOI triplets kept per image** after sorting by
  descending score (ties keep the input order); `ALL` keeps everything. K only controls how many output
  predictions are retained — it says nothing about inference cost or speed.
- **Per budget**: the full `diag_hoi` classification is re-run from scratch on the truncated set
  (sorting, matching, error assignment — labels are never sliced from the full run), for
  K = 1..30, 50, 100, ALL. Keeping a prefix of the score-ordered predictions preserves the full run's
  labels for the retained rows (verified: 0 mismatches), and K = 100 reproduces the archived per-image
  top-100 slice exactly.
- **Uncertainty**: image-level paired bootstrap over the 512 images (one image = one content group),
  B = 1000, seed 20261228; 2.5/97.5 percentiles; the same resamples are reused across budgets.
- **Reproduce with your own predictions**: `hoi-diag budget --gt ... --pred ... --taxonomy ... --output out/
  --budgets 1,2,3,5,10,20,50,100,ALL --bootstrap 1000 --seed 0`. The synthetic demo in this repository
  (`hoi-diag demo`) can be run through the same command; the historical numbers below need the external cache.

## 3. Metrics and denominators

| metric | definition |
|---|---|
| micro precision | `TP / kept` (kept = retained non-null predictions) |
| micro recall | `TP / non-null GT records` (1,376) |
| micro F1 | `2·TP / (2·TP + FP + FN)`, `FP = kept − TP`, `FN = missed GT` |
| TP retention | `TP(K) / TP(ALL)` |
| compression ratio | `kept(K) / kept(ALL)` |
| error shares | each of the 7 prediction-level types divided by `kept` (or by `FP` for the FP composition) |

TP/FP/FN come from the `diag_hoi` hard-prediction taxonomy — counting diagnostics, **not** detection mAP.

## 4. Main findings

[All 33 budgets and paired intervals (CSV)](budget_metrics.csv) · Recomputed in v0.1.1.
Each draw uses its own GT total for recall and its own count of images with GT for image coverage.
Repeated images count repeatedly. Undefined draws are excluded per metric. Paired deltas are
bootstrap means of K minus ALL on identical draws, with percentile intervals.

| K | kept | TP | precision [95% CI] | recall [95% CI] | F1 [95% CI] | TP retention | kept / ALL |
|---:|---:|---:|---|---|---|---:|---:|
| 1 | 512 | 291 | 0.568 [0.525, 0.613] | 0.212 [0.195, 0.228] | 0.308 [0.280, 0.338] | 26.3% | 0.20% |
| 2 | 1,024 | 491 | 0.480 [0.444, 0.515] | 0.357 [0.321, 0.394] | 0.409 [0.377, 0.442] | 44.4% | 0.39% |
| **3** | 1,536 | 617 | 0.402 [0.372, 0.431] | 0.448 [0.405, 0.494] | **0.424 [0.395, 0.454]** | 55.8% | 0.59% |
| 4 | 2,048 | 699 | 0.341 [0.315, 0.366] | 0.508 [0.462, 0.557] | 0.408 [0.382, 0.434] | 63.2% | 0.79% |
| 5 | 2,560 | 754 | 0.295 [0.272, 0.318] | 0.548 [0.501, 0.597] | 0.383 [0.359, 0.407] | 68.2% | 0.99% |
| 10 | 5,120 | 939 | 0.183 [0.168, 0.200] | 0.682 [0.635, 0.728] | 0.289 [0.269, 0.309] | 84.9% | 1.97% |
| 20 | 10,232 | 1,027 | 0.100 [0.091, 0.109] | 0.746 [0.701, 0.788] | 0.177 [0.162, 0.191] | 92.9% | 3.94% |
| 50 | 25,529 | 1,085 | 0.043 [0.039, 0.047] | 0.789 [0.749, 0.825] | 0.081 [0.074, 0.088] | 98.1% | 9.83% |
| 100 | 50,121 | 1,102 | 0.022 [0.020, 0.024] | 0.801 [0.763, 0.836] | 0.043 [0.039, 0.047] | 99.6% | 19.29% |
| ALL | 259,829 | 1,106 | 0.0043 [0.004, 0.005] | 0.804 [0.766, 0.838] | 0.0085 [0.007, 0.010] | 100% | 100% |

- **Micro F1 peaks at K = 3** (0.424, 95% CI [0.395, 0.454]); top-5 budgets: K=3 (0.424), K=2 (0.409),
  K=4 (0.408), K=5 (0.383), K=6 (0.366). A coarse grid that only tried K=1/5/10 would have stopped at K=5.
- **TP retention thresholds**: 50% of all TP need K=3, 80% need K=8, 90% need K=14, 95% need K=28 and 99% need
  K=100. At K=3 the output keeps **0.59% of the predictions (≈169× compression) and 55.8% of the TPs**.
- **Precision falls ~1/K**: at K=1, 56.8% of the images' single most confident prediction is a TP; by K=10 it is
  18.3%, and in the untruncated list 0.43%.

![Small-budget F1 profile](../../assets/case_studies/prediction_budget/f1_small_budget_zoom.png)

**Error-type composition shifts with the budget** (share of kept predictions):

| K | TP | human_box | object_box | both_boxes | association | interaction | duplicate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 56.8% | 5.3% | 14.3% | 16.6% | 0.8% | 6.3% | 0.0% |
| 3 | 40.2% | 7.0% | 16.1% | 17.4% | 1.1% | 17.8% | 0.5% |
| 5 | 29.5% | 8.5% | 19.1% | 18.0% | 1.2% | 23.3% | 0.6% |
| 20 | 10.0% | 17.0% | 24.9% | 21.8% | 3.1% | 22.2% | 1.0% |
| ALL | 0.43% | 17.1% | 18.8% | 53.1% | 8.0% | 2.5% | 0.09% |

At very small budgets the confident **interaction / box** errors dominate; as the budget grows, box-level errors
(`object_box`, `human_box`, `both_boxes`) take over and `both_boxes` reaches 53% of the full list. The FP-only
composition tells the same story from the false-positive side:

![FP composition by budget](../../assets/case_studies/prediction_budget/fp_composition_by_budget.png)

![Error composition by budget](../../assets/case_studies/prediction_budget/error_composition_by_budget.png)

![TP retention vs output size](../../assets/case_studies/prediction_budget/tp_retention_by_budget.png)

## 5. Technical interpretation

- The model's score ranking is **front-loaded**: a small prefix carries most of the correct interactions
  (55.8% of TP in the first 3 predictions per image), while the remaining ~99.4% of the output is dominated by
  low-score box-level failures. Precision decays roughly as TP(K)/K because TPs accumulate slowly once the
  confident head of the list is exhausted.
- With T true positives, G ground-truth records and N predictions, F1 = 2T/(G+N).
  For fixed G and ΔN > 0, cross multiplication shows F1 increases exactly when
  **ΔT/ΔN > T/(G+N) = F1/2**. Equality leaves F1 unchanged. From K=2 to 3,
  126/512 ≈ 0.246 exceeds 0.205. From 3 to 4, 82/512 ≈ 0.160 falls below 0.212.
  These local comparisons explain the neighboring steps. The full sweep establishes the observed maximum.
- **This is a description of this score distribution and this TP definition, not a deployment setting.**
  The budget maximising F1 depends on calibration, the number of GT interactions per image and the
  per-class AP/ranking requirements of an actual application; K also does not accelerate model inference
  (it only trims the output list).

## 6. Limitations

- 512 consumed HICO-DET **train** sources, UPT pretrained on HICO-DET train data — no independent
  generalization claim; bootstrap intervals are conditional on these images.
- TP/FP/FN are hard-prediction counts from the `diag_hoi` taxonomy (one TP per GT record), not detection mAP;
  no per-class AP or duplicate-assignment nuance is evaluated here.
- The historical analysis uses external assets (prediction cache, GT, taxonomy) that are **not** part of
  this repository and cannot be reproduced from the public repo alone. The public `hoi-diag budget` command
  and the synthetic demo are fully reproducible.
