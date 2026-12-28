# History and validation

## Where this tool comes from

`hoi-diag` extracts the diagnostic assets of a frozen 16-phase HOI research archive (CoViR-HOI). That
archive ended with the formal conclusion **`DIAGNOSIS_COMPLETE_NO_NOVELTY`**: no novel HOI method gain was
established; what survived as reusable were the evaluation/diagnosis components. This public package:

- **re-implements from scratch** the Diag-HOI-style 7-way error taxonomy from its publicly documented
  definitions (no Diag-HOI source code was copied — the upstream repository has no license);
- adapts the *discipline* of the archive's multi-label metrics (explicit masks, fixed macro denominators,
  undefined classes reported instead of zeroed);
- keeps the named protocols separate (`diag_hoi`, `geometric_coverage`, `conditional_action_ranking`,
  `conditional_action_multilabel`);
- ships **no data, images, weights, prediction caches or third-party code**.

## Validation layers

1. **Synthetic unit tests (public):** 77 tests cover schema validation, IoU boundaries (including exact 0.5
   and 1-pixel boxes), all seven error types, multi-label GT, duplicate no-fallback, tie-breaking, cross-role
   person nodes, the GT-context switch, null handling, coverage/ranking, multi-label metrics (cross-checked
   against scikit-learn when installed), the CLI (`demo`, `diagnose`, `report`), self-contained HTML output
   and degenerate inputs.
2. **Clean-room cross-check (recovery phase):** an independent re-implementation of the taxonomy (no author
   code, continuous half-open IoU, written from the protocol text) agrees with the archived Phase-16
   counters on **117/117 checks** and passes 16 structural/conservation checks on the 512-source cache
   (345,490 IoU comparisons between the historical inclusive convention and the continuous one: zero
   threshold flips).
3. **Real-data parity through this package (guarded test):** `tests/test_real_data_parity.py` builds the
   dataset from the frozen Phase-15 NPZ cache via `hoi_diag.adapters.covir_phase15_dataset`, runs the public
   pipeline and asserts the archived Phase-16 numbers below. A fuller local parity run additionally compares
   per-image counts for all 512 sources (512/512 rows identical) and writes a local HTML report.

## Reproduced numbers (512 consumed train sources)

| quantity | value |
|---|---:|
| sources / GT records (non-null + null) | 512 / 1753 (1376 + 377) |
| pair records in the cache | 29,383 |
| legal output sites incl. null | 289,212 |
| classified non-null predictions | 259,829 |
| TP / human_box / object_box / both_boxes | 1,106 / 44,373 / 48,917 / 137,976 |
| association / interaction / duplicate | 20,685 / 6,537 / 235 |
| missed GT | 270 |
| GT coverage: human / object / pair geometry / pair+category | 1272 / 1239 / 1147 / 1108 (of 1376) |
| conditional Top-1 / Top-3 / Top-5 (legal) | 596 / 1031 / 1097 (of 1108) |
| raw all-action Top-1 | 469 (of 1108) |
| null action above GT action | 10 |

These are **counting diagnostics on consumed HICO train sources** (`HICO_train2015_*`). The upstream
UPT-R50 weights were pretrained on HICO-DET train data that overlaps these sources and earlier project
stages exposed 137 official test sources; the numbers are a regression anchor, **not** an independent
evaluation, a detection mAP or a generalization claim.

## Known, documented differences vs the historical implementation

| aspect | historical Diag-HOI adaptation | this package |
|---|---|---|
| IoU | inclusive endpoints (`x2-1, y2-1`), 1-pixel overlaps short-circuit to 0 | continuous half-open IoU everywhere (0 threshold flips on the archive; differs only on degenerate 1-pixel boxes) |
| null handling | null-verb predictions excluded from the primary taxonomy; null GT rows excluded from GT rows; boxes of null records can optionally act as nodes | identical, exposed as `null_action` + `--gt-context {nonnull,all}` |
| order | score-descending, stable; exact candidate = max min-IoU, ties earliest GT; duplicate never falls back | identical, documented in `docs/protocols.md` |
| node categories | human nodes tagged with category 0 (person), object nodes by predicted class; cross-role matches allowed through person | identical, generalised to `human_category` |
| ranking ties | vector index order (117 verbs) | taxonomy action-list order |

## Internal experiments (not part of the public package)

Two further analyses were run during engineering on the same local archive and are kept in the private
working area (not shipped):

- **Candidate-budget sensitivity** (now also available in the public package as `hoi-diag budget`;
  the historical run used per-image Top-K of non-null triplet predictions, K = 1..30, 50, 100, ALL,
  re-running the full classification on each truncated set): micro precision falls from 0.568 (K=1) to 0.004
  (ALL) while recall rises from 0.212 to 0.804; **micro F1 peaks at K=3 (0.424, 95% bootstrap CI [0.395, 0.454])**;
  K=3 retains 55.8% of all TP with 0.59% of the predictions, 80% TP retention needs K=8 and 90% needs K=14.
  At K=100 the counts reproduce the archived per-image top-100 slice exactly. Image-level paired bootstrap
  (B=1000) intervals are reported with the experiment; a coarse-grid scan (step to 5) first suggested K=5.
  See `docs/case_studies/prediction_budget.md` for the details and a public synthetic counterpart.
- **TF32 stability** (32 exploratory images, cuDNN TF32 on vs off, everything else fixed): all 314 boxes
  match one-to-one (median IoU 0.9998), pair sets and triplet sets are identical after box matching, top-1
  predictions agree on 32/32 images, matched logits differ by a median of 3.7e-4 (max 1.84 on one pair),
  21/18,632 predictions (0.11%) change error type (the absolute count-difference sum 42 double-counts each transition); TP predictions, matched-GT set, missed-GT set and TP/FP/FN totals are identical, peak memory is identical.
