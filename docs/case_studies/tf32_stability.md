# Case study: how sensitive is a HOI detector to the TF32 setting?

*Does enabling cuDNN TF32 change boxes, pairs, actions, error attribution — or latency?*

![Changes between aligned predictions](../../assets/case_studies/tf32_stability/changes.png)

![Error-type transition matrix](../../assets/case_studies/tf32_stability/error_transition_heatmap.png)

## 1. Research question

Modern GPUs run FP32 convolutions and matmuls in a reduced-precision **TF32** mode by default. The original
research archive had produced two artifacts with different settings (one with cuDNN TF32 disabled, one with
the PyTorch default). **If you flip only this switch, what actually changes in a UPT-R50 HOI pipeline:
boxes, pairs, triplets, rankings, error attribution, latency, memory?**

## 2. Experimental setup

- **Model**: official UPT-R50 (HICO-DET) weights, FP32, `eval()`, `inference_mode()`, batch = 1, fixed
  eval transform, same process / threads / GPU (RTX 4060 Laptop 8 GB). No training.
- **Modes**: **A** = `cudnn.allow_tf32=False, matmul.allow_tf32=False` (the cache-extraction configuration);
  **B** = `cudnn.allow_tf32=True, matmul.allow_tf32=False, cudnn.benchmark=False` (PyTorch default).
  Everything else is identical.
- **Sample**: 32 exploratory HICO-DET train images (consumed sources; external to this repository).
  Weights, images and cached outputs are not distributed here.
- **Why not compare arrays position-wise?** Candidate ordering and NMS can move boxes around in the list;
  a positional diff would report huge spurious differences. Instead:
  1. match boxes across modes **one-to-one** with the same class and IoU ≥ 0.5 (greedy by IoU);
  2. canonicalise every predicted triplet as `(image, matched human box, matched object box, verb, object class)`;
  3. align predictions 1:1 by that canonical key (no duplicate keys in either mode, sets identical);
  4. classify both modes with the same `diag_hoi` protocol and compare per aligned prediction.
- **Latency**: 7 alternating repeats × 32 images per mode, warm-up first, `torch.cuda.synchronize()` around
  each forward; report median / IQR (not a FPS benchmark).

## 3. Metrics

box count equality · matched-box IoU distribution · unmatched fractions · pair-set overlap (canonical pairs) ·
triplet-set overlap · Top-1/5/10 consistency after matching · |Δ score| and |Δ logit| on matched items ·
per-prediction error-type transition matrix (7×7, TP included; row/column sums checked against the original
classification counts) · TP prediction set, matched-GT set, missed-GT set · forward / end-to-end latency ·
CUDA peak memory.

## 4. Main findings

**Geometry and sets are stable; rankings are almost identical; a few numerical values differ.**

| quantity | result |
|---|---|
| boxes | 314 vs 314; 314/314 matched one-to-one; matched IoU median 0.99982, min 0.662 |
| pairs | 2,046 vs 2,046; canonical pair sets identical (Jaccard 1.0); matched human-box IoU median 0.99982, object-box median 0.99981 |
| triplets | 18,632 non-null predictions in both modes; canonical triplet sets identical, aligned 1:1 |
| Top-1 / Top-5 / Top-10 | Top-1 identical on **32/32** images; Top-5 mean overlap **1.000**; Top-10 mean overlap **0.997** (one image swaps rank 10) |
| matched logits | \|Δlogit\| median 3.7e-4 (p95 4.5e-3, max 1.84 on one pair); all 117 verbs × 2,046 pairs median 3.9e-4 |
| matched scores | \|Δscore\| median 8.3e-10 (p95 1.6e-6, max 0.0645) — score = sigmoid(logit)·prior; small logit shifts matter only where scores are large |
| per-prediction error type | **21 / 18,632 predictions (0.11%) change type**: both_boxes→human_box 14, object_box→interaction 6, object_box→duplicate 1; 18,611 unchanged |
| error-type totals | A: TP 83, h 3,265, o 3,823, both 8,734, assoc 2,168, inter 548, dup 11 · B: TP 83, h 3,279, o 3,816, both 8,720, assoc 2,168, inter 554, dup 12 |
| TP / FP / FN | **identical** (TP 83, FP 18,549, FN 18); TP prediction keys identical; matched-GT set identical (83 IDs); missed-GT set identical (18 records) — checked separately, missed GT is GT-side and not part of the 7×7 matrix |
| memory | CUDA peak identical in both modes: 548.9 MB allocated / 1.39 GB reserved |
| latency (7×32 samples per mode) | forward median 65.1 ms (A) vs 61.2 ms (B), IQR 60.7–70.2 vs 57.3–68.8; end-to-end median 87.6 vs 84.4 ms, **mean 96.7 vs 97.5 ms** — the difference is small and within noise |

> **An errata worth remembering.** A first draft reported "42 predictions changed type" by summing the
> absolute differences of the per-type counts (`+14, −7, −14, +6, +1`). That sum double-counts every move
> (one source type loses 1, one target type gains 1). The predict-level alignment above gives the true value:
> **21 predictions (0.11%)**. Per-type totals, Top-k overlap and predict-level transitions are three different
> statistics and should never be conflated.

![Top-k consistency and pair-set overlap](../../assets/case_studies/tf32_stability/topk_consistency.png)

![Matched box IoU](../../assets/case_studies/tf32_stability/box_iou.png)

## 5. Technical explanation

- TF32 keeps the FP32 range but rounds the mantissa to 10 bits inside tensor-core convolutions. With only
  cuDNN convolutions affected (matmul TF32 is off in both modes), the backbone features — and therefore box
  coordinates and query features — shift by a small amount; most boxes stay at IoU ≈ 0.9998.
- Only near-decision margins change: one pair moves by 1.84 logits (enough to flip 6 object_box→interaction
  and 1 object_box→duplicate predictions), 14 predictions whose box IoU with a GT node sits close to 0.5
  cross the threshold to become `human_box` instead of `both_boxes`. Everything further from a boundary is
  unaffected; TP membership and the hit GT set never change.
- The score is `sigmoid(logit) × s_h^2.8 × s_o^2.8`; logit differences of 1e-4–1e-3 are invisible after
  sigmoid except where the score itself is large, which is why the score-difference distribution has a tiny
  median and a heavy tail.
- Practical takeaway: **report the TF32 setting when reproducing numerical outputs**. Bitwise equality across
  environments should not be expected, but structure (boxes, pairs, triplets, TP sets) is robust at this scale.

![Latency](../../assets/case_studies/tf32_stability/latency.png)

## 6. Limitations

- 32 exploratory **train** images on one GPU/driver/torch build; the experiment is not a precision benchmark
  of TF32 in general and does not cover training numerics.
- Latency differences are small and noisy (7 alternating repeats); they should not be read as a speed-up claim.
- The analysis uses external assets (weights, images, cached outputs) not included in this repository; the
  TF32 run cannot be reproduced from the public repo alone. The classification and transition accounting are
  done with the public `hoi_diag.taxonomy` protocol.
