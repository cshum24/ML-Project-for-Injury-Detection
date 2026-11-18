# Validation error analysis — best.pt

Evaluated 2026-11-10. The main weakness is laceration recall, with class confusion and low confidence both contributing. Abrasions also struggle when boxes occupy a smaller part of the image. Bruises are detected well at IoU 0.50, but precise box coverage remains weaker.

## Scope and safeguards

- Evaluated `runs/v1/weights/best.pt` on all 1,130 validation images (1,460 annotated objects), across all 10 classes.
- Test was excluded from the evaluation YAML and never passed to the model. SHA-256 checks confirmed all 1,142 test image/label files unchanged. `best.pt` also remained unchanged. Raw data and annotations were not edited.
- MPS inference, image size 640, batch 8, confidence floor 0.001, NMS IoU 0.70, maximum 300 detections/image. Full settings, model hash, official metrics and curves are in `summary.json`.
- New overall mAP50: **60.68%**; mAP50–95: **36.45%**. This is close to the saved training validation result (60.69% / 36.51%); this report uses the new inference results consistently. Small numerical differences near thresholds are possible on MPS; their exact cause was not isolated.

## Priority-class results

AP is computed over a confidence sweep by Ultralytics. The precision/recall and counts below instead use a fixed confidence threshold of **0.25**, with correct class and **IoU ≥ 0.50** required for a true positive. Consequently these precision/recall values need not equal Ultralytics' summary at its selected operating point.

| Class | Val images / objects | AP50 | AP75 | AP50–95 | Precision @ .25 | Recall @ .25 | TP / FP / FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Abrasions | 66 / 82 | 78.49% | 60.43% | 49.90% | 73.26% | 76.83% | 63 / 23 / 19 |
| Bruises | 102 / 130 | 89.27% | 52.74% | 50.18% | 83.72% | 83.08% | 108 / 21 / 22 |
| Laceration | 25 / 26 | 56.13% | 16.95% | 26.43% | 57.14% | 30.77% | 8 / 6 / 18 |

![AP and precision–recall](accuracy.png)

Laceration validation images represent only **13 preparation groups**, compared with 43 abrasion and 55 bruise groups. These are related-image groups, not verified patients. A single laceration object changes recall by 3.85 percentage points. Avoid treating small metric changes as strong evidence of improvement.

## What failed

| Ground-truth class | Wrong class, IoU ≥ .50 | Correct class, IoU .10–.50 | Other unmatched annotations | Total FN |
|---|---:|---:|---:|---:|
| Abrasions | 8 | 1 | 10 | 19 |
| Bruises | 4 | 3 | 15 | 22 |
| Laceration | 6 | 0 | 12 | 18 |

- **Lacerations:** four classified as cuts and two as abrasions. Twelve remaining annotations have no qualifying residual match at confidence .25. Some still have predictions with the wrong class and poor overlap; “unmatched” does not necessarily mean the model produced no box. No residual same-class localization failures at .25 does not mean localization is solved: only 4/8 correct detections have IoU ≥ .75, and AP75 is only 16.95%.
- **Abrasions:** five classified as cuts, two as burns, one as bruises. Of 23 false positives, 13 are matched class confusions, one localization failure, one duplicate, and eight other unmatched predictions.
- **Bruises:** three classified as burns and one as abrasions. Of 21 false positives, 15 are unmatched predictions, three localization failures, two duplicates and one matched class confusion. Some unmatched predictions may reflect incomplete or ambiguous labels; they are not automatically background hallucinations.

The residual error categories are exclusive, assigned after same-class true-positive matching: wrong-class IoU ≥ .50 first, then same-class IoU .10–.50, then unmatched. Residual assignments use highest overlap first. This is an explanatory accounting scheme, not a causal attribution or TIDE implementation. One prediction cannot explain multiple annotated objects. Localization errors contribute one FN and one FP.

![Confusion counts](confusion.png)

## Confidence thresholds

| Class | Threshold | TP | FP | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Laceration | .25 | 8 | 6 | 30.77% | 57.14% |
| Laceration | .15 | 13 | 9 | 50.00% | 59.09% |
| Laceration | .05 | 18 | 24 | 69.23% | 42.86% |
| Bruises | .25 | 108 | 21 | 83.08% | 83.72% |
| Bruises | .30 | 108 | 18 | 83.08% | 85.71% |
| Abrasions | .25 | 63 | 23 | 76.83% | 73.26% |
| Abrasions | .30 | 62 | 20 | 75.61% | 75.61% |

Laceration .15 is a useful candidate operating threshold to investigate: it recovers five objects with three additional false positives on this validation set. It does not change the trained weights or improve AP. These are validation-selected observations, not guaranteed improvements on new data or a finalized deployment threshold. No threshold configuration was changed.

![Threshold tradeoffs](thresholds.png)

## Size and box accuracy

Size here is annotation box area as a fraction of native image area, not COCO's pixel-size bins. Recall uses confidence .25 / IoU .50.

| Class | Area 1–6.25% of image | Area ≥6.25% of image | Median IoU among TP | TP also reaching IoU .75 |
|---|---:|---:|---:|---:|
| Abrasions | 10/25 (40.0%) | 53/57 (93.0%) | .846 | 53/63 |
| Bruises | 38/51 (74.5%) | 70/78 (89.7%) | .803 | 75/108 |
| Laceration | 0/3 | 8/23 (34.8%) | .745 | 4/8 |

There is only one object below 1% area among these classes, a missed bruise. Small-object conclusions for lacerations are weak because there are only three medium-size examples. Abrasions show a substantial observed size gap; this association may also reflect source, appearance, or label differences, not size alone. TP-only IoUs omit all missed objects.

## Visual review

[Open the 14-example gallery](gallery.html). Each pair shows original annotations on the left and predictions at .25 on the right. Examples were selected for error variety and high-confidence failures, with distinct preparation groups; they are not a representative random sample. “Success” means a correct detection is present, not that the entire image is error-free.

| Gallery case | Observation |
|---|---|
| 1 — abrasion confusion | One annotated region is labeled bruises by the model; another annotated region has no displayed prediction. |
| 2 — abrasion localization | Prediction tightly encloses the central red region; annotation extends much farther over surrounding marks. This is a box-extent disagreement worth reviewing against a consistent annotation policy. |
| 3 — abrasion miss | Nested abrasion/bruise annotations overlap one predicted abrasion. Residual matching assigns that prediction to the bruise confusion, leaving the abrasion unmatched. Illustrates how combined errors depend on matching rules. |
| 4 — abrasion false positive | Annotation says burns while the model says abrasions over a similar region. An image alone cannot establish which clinical class is correct. |
| 5 — abrasion correct detection | A close abrasion box is present, with an additional overlapping cuts prediction. |
| 6 — bruise confusion | Several annotated fingertip regions are missed or predicted as burns. |
| 7 — bruise localization | Annotation groups two discolored patches into one region; predictions split them into separate boxes. Instance-granularity policy matters. |
| 8 — bruise miss | A large, dark, textured wrist region has no prediction at .25. This is not solely a small-box problem. |
| 9 — bruise false positive | Image is annotated with normal boxes; model places two overlapping bruise boxes around a darker region. Flag for label-definition review without assuming the model is right. |
| 10 — bruise correct detection | Prediction and annotation closely align on a large discolored region. |
| 11 — laceration confusion | Model says cuts with approximately .78 confidence over the annotated laceration. Location is close; class distinction is the issue. |
| 12 — laceration miss | A sutured hand region is annotated laceration. The model predicts a much broader burns box; class and box coverage both differ. |
| 13 — laceration false positive | A burns annotation overlaps competing laceration and abrasion predictions. Labels may overlap visually in the gallery; inspect the prediction text below the image for exact classes/scores. |
| 14 — laceration correct detection | A laceration is correctly detected at approximately .43 confidence with similar box coverage. |

## Recommended next experiments

1. **Address laceration class definitions and training coverage first.** Existing retained training annotations contain 88 laceration objects across 83 images / 42 preparation groups, versus 284 abrasion and 436 bruise objects. Review the training examples for cuts/laceration/abrasion distinctions and write a consistent class and box policy. Keep current results as the frozen baseline; do not automatically relabel validation examples to agree with predictions. More independent laceration training examples would be more informative than more variants of the same sources.
2. **Separate threshold selection from training improvements.** Compare candidate per-class thresholds on validation, with explicit recall/precision goals. Laceration .15 merits investigation, but 26 objects are too few to claim stability. Use group-level resampling or a separate development split if estimating uncertainty after tuning.
3. **Run one controlled resolution experiment**, such as 640 versus 960 with otherwise fixed settings, to test the observed abrasion size gap and box precision. Record memory/runtime and both AP50 and AP50–95. Improvement is a hypothesis, not established by this analysis.
4. **Treat extra regularization as a separate, lower-priority experiment.** These errors do not establish that overfitting is their main cause. If testing weight decay or augmentation, change one factor at a time and compare priority-class AP/recall as well as aggregate AP. Do not infer causality from the training/validation loss gap alone.
5. **Keep the test split sealed** until the training recipe and operating thresholds are fixed. No test evaluation or new training was started here.

## Saved outputs and reproducibility

- `summary.json`: official metrics, fixed-threshold counts, size strata, threshold sweep, hash and integrity checks.
- `accuracy.png`, `thresholds.png`, `confusion.png`: analysis figures.
- `gallery.html`, `examples.json`, `examples/`: selected annotated validation examples and their error metadata.
- `runs/v1/validation_analysis/`: full prediction capture, per-image error details, validation-only YAML and official plots (local, Git-ignored).
- `runs/v1/validation-analysis.log`: inference console log.
- `scripts/collect_validation_predictions.py`: validation-only inference and integrity verification.
- `scripts/validation_error_analysis.py`: deterministic offline counts, charts and gallery generation.
- `tests/test_validation_error_analysis.py`: duplicate, boundary-IoU, class-confusion, threshold, empty-image and one-to-one matching checks.

Rebuild diagnostics from saved predictions without inference:

```sh
MPLCONFIGDIR=runs/.matplotlib .venv/bin/python -m scripts.validation_error_analysis
```

The report's visual observations and recommendations are manually authored; regenerating diagnostics does not overwrite this report. No code or annotation change was made to the training pipeline.
