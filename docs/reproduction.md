# Reproducing the final comparison

## Required artifacts

This repository provides code, configuration, dataset provenance, and evaluation results.
Image data and model weights are stored separately and are not downloaded by the scripts. A fresh clone alone cannot reproduce the reported scores.

Obtain the frozen `corrected_v2` release and place it under `data/corrected_v2/`, or supply
`--data`. It contains 3,785 training images / 4,481 annotations, 1,130 validation images /
1,460 annotations, and 571 test images / 722 annotations. Class names, split definitions,
checksums, approved correction records, and source grouping are under `dataset/`.

The original export is from
[AI–4 MiliTech on Roboflow Universe](https://universe.roboflow.com/car-damage-assesment-ma6gg/ai-4-militech-n1qi9),
under CC BY 4.0. `build_dataset.py` and the decisions in `reports/` document the
initial cleaning. Subsequent manual annotation and collage corrections are recorded in
`dataset/corrections.json`; running initial cleaning alone does **not** recreate the frozen
release. Historical paths in provenance records describe the original operations.
Known source variants were grouped, but patient identities were unavailable, so grouping
does not establish patient-level independence. Corrections left validation/test unchanged.

Run `python -m models.data_loader` to verify the frozen files. Its checksum manifest SHA-256 is
`2eef0a472fc8ae679b5eb382e01a3afd739d93fb5ecb080a04424863cabbca83`.

Fresh training also needs the original COCO-pretrained `yolo11n.pt` (not a trained project
checkpoint), with SHA-256
`0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`.

## Frozen test checkpoints

The checkpoint selection was frozen before test evaluation. Paths below identify the
original artifacts; download or copy them from project storage and supply their local paths.
The trained checkpoints remain outside Git; this cleanup does not retrieve them from AWS.

| Model | Validation-selected epoch | Original path |
|---|---:|---|
| 1 | 89 | `runs/baseline_corrected_v2/weights/best.pt` |
| 2 | 70 | `runs/model2/weights/best.pt` |
| 3, lr0=0.0005 | 83 | `runs/model3_original_lr0005_100/weights/best.pt` |

Their hashes are recorded in `results/test.json`:

```text
model1 2187515bd7a05ffd148dbe83b46043ddbbc78da5cfc0636ea00e12d6e62d63cc
model2 7af0972383aa3a1b3e8c816500caac7727c09e3358fb463e868a66e5f8d4b0fa
model3 786a34f883aec657b2149d5d23c70d3667babfcaed8c1606a86c95b710814c32
```

Keep the `models.adaptive_yolo` and `models.gated_yolo` modules importable: the saved PyTorch
checkpoints refer to these classes. Do not substitute an experimental LayerNorm, ASFF,
spatial-fusion, or YOLO11s checkpoint for final Model 3.

## Training and evaluation

Use the commands in the root README. The reported AWS environment used PyTorch 2.12.0,
Ultralytics 8.4.208, and an A10G GPU. Install a compatible CUDA PyTorch/torchvision pair for
your environment; local CPU tests are not a claim of numerical equivalence to GPU training.

The root entry points preserve the model implementations and final settings.
Shared hyperparameters are in `experiments/base_model/params.json`; `train.py` applies
the documented model-specific learning rate and patience. Auxiliary gate probes,
box-only diagnostics, and alternate localization checkpoints are omitted.
Training uses only training and validation splits. Model 3 uses the original gated
architecture with per-filter min–max normalization and lr0=0.0005; it does not add LayerNorm.
It completed 100 epochs with a native resume after epoch 93. That resume restored the
checkpoint state available to Ultralytics, including EMA and optimizer/scaler state; it
was not an exact restoration of live weights and all random-number-generator state.
Fresh reproduction therefore is not promised to be bitwise identical. The selected epoch-83
checkpoint predates the interruption.

The three frozen models were evaluated on the same 571 images and annotations using
640-pixel inputs, batch 8, confidence threshold 0.001, NMS IoU 0.7, max_det=300, no test-time
augmentation, and half=False. The evaluation entry point verifies that all compared models
see identical ground truth, records checkpoint hashes, and saves predictions. Validation is
the default; test inference requires `--split test`. Do not tune models or select checkpoints
from test scores.

`results/test.json` contains the final four report metrics and per-class scores.
`results/validation.json` compares original Model 3 with the selected lower-learning-rate
run on validation data. The `model2_*` files preserve
the validation and filter-analysis evidence used in the report; they are not test analyses.

`results/test_three_groups.json` supports the report's three-group AP50 figure.
It rescored saved predictions from the same frozen checkpoints across all 571 test images,
merging cuts and lacerations with within-group NMS at IoU 0.7. These secondary scores
do not replace the ten-class evaluation. The file preserves the scoring method and
checkpoint/prediction hashes; no new inference or test-based selection was performed.

## Report and cleanup

Report source files are kept locally and are not included in the repository.
The final report PDF will be uploaded separately.

Unpublished experimental variants, cloud launch/shutdown scripts, intermediate reports,
and galleries were moved to the local ignored folder
`.local-archive/2026-12-04-repo-cleanup/`. Its inventory records the cleanup. Previously
committed files remain recoverable in Git history. The archive is not part of a GitHub clone.
The report-focused cleanup also preserves the previous code and evidence locally under
`.local-archive/2026-12-04-report-focused-cleanup/`.
The active repository retains the final models, data provenance, useful tests, and evidence.
Data, weights, prediction caches, and logs remain in their existing local/cloud locations.

The portable commands do not provision or stop AWS. Account-specific orchestration is kept
outside the public code; any future cloud run needs its own shutdown and budget controls.
No AWS compute or new held-out test inference is needed to inspect these saved results.
