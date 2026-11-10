# YOLO injury-detection baseline

Baseline: Ultralytics YOLO11n on the AI–4 MiliTech dataset. Training uses all
10 annotated classes, with per-class results reported for `abrasions`, `bruises`,
and `laceration` alongside overall mAP50–95.

## Project layout

```text
configs/        Training configuration
scripts/        Dataset preparation and annotation matching
tests/          Preparation and review validation tests
requirements/   Pinned data-preparation dependencies
data/raw/       Original dataset, unchanged contents
data/clean/     Final cleaned dataset and audit artifacts
reports/        Saved review decisions and verification
runs/           Training outputs (created when training starts)
```

Run the commands below from the project root.

## Current dataset

- `data/raw/`: unchanged raw export (6,798 images).
- `data/clean/`: cleaned YOLO detection dataset (5,484 images).
- Splits: 3,783 training / 1,130 validation / 571 test.
- Annotation conflicts resolved: 453 by similarity, 325 by assistant visual
  selection, and 96 by user selection. No conflicting alternatives remain pending.
- 157 suspected binary-mask files remain excluded; 192 empty-label images remain.

`configs/v1.yaml` points to the final dataset. No training has started.

Preparation converts polygons to enclosing boxes, clips image boundaries, removes
exact duplicates, and chooses existing annotation alternatives. Related sources
stay in one split using byte/pixel hashes, normalized filenames, and conservative
perceptual matching. Checks found no overlap under those grouping rules; this does
not establish patient-level separation or perfect annotation quality.

The final dataset contains its audit, full source manifest, grouping evidence,
raw checksums, and applied decisions. `reports/` preserves the review inputs and
verification report. Older dataset copies and the completed review UI were removed.

## Reproduce the cleaned dataset

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/data.txt
python -m scripts.prepare_dataset \
  --output data/clean_rebuilt \
  --auto-iou 0.7 \
  --visual-review reports/visual_review/decisions.json \
  --human-review reports/human_review/decisions.json \
  --review-manifest reports/human_review/source_manifest.json
python -m unittest discover
```

The output must be a new directory. The preserved review manifest binds the human
export to its original image and annotation alternatives. Preparation validates
those inputs, rebuilds grouped splits with seed 42, and verifies raw files remain
unchanged. The human importer accepts existing-alternative selections only.

## Smoke test and training

```sh
source .venv/bin/activate
python -m pip install ultralytics
mkdir -p runs
python -m pip freeze > runs/environment.txt
yolo detect train cfg=configs/v1.yaml epochs=1 fraction=0.1 close_mosaic=0 name=v1-smoke
```

Check that data loading succeeds, losses are finite, validation completes, and
training batch previews have sensible boxes. Then run the full baseline:

```sh
yolo detect train cfg=configs/v1.yaml
```

The config uses pretrained YOLO11n, 640-pixel inputs, batch 8, up to 100 epochs,
and patience 20. Use `batch=4` if memory is insufficient. Select models and tune
only on validation data. Preserve these splits across subsequent model versions.

## Final evaluation

Once the training recipe is locked, evaluate on the held-out test set:

```sh
yolo detect val model=runs/v1/weights/best.pt data=data/clean/data.yaml split=test imgsz=640 batch=8 workers=0 project=runs name=v1-test plots=True
```

Record overall and priority-class AP50–95, mAP50, and inference timing with device
and batch size. Keep the training configuration, environment, results, and weights.
