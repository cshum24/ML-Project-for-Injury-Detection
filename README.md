# YOLO injury-detection baseline

Baseline: Ultralytics YOLO11n on the AI–4 MiliTech dataset. Training uses all
10 annotated classes, with per-class results reported for `abrasions`, `bruises`,
and `laceration` alongside overall mAP50–95.

## Project layout

```text
configs/        Training configuration
scripts/        Dataset preparation and annotation matching
tests/          Preparation and review validation tests
requirements/   Pinned preparation and training dependencies
data/raw/       Original dataset, unchanged contents
data/clean/     Final cleaned dataset and audit artifacts
reports/        Saved review decisions and verification
runs/           Active baseline checkpoints, metrics, and logs
```

Run the commands below from the project root.

## Current dataset

- `data/raw/`: unchanged raw export (6,798 images).
- `data/clean/`: cleaned YOLO detection dataset (5,484 images).
- Splits: 3,783 training / 1,130 validation / 571 test.
- Annotation conflicts resolved: 453 by similarity, 325 by assistant visual
  selection, and 96 by user selection. No conflicting alternatives remain pending.
- 157 suspected binary-mask files remain excluded; 192 empty-label images remain.

`configs/v1.yaml` points to the final dataset. The one-epoch smoke test passed. The full baseline was launched on 2026-11-10;
see `runs/v1/results.csv` and `runs/v1/training.log` for its progress.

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
python -m pip install -r requirements/train.txt
mkdir -p runs
python -m pip freeze > runs/environment.txt
yolo detect train cfg=configs/v1.yaml project="$PWD/runs" epochs=1 fraction=0.1 close_mosaic=0 name=v1-smoke
```

Check that data loading succeeds, losses are finite, validation completes, and
training batch previews have sensible boxes. Then run the full baseline:

```sh
yolo detect train cfg=configs/v1.yaml project="$PWD/runs"
```

The config uses pretrained YOLO11n, 640-pixel inputs, batch 8, up to 100 epochs,
and patience 20. Use `batch=4` if memory is insufficient. Select models and tune
only on validation data. Preserve these splits across subsequent model versions.

## Final evaluation

Once the training recipe is locked, evaluate on the held-out test set:

```sh
yolo detect val model=runs/v1/weights/best.pt data=data/clean/data.yaml split=test imgsz=640 batch=8 workers=0 project="$PWD/runs" name=v1-test plots=True
```

Record overall and priority-class AP50–95, mAP50, and inference timing with device
and batch size. Keep the training configuration, environment, results, and weights.

Smoke test passed on 2026-11-10 using Apple M5 MPS. Its metrics and checks are
preserved in `reports/smoke_test.json`; disposable smoke checkpoints, plots, and
logs were removed after the full baseline started. The baseline environment is
recorded in `runs/v1/environment.txt`.

The installed Ultralytics version nests relative project paths under its runs
directory; the commands above use an absolute project path to keep runs directly
under `runs/`.

## File guide

| File or folder | Purpose |
|---|---|
| `configs/v1.yaml` | Baseline hyperparameters, pretrained model, and dataset path. |
| `scripts/prepare_dataset.py` | Converts annotations, applies saved decisions, groups related images, rebuilds splits, and checks raw integrity. Run as `python -m scripts.prepare_dataset`. |
| `scripts/annotation_similarity.py` | Matches boxes by class and overlap to resolve sufficiently similar annotation sets. |
| `scripts/__init__.py` | Makes the scripts importable as a Python package. |
| `tests/test_prepare_dataset.py` | Checks annotation parsing, clipping, and source grouping. |
| `tests/test_annotation_similarity.py` | Checks matching and automatic selection of similar boxes. |
| `tests/test_visual_review.py` | Checks assistant decisions against original annotations. |
| `tests/test_human_review.py` | Checks human export identity, selected variants, and changed-source rejection. |
| `tests/__init__.py` | Allows test discovery from the project root. |
| `requirements/data.txt` | Pinned Pillow and YAML dependencies for preparation. |
| `requirements/train.txt` | Adds pinned YOLO, PyTorch, and torchvision versions. |
| `reports/visual_review/decisions.json` | The 325 assistant selections and the cases handed to the user. |
| `reports/human_review/decisions.json` | The user's original 96 selections. |
| `reports/human_review/source_manifest.json` | Original review manifest required to validate the user's export; keep this even though it is relatively large. |
| `reports/human_review/verification.json` | Checks and counts after applying all decisions. |
| `reports/smoke_test.json` | Completed smoke-test summary. |
| `reports/baseline_training.json` | Baseline launch record; not a live status monitor. |
| `data/raw/` | Untouched original images, annotations, and export metadata. |
| `data/clean/` | Final images/labels in `train`, `val`, and `test`; `data.yaml` defines the classes and split paths. |
| `data/clean/manifest.json` | Per-source provenance, retained/excluded status, selected boxes, and assigned split. |
| Other JSON/CSV files in `data/clean/` | Preparation audit, raw checksums, grouping evidence, applied decisions, and excluded-image queue. |
| `runs/v1/args.yaml` | Actual settings used by the active run, including command-line overrides. |
| `runs/v1/results.csv` | Training losses and validation metrics, appended after each epoch. |
| `runs/v1/weights/best.pt` | Best validation checkpoint so far. |
| `runs/v1/weights/last.pt` | Latest checkpoint, including state needed to resume while training is active. |
| Images in `runs/v1/` | Label/batch previews and evaluation plots produced by YOLO. |
| `runs/v1/training.log` | Live console output, progress, and warnings. |
| `runs/v1/environment.txt` | Exact installed package versions at launch. |
| `yolo11n.pt` | Downloaded pretrained starting weights; separate from trained checkpoints. |
| `.venv/` | Local Python environment used by the running training job. |
| `runs/.ultralytics/`, `runs/.matplotlib/` | Runtime settings and font cache used by training. |
| `.git/`, `.gitignore`, `.gitattributes` | Version history, local-artifact exclusions, and text line-ending rules. |

To watch the active run without stopping it:

```sh
tail -f runs/v1/training.log
```

Ctrl+C stops this log viewer only. Avoid changing data, dependencies, or run
outputs while training is active. Large data, weights, environments, and run
outputs are local files excluded from Git; code, configs, and review records are
kept in the repository for version control.


## Training log and scheduled pause

All available console logs and historical pause metadata are consolidated in
`runs/v1/training.log`; subsequent output appends there. Terminal-only output
from epochs 51–66 was never recorded and cannot be recovered, but its epoch
metrics remain in `runs/v1/results.csv`.

An epoch-90 pause is scheduled. The watcher verifies the completed checkpoint,
saves `runs/v1/weights/resume.pt` with optimizer state, updates the metadata, and
stops training. Older numbered resume checkpoints are removed only after that
verified replacement exists. `best.pt` and `last.pt` remain available.

After the watcher confirms the pause, resume with:

```sh
source .venv/bin/activate
set -o pipefail
YOLO_CONFIG_DIR=runs/.ultralytics MPLCONFIGDIR=runs/.matplotlib yolo detect train model=runs/v1/weights/resume.pt resume=True device=mps 2>&1 | python -u -m scripts.filter_training_log | tee -a runs/v1/training.log
```

To view live batch progress separately:

```sh
.venv/bin/python -m scripts.watch_training
```

Ctrl+C stops only the viewer. The progress file holds one latest row, not history.
The consolidated log keeps epoch summaries and diagnostics. Metrics, arguments,
environment, and model checkpoints stay in their machine-readable formats under
`runs/v1/` so training remains resumable.


Baseline training completed all 100 epochs. Best validation mAP50–95 occurred at
epoch 93 (36.51%; mAP50 60.69%). Final models are in `runs/v1/weights/`.
`best.pt` and `last.pt` are optimizer-stripped final models; `resume.pt` retains
the earlier epoch-90 training state. See `reports/baseline_training.json` and
`reports/baseline_metrics.csv` for the completion record. The test set has not
been evaluated.


## Validation error analysis

Validation-only evaluation of `best.pt` is complete. See
[the analysis report](reports/validation_analysis/report.md) and
[the annotated example gallery](reports/validation_analysis/gallery.html).
The report covers abrasions, bruises and lacerations, confidence thresholds,
class confusion, box overlap and size effects. Test was not evaluated.
Full predictions and official plots stay under `runs/v1/validation_analysis/`;
summary metrics and selected examples are under `reports/validation_analysis/`.
