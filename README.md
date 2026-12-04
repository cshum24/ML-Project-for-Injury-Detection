# Skin injury detection: YOLO11n with optional enhancement

CS230 project comparing three detectors on the same corrected ten-class injury dataset.
**Final model: Model 3 with gated enhancement, learning rate 0.0005, validation-selected epoch 83.**

## Final test results

All checkpoints were selected on validation data before evaluation on **571 test images / 722 annotations**.

| Model | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| 1: YOLO11n baseline | 58.19% | **59.87%** | 56.98% | 34.45% |
| 2: Learned enhancement + YOLO11n | 62.52% | 52.52% | 56.85% | 33.09% |
| **3: Gated enhancement + YOLO11n, lower LR** | **63.29%** | 57.62% | **59.76%** | **34.60%** |

Model 3 improves mAP50 by 2.78 percentage points over Model 1, but mAP50–95 by only
0.15 points, while recall decreases by 2.25 points. This is a metric-dependent improvement,
not evidence of a uniform or statistically established advantage. One seed was used per model.

- [Final report](report/final_report.pdf) · [Editable LaTeX](report/final_report.tex)
- [Test metrics for all ten classes](results/test.json) · [Frozen checkpoint selection](results/checkpoints.json)
- [Architecture](docs/architecture.md) · [Reproduction and data](docs/reproduction.md)

## Models

All three use the same YOLO11n detector architecture and standard detection loss.

1. **Model 1:** prepared RGB image → YOLO11n.
2. **Model 2:** controller CNN → 14 filter controls → white balance → gamma → tone →
   contrast → sharpening → YOLO11n.
3. **Model 3:** the same controller and filters, plus per-filter min–max normalization,
   five filter gates, and a global blend with the original image → YOLO11n.
   Gates are image-wide scalars, not spatial masks. No LayerNorm, ASFF, or YOLO11s is used.

![Final Model 3 architecture](report/figures/model3_architecture.png)

## Repository layout

| Path | Contents |
|---|---|
| `models/` | Model 2 and Model 3 implementations; Model 1 comes from Ultralytics |
| `scripts/train.py` | One training entry point for all three models |
| `scripts/evaluate.py` | Consistent validation/test evaluation with saved predictions |
| `scripts/dataset.py` | Frozen dataset verification and test-isolated training YAML |
| `scripts/model3/` | Gate logging and localization diagnostics used by the final run |
| `scripts/prepare_dataset.py` | Original cleaning tools, with review evidence under `reports/` |
| `configs/` | Shared training settings |
| `dataset/` | Frozen release metadata, class names, and file checksums; no image data |
| `results/` | Final test results and evidence supporting the report |
| `report/` | PDF, editable source, and ready-to-use figures |
| `tests/` | Model, normalization, dataset, and entry-point checks |

Data, pretrained/trained weights, prediction caches, credentials, logs, and temporary files
are excluded from Git. Experimental variants and machine-specific AWS workflows are preserved
in a local ignored archive; they are not dependencies of the final model. See the
[reproduction notes](docs/reproduction.md) for artifact requirements and cleanup details.

## Setup

Use Python 3.11+ and Ultralytics **8.4.208**. Install the PyTorch/torchvision build appropriate
for your machine first; the reported AWS experiments used PyTorch 2.12.0 with an A10G GPU.
The former macOS-specific PyTorch pins have been removed from the shared requirements.

```bash
python -m venv .venv
source .venv/bin/activate
# Install the appropriate PyTorch + torchvision build, then:
python -m pip install -r requirements/train.txt
python -m unittest discover -s tests -v
```

## Train

Obtain the frozen `corrected_v2` dataset and original COCO-pretrained `yolo11n.pt` first.
The raw export alone is not the corrected release. Full artifact requirements and hashes
are in [reproduction notes](docs/reproduction.md).

```bash
python -m scripts.dataset --data data/corrected_v2
python -m scripts.train --model 1 --output runs/model1_new --device 0
python -m scripts.train --model 2 --output runs/model2_new --device 0
python -m scripts.train --model 3 --output runs/model3_new --device 0
```

Every command starts a **fresh** experiment and refuses an existing output directory.
Models 1/2 use lr0=0.001 and patience=20; Model 3 uses lr0=0.0005, patience=0,
min–max normalization, and gates initialized to 0.5. All use a 100-epoch schedule,
640-pixel inputs, batch 8, AdamW, cosine decay, and seed 42. Training YAML excludes test data.
These portable commands retain model math and final training settings; they do not promise
bitwise reproduction of the interrupted/resumed historical run.

## Evaluate saved checkpoints

Validation is the default. Test evaluation must be explicitly requested with `--split test`.
The commands below show the original artifact paths; supply your downloaded paths as needed.

```bash
python -m scripts.evaluate --split test --device 0 --output runs/test_reproduction \
  --model1 runs/baseline_corrected_v2/weights/best.pt \
  --model2 runs/model2/weights/best.pt \
  --model3 runs/model3_original_lr0005_100/weights/best.pt
```

Use `--split val` for development, or pass just one `--modelN` checkpoint.
Outputs include checkpoint SHA-256 hashes, four overall detection metrics, per-class scores,
predictions, and optional-to-interpret localization diagnostics. The original project test
results are already committed; do not use them for further tuning or checkpoint selection.
Keep `models/` importable when loading custom checkpoints.

**These commands do not provision or shut down AWS resources.** The completed project
jobs used separate shutdown wrappers and were verified stopped. Configure a bounded shutdown
workflow before launching a new cloud job; closing a browser does not stop compute.

## Report

```bash
sh report/build.sh
```

The report uses five main-content pages plus references and appendices. Its final results
focus on precision, recall, mAP50, and mAP50–95. Included vector figures allow rebuilding
without downloading the image dataset. The provided source does not run training or evaluation.

## Credits

The dataset is [AI–4 MiliTech / AI First-Aid Guide](https://universe.roboflow.com/car-damage-assesment-ma6gg/ai-4-militech-n1qi9),
released under CC BY 4.0. Source grouping does not establish patient-level independence,
and labels are not clinically verified.

The detector is [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics).
Model 2 is an independent adaptation of [IA-YOLO](https://arxiv.org/abs/2112.08088).
Model 3 draws gating inspiration from [GDIP](https://arxiv.org/abs/2209.14922), but uses
sequential residual filters rather than reproducing its parallel fusion architecture.
The report distinguishes these published ideas from our implementation and integration.
