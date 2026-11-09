# V1 · YOLO detection baseline

V1 trains on original RGB images. The example uses Ultralytics YOLO11n and
assumes bounding boxes are already in YOLO detection format.

## 1. Prepare the AI – 4 MiliTech dataset

Roboflow Universe lists **6,798 images across 10 detection categories**.
Our primary classes are `abrasions`, `bruises`, and `laceration` (the
dataset uses the singular label). V1 trains on all 10 annotated classes.
Report AP50–95 for each of the three primary classes alongside overall
mAP50–95. [AI – 4 MiliTech on Roboflow Universe][6]

Export the chosen dataset version in an Ultralytics YOLO detection format
and extract it under `dataset/`. A typical split export looks like this.

```text
dataset/
  data.yaml
  train/
    images/example.jpg
    labels/example.txt
  valid/
    images/example.jpg
    labels/example.txt
  test/
    images/example.jpg
    labels/example.txt
```

Use the export's `data.yaml` as the source of truth for class IDs and
split paths. Keep the exported train, validation (dev), and test partitions
if all three are present. Verify that each priority class has labeled boxes
in all three splits, and record the export version and actual split sizes.
Use the same export and partitions for V1, V2, and V3.

If your export is unsplit, arrange the original images and their matching
YOLO labels under `dataset/images/` and `dataset/labels/`. Create
`dataset/classes.txt` with the export's class names in class-ID order,
one name per line, then run:

```sh
python3 split_dataset.py dataset dataset/classes.txt
```

Add `--group-by-folder` if each top-level image folder represents a
known source group, such as multiple images of the same case. The script
targets 80% train, 10% dev, and 10% test. Check actual counts and class
coverage in `splits/v1/summary.json`. With this fallback, use
`data=splits/v1/data.yaml` in the training and evaluation commands below.

## 2. Install and smoke-test

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ultralytics
mkdir -p runs
python -m pip freeze > runs/environment.txt
yolo detect train cfg=v1.yaml epochs=1 fraction=0.1 close_mosaic=0 name=v1-smoke
```

For a very small dataset, drop `fraction=0.1` so the smoke run uses all
training images. Inspect the run's training batch previews for misplaced boxes,
incorrect class names, and unreasonable augmentation. Confirm that losses are
finite and the dev pass runs. The commands use the export's `dataset/data.yaml` by default.

## 3. Train and select on dev

```sh
yolo detect train cfg=v1.yaml
```

The config starts from pretrained YOLO11n weights, uses 640-pixel inputs and a
batch of 8, and runs for up to 100 epochs with patience 20. AdamW starts at
0.001 with a three-epoch warm-up, cosine decay, and weight decay of 0.0005.
If the batch runs out of memory, rerun with `batch=4`. Add `device=0` for the
first CUDA GPU or `device=mps` to try Apple Silicon GPU training.

Mosaic runs with probability 0.5 and is disabled for the final 10 scheduled
epochs. Horizontal flips run with probability 0.5. Set `fliplr=0.0` if left
and right have different label meanings. HSV jitter is set to zero so the
initial comparison with the color-correction models uses the same
photometric settings.

If tuning, start with a small learning-rate comparison on dev
(`lr0=0.0003`, `0.001`, and `0.003`). Keep the split, seed, augmentations,
and training budget fixed. Compare overall dev mAP50–95 and the training curves, and review dev
AP50–95 for each priority class.
If dev mAP stalls while training loss keeps falling, compare the selected
learning rate with weight decay of `0.001`. Use a distinct run name for
each trial. Keep the winning run's `args.yaml`, `results.csv`, and
`weights/best.pt` for the later versions.

## 4. Evaluate once the recipe is locked

```sh
yolo detect val model=runs/v1/weights/best.pt data=dataset/data.yaml split=test imgsz=640 batch=8 workers=0 project=runs name=v1-test plots=True
```

Substitute the selected run's checkpoint if you tuned. Record test mAP50–95,
mAP50, AP50–95 for abrasions, bruises, and laceration, and the device and
batch size used for timing. Save the
test plots and a few representative detections for comparison with V2 and V3.
Use dev metrics for subsequent model decisions and preserve the test split
for the final comparison.

[6]: https://universe.roboflow.com/car-damage-assesment-ma6gg/ai-4-militech-n1qi9
