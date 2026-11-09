"""Make fixed Ultralytics detection splits from YOLO-format images and labels."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random


SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def read_classes(label_path, class_count):
    if not label_path.is_file():
        raise ValueError(f"Missing {label_path}. Use an empty label file for a background image.")

    classes = Counter()
    for line_number, line in enumerate(label_path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            class_id, x, y, width, height = map(float, line.split())
            if not (class_id.is_integer() and 0 <= class_id < class_count):
                raise ValueError
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
                raise ValueError
        except ValueError:
            raise ValueError(f"Invalid YOLO detection label at {label_path}:{line_number}") from None
        classes[int(class_id)] += 1
    return classes


def build_splits(dataset, names, seed, group_by_folder):
    images_dir = dataset / "images"
    groups = defaultdict(list)
    classes_by_image = {}
    label_paths = set()
    for image in sorted(images_dir.rglob("*")):
        if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        relative = image.relative_to(images_dir)
        if group_by_folder and len(relative.parts) < 2:
            raise ValueError(f"Expected a capture folder under images/ for {relative}")
        label = (dataset / "labels" / relative).with_suffix(".txt")
        if label in label_paths:
            raise ValueError(f"Multiple images share the label path {label}")
        label_paths.add(label)
        classes_by_image[image] = read_classes(label, len(names))
        group = relative.parts[0] if group_by_folder else relative
        groups[group].append(image)

    if len(groups) < len(SPLIT_RATIOS):
        raise ValueError("Need at least three independent images or capture groups.")

    shuffled = list(groups.values())
    random.Random(seed).shuffle(shuffled)
    shuffled.sort(key=len, reverse=True)
    targets = {split: len(classes_by_image) * ratio for split, ratio in SPLIT_RATIOS.items()}
    splits = {split: [] for split in SPLIT_RATIOS}
    for index, group in enumerate(shuffled):
        empty = [split for split, members in splits.items() if not members]
        candidates = empty if len(shuffled) - index == len(empty) else splits
        destination = max(candidates, key=lambda split: targets[split] - len(splits[split]))
        splits[destination].extend(group)

    summary = {}
    for split, images in splits.items():
        counts = Counter()
        for image in images:
            counts.update(classes_by_image[image])
        summary[split] = {
            "images": len(images),
            "boxes_per_class": {name: counts[class_id] for class_id, name in enumerate(names)},
        }
    return splits, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Directory containing images/ and labels/")
    parser.add_argument("classes", type=Path, help="Class names, one per line in class-ID order")
    parser.add_argument("--output", type=Path, default=Path("splits/v1"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group-by-folder", action="store_true", help="Keep each top-level capture folder together")
    args = parser.parse_args()

    try:
        dataset = args.dataset.resolve()
        names = [line.strip() for line in args.classes.read_text().splitlines()]
        if not names or not all(names) or len(names) != len(set(names)):
            raise ValueError("Class names must be nonempty and unique, one per line.")
        splits, summary = build_splits(dataset, names, args.seed, args.group_by_folder)
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    yaml_lines = [f"path: {json.dumps(str(output), ensure_ascii=False)}"]
    for split, images in splits.items():
        (output / f"{split}.txt").write_text("".join(f"{image}\n" for image in sorted(images)))
        yaml_lines.append(f"{split}: {split}.txt")
    yaml_lines.append(f"names: {json.dumps(names, ensure_ascii=False)}")
    (output / "data.yaml").write_text("\n".join(yaml_lines) + "\n")

    report = {"seed": args.seed, "group_by_folder": args.group_by_folder, "splits": summary}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    for split, stats in summary.items():
        missing = [name for name, count in stats["boxes_per_class"].items() if count == 0]
        if missing:
            print(f"Check {split}: no labeled boxes for {', '.join(missing)}")
    print(f"Dataset config: {output / 'data.yaml'}")


if __name__ == "__main__":
    main()
