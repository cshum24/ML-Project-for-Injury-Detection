"""Evaluate saved checkpoints identically; never train or select checkpoints on test data."""
import argparse
import gc
import hashlib
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics import YOLO

from models.adaptive_yolo import AdaptiveDetectionModel
from models.gated_yolo import GatedDetectionModel
from scripts.dataset import DEFAULT_DATA, configuration, verify
from scripts.model3.monitoring import LocalizationValidator, write_json


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--model1', type=Path)
    parser.add_argument('--model2', type=Path)
    parser.add_argument('--model3', type=Path)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='0')
    args = parser.parse_args()
    checkpoints = {k: getattr(args, k) for k in ('model1', 'model2', 'model3') if getattr(args, k)}
    if not checkpoints:
        parser.error('Supply at least one checkpoint using --model1, --model2, or --model3.')
    assert ultralytics.__version__ == '8.4.208'
    release = verify(args.data)
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    runtime = output / 'dataset.yaml'
    runtime.write_text(yaml.safe_dump(configuration(args.data, include_test=args.split == 'test')))
    frozen = {k: dict(checkpoint=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
              for k, p in checkpoints.items()}
    settings = dict(split=args.split, imgsz=640, batch=8, workers=0, device=args.device,
                    conf=.001, iou=.7, max_det=300, augment=False, half=False, plots=False)
    write_json(output / 'manifest.json', dict(models=frozen, settings=settings,
        dataset_checksums_sha256=release['checksums_sha256'], no_test_tuning=True))
    image_paths = {str(p.resolve()) for p in (args.data / args.split / 'images').iterdir() if p.is_file()}
    results, expected_truth = {}, None
    for name, info in frozen.items():
        folder = output / name
        folder.mkdir()
        model = YOLO(info['checkpoint'])
        if name == 'model1':
            assert not hasattr(model.model, 'enhancement')
        elif name == 'model2':
            assert type(model.model) is AdaptiveDetectionModel
        else:
            assert type(model.model) is GatedDetectionModel
            assert model.model.enhancement.filter_normalization == 'minmax'
            assert not hasattr(model.model.enhancement, 'controller_norm')
        assert model.model.yaml['scale'] == 'n'
        captures = []
        class Capture(LocalizationValidator):
            def get_stats(self):
                stats = super().get_stats()
                captures.append(self)
                return stats
        metrics = model.val(validator=Capture, data=str(runtime), project=str(folder),
                            name='official', exist_ok=False, **settings)
        validator = captures[-1]
        records = validator.captures
        assert len(records) == len(image_paths)
        assert {str(Path(r['image']).resolve()) for r in records} == image_paths
        truth = [(r['image'], r['gt_boxes'], r['gt_classes']) for r in sorted(records, key=lambda r:r['image'])]
        if expected_truth is None:
            expected_truth = truth
        else:
            assert truth == expected_truth
        result = dict(**info, split=args.split, images=len(records), overall=metrics.results_dict,
                      per_class=metrics.summary(), localization=validator.localization)
        write_json(folder / 'predictions.json', records)
        write_json(folder / 'metrics.json', result)
        results[name] = result
        del model, metrics, validator, captures, records
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_json(output / 'comparison.json', dict(status='complete', split=args.split, models=results,
        test_evaluated=args.split == 'test', no_test_tuning=True))


if __name__ == '__main__':
    main()
