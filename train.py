"""Train one of the final three architectures from pretrained YOLO11n weights."""
import argparse
import math
import json
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics.models.yolo.detect import DetectionTrainer

from models.adaptive_yolo import AdaptiveDetectionTrainer
from models.gated_yolo import FILTER_NAMES, GatedDetectionTrainer
from models.data_loader import DEFAULT_DATA, ROOT, configuration, verify
from utils import append_json, write_json


class FinalGatedTrainer(GatedDetectionTrainer):
    """Record per-class validation AP and stop on nonfinite training results."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_callback('on_model_save', self.log_epoch)

    def log_epoch(self, trainer):
        metrics = self.validator.metrics
        append_json(self.save_dir / 'per_class_ap.jsonl', dict(epoch=self.epoch + 1,
            classes=[dict(name=self.model.names[int(c)], AP50=float(a[0]), AP75=float(a[5]),
                          AP50_95=float(a.mean()))
                     for c, a in zip(metrics.box.ap_class_index, metrics.box.all_ap)]))

    def _handle_nan_recovery(self, epoch):
        if self.loss is not None and not torch.isfinite(self.loss).all():
            raise FloatingPointError(f'Nonfinite loss at epoch {epoch + 1}')
        if self.fitness is not None and not math.isfinite(self.fitness):
            raise FloatingPointError(f'Nonfinite fitness at epoch {epoch + 1}')
        return False


def training_configuration(model, config_path, weights, output, device):
    cfg = json.loads(Path(config_path).read_text())
    cfg.update(model=str(weights), data=str(output / 'train_val.yaml'),
               project=str(output.parent), name=output.name, exist_ok=True, device=device)
    cfg.update(lr0=.0005 if model == 3 else .001,
               patience=0 if model == 3 else 20)
    if model == 3:
        cfg['save_period'] = 10
    return cfg


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--model', type=int, choices=(1, 2, 3), required=True)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--weights', type=Path, default=ROOT / 'yolo11n.pt')
    parser.add_argument('--config', type=Path, default=ROOT / 'experiments/base_model/params.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='0')
    args = parser.parse_args()
    assert ultralytics.__version__ == '8.4.208'
    verify(args.data)
    if not args.weights.is_file():
        raise FileNotFoundError('Supply the original pretrained yolo11n.pt using --weights.')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'train_val.yaml').write_text(yaml.safe_dump(configuration(args.data), sort_keys=False))
    cfg = training_configuration(args.model, args.config, args.weights.resolve(), output, args.device)
    write_json(output / 'experiment.json', dict(model=args.model, configuration=cfg,
        initialization='Fresh enhancement, original COCO-pretrained YOLO11n', test_evaluated=False))
    if args.model == 1:
        trainer = DetectionTrainer(overrides=cfg)
    elif args.model == 2:
        trainer = AdaptiveDetectionTrainer(overrides=cfg)
    else:
        trainer = FinalGatedTrainer(overrides=cfg, enabled_filters=FILTER_NAMES,
                                   gate_init=.5, filter_normalization='minmax')
    trainer.train()


if __name__ == '__main__':
    main()
