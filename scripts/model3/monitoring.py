"""Validation localization metrics and deterministic, unaugmented gate probes."""
from copy import copy
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import ops

from models.gated_yolo import FILTER_NAMES, GatedDetectionTrainer
from scripts.model3.localization import evaluate_localization


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    def native(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f'Cannot serialize {type(value).__name__}')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=native) + '\n')
    temporary.replace(path)


def append_json(path, value):
    with Path(path).open('a') as file:
        file.write(json.dumps(value, allow_nan=False) + '\n')
        file.flush()


class LocalizationValidator(DetectionValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        self.captures = []

    def update_metrics(self, preds, batch):
        for i, pred in enumerate(preds):
            b = self._prepare_batch(i, batch)
            native = self.scale_preds(pred, b)
            gt = ops.scale_boxes(b['imgsz'], b['bboxes'].clone(), b['ori_shape'], ratio_pad=b['ratio_pad'])
            self.captures.append(dict(image=str(b['im_file']), shape=list(b['ori_shape']),
                gt_boxes=gt.cpu().tolist(), gt_classes=b['cls'].int().cpu().tolist(),
                boxes=native['bboxes'].cpu().tolist(), classes=native['cls'].int().cpu().tolist(),
                confidence=native['conf'].cpu().tolist()))
        super().update_metrics(preds, batch)

    def get_stats(self):
        stats = super().get_stats()
        self.localization = evaluate_localization(self.captures, self.names)
        stats.update({f'box_only/{k}': v for k, v in self.localization['box_only'].items()})
        stats.update({f'localization/{k}': self.localization['fixed_threshold'][k] for k in ('recall50', 'recall75')})
        return stats


def select_probes(labels, per_class=8):
    selected = {}
    classes = sorted({int(c) for label in labels for c in label['cls'].reshape(-1)})
    for c in classes:
        candidates = sorted((label for label in labels if c in label['cls']), key=lambda x: x['im_file'])
        for label in candidates[:per_class]:
            selected[label['im_file']] = sorted({int(v) for v in label['cls'].reshape(-1)})
    return [dict(image=p, classes=cs) for p, cs in sorted(selected.items())]


@torch.inference_mode()
def probe_gates(enhancer, probes, imgsz):
    records = []
    device = next(enhancer.parameters()).device
    was_training = enhancer.training
    enhancer.eval()
    try:
        for probe in probes:
            bgr = cv2.imread(probe['image'])
            if bgr is None:
                raise FileNotFoundError(probe['image'])
            padded = LetterBox(new_shape=(imgsz, imgsz), auto=False)(image=bgr)
            image = torch.from_numpy(np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))).to(device).float()[None] / 255
            controls = enhancer.controls(image)
            output = enhancer.apply_controls(image, controls)
            if not torch.isfinite(output).all() or not all(torch.isfinite(v).all() for v in controls.values()):
                raise RuntimeError('Non-finite gate probe')
            records.append(probe | dict(controls={k: v[0].float().cpu().tolist() for k, v in controls.items()},
                mean_absolute_pixel_change=float((output - image).abs().mean()),
                max_absolute_pixel_change=float((output - image).abs().max()),
                output_fraction_at_bounds=float(((output <= 0) | (output >= 1)).float().mean())))
    finally:
        enhancer.train(was_training)

    def summary(rows):
        values = np.asarray([r['controls']['global_gate'] + r['controls']['filter_gates'] for r in rows])
        return dict(images=len(rows), gates={name: dict(mean=float(values[:, i].mean()), std=float(values[:, i].std()),
            min=float(values[:, i].min()), max=float(values[:, i].max()),
            fraction_below_005=float((values[:, i] < .05).mean()), fraction_above_095=float((values[:, i] > .95).mean()))
            for i, name in enumerate(('global',) + FILTER_NAMES)},
            mean_absolute_pixel_change=float(np.mean([r['mean_absolute_pixel_change'] for r in rows])))

    return dict(overall=summary(records), per_class={str(c): summary([r for r in records if c in r['classes']])
                for c in sorted({c for r in records for c in r['classes']})}, images=records)


class MonitoredTrainer(GatedDetectionTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.best_localization = -1.0
        self.add_callback('on_train_start', self.start_monitoring)
        self.add_callback('on_model_save', self.log_epoch)

    def get_validator(self):
        return LocalizationValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)

    def optimizer_step(self):
        self.run_callbacks('on_before_optimizer_step')
        super().optimizer_step()

    def start_monitoring(self, trainer):
        self.gate_probes = select_probes(self.test_loader.dataset.labels)
        write_json(self.save_dir / 'gate_probe_manifest.json', dict(probes=self.gate_probes, imgsz=self.args.imgsz,
            preprocessing='RGB / 255, square letterbox; fixed validation images, no augmentation',
            notes='Class-balanced probe panel, not a prevalence-weighted population estimate. Gates are not causal importance scores.'))
        self.log_gates(0)
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)

    def log_gates(self, epoch):
        append_json(self.save_dir / 'gates.jsonl', dict(epoch=epoch, weights='EMA',
            **probe_gates(self.ema.ema.enhancement, self.gate_probes, self.args.imgsz)))

    def log_epoch(self, trainer):
        epoch = self.epoch + 1
        self.log_gates(epoch)
        result = self.validator.localization
        append_json(self.save_dir / 'localization.jsonl', dict(epoch=epoch, **result))
        score = result['box_only']['AP50_95']
        if score > self.best_localization:
            self.best_localization = score
            target = self.wdir / 'best_localization.pt'
            temporary = target.with_suffix('.tmp')
            shutil.copyfile(self.last, temporary)
            temporary.replace(target)
            write_json(self.save_dir / 'best_localization.json', dict(epoch=epoch, metric='box_only/AP50_95', score=score,
                checkpoint=str(target), early_stopping='unchanged: class-aware mAP50-95'))
        if self.device.type == 'cuda':
            write_json(self.save_dir / 'gpu_memory.json', dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device), batch=self.args.batch, imgsz=self.args.imgsz,
                amp=bool(self.amp), gpu=torch.cuda.get_device_name(self.device)))
