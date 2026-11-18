"""Evaluate best.pt on validation only and retain native-coordinate predictions."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils import ops

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'runs/v1/validation_analysis'


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    raise TypeError(type(value).__name__)


class CaptureValidator(DetectionValidator):
    captures = []

    def update_metrics(self, preds, batch):
        for si, pred in enumerate(preds):
            b = self._prepare_batch(si, batch)
            path = Path(b['im_file']).resolve()
            assert path.parent == ROOT/'data/clean/val/images', path
            native = self.scale_preds(pred, b)
            gt = ops.scale_boxes(b['imgsz'], b['bboxes'].clone(), b['ori_shape'], ratio_pad=b['ratio_pad'])
            self.captures.append(dict(image=str(path.relative_to(ROOT)), shape=list(b['ori_shape']),
                gt_boxes=gt.cpu().tolist(), gt_classes=b['cls'].int().cpu().tolist(),
                boxes=native['bboxes'].cpu().tolist(), classes=native['cls'].int().cpu().tolist(),
                confidence=native['conf'].cpu().tolist()))
        super().update_metrics(preds, batch)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model_path = ROOT/'runs/v1/weights/best.pt'
    # Hash test artifacts for integrity only; never load them into the model.
    test = ROOT/'data/clean/test'
    before = {str(p.relative_to(test)): checksum(p) for p in test.rglob('*') if p.is_file()}
    model_hash = checksum(model_path)
    config = yaml.safe_load((ROOT/'data/clean/data.yaml').read_text())
    # Deliberately omit test from the evaluation configuration.
    config.pop('test', None)
    config['path'] = str(ROOT/'data/clean')
    (OUT/'validation_only.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    model = YOLO(str(model_path))
    metrics = model.val(validator=CaptureValidator, data=str(OUT/'validation_only.yaml'),
        split='val', imgsz=640, batch=8, device='mps', workers=0, conf=.001,
        iou=.7, max_det=300, plots=True, project=str(OUT), name='official', exist_ok=False,
        verbose=True)
    captures = CaptureValidator.captures
    assert len(captures) == 1130
    assert {Path(c['image']).name for c in captures} == {p.name for p in (ROOT/'data/clean/val/images').iterdir() if p.is_file()}
    after = {str(p.relative_to(test)): checksum(p) for p in test.rglob('*') if p.is_file()}
    assert before == after and model_hash == checksum(model_path)
    (OUT/'predictions.json').write_text(json.dumps(captures))
    output = dict(summary=metrics.summary(), overall=metrics.results_dict,
        curves=metrics.curves_results, class_indices=metrics.ap_class_index,
        names=model.names, model_sha256=model_hash, validation_images=len(captures),
        inference_confidence_floor=.001, nms_iou=.7, max_det=300,
        test_files_verified_unchanged=len(before),test_used_for_inference=False,
        torch=torch.__version__)
    (OUT/'metrics.json').write_text(json.dumps(output,default=encode,indent=2)+'\n')
    print('Validation-only capture saved:', OUT, flush=True)

if __name__ == '__main__': main()
