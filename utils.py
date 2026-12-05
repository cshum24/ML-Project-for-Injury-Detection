"""JSON output and native-coordinate prediction capture for evaluation."""
import json
from pathlib import Path

import numpy as np
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import ops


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


class PredictionValidator(DetectionValidator):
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
