"""Protect native-coordinate captures used for cross-model ground-truth checks."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from ultralytics.models.yolo.detect import DetectionValidator
from utils import PredictionValidator


class PredictionCaptureTests(unittest.TestCase):
    def test_letterbox_coordinates_empty_images_and_original_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            validator = PredictionValidator(save_dir=Path(directory), args={'plots': False})
            validator.device = torch.device('cpu')
            validator.captures = []
            batch = dict(img=torch.zeros(2, 3, 200, 200),
                         batch_idx=torch.tensor([0]), cls=torch.tensor([[1.]]),
                         bboxes=torch.tensor([[.5, .5, .5, .25]]),
                         ori_shape=[(50, 100), (50, 100)],
                         ratio_pad=[((2., 2.), (0., 50.))] * 2,
                         im_file=['first.jpg', 'empty.jpg'])
            preds = [dict(bboxes=torch.tensor([[50., 75., 150., 125.]]),
                          cls=torch.tensor([1.]), conf=torch.tensor([.9])),
                     dict(bboxes=torch.empty(0, 4), cls=torch.empty(0), conf=torch.empty(0))]
            original = preds[0]['bboxes'].clone()
            # The parent owns official detection metrics; capture must only observe them.
            with patch.object(DetectionValidator, 'update_metrics') as official:
                validator.update_metrics(preds, batch)
                official.assert_called_once_with(preds, batch)
            first, empty = validator.captures
            self.assertEqual(first['gt_boxes'], [[25., 12.5, 75., 37.5]])
            self.assertEqual(first['boxes'], first['gt_boxes'])
            self.assertEqual(first['gt_classes'], [1])
            self.assertEqual(first['classes'], [1])
            self.assertEqual(first['shape'], [50, 100])
            self.assertEqual(empty['image'], 'empty.jpg')
            self.assertEqual(empty['gt_boxes'], [])
            self.assertEqual(empty['boxes'], [])
            torch.testing.assert_close(preds[0]['bboxes'], original)


if __name__ == '__main__':
    unittest.main()
