import copy
import tempfile
import unittest
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel

from models.adaptive_yolo import AdaptiveEnhancement, AdaptiveDetectionModel


class AdaptiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_identity_and_extreme_controls(self):
        module = AdaptiveEnhancement()
        image = torch.rand(2, 3, 64, 96)
        image[0, :, :8] = 0
        image[1, :, :8] = 1
        torch.testing.assert_close(module(image), image, atol=2e-7, rtol=1e-6)
        for value in (-100., 100.):
            with torch.no_grad():
                module.head.bias.fill_(value)
            output = module(image)
            self.assertTrue(torch.isfinite(output).all())
            self.assertGreaterEqual(output.min().item(), 0)
            self.assertLessEqual(output.max().item(), 1)
            self.assertEqual(output.shape, image.shape)

    def test_detection_loss_reaches_predictor(self):
        model = AdaptiveDetectionModel(nc=10, verbose=False)
        model.args = get_cfg()
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        batch = dict(img=torch.rand(2, 3, 64, 64), batch_idx=torch.tensor([0., 1.]),
                     cls=torch.tensor([[5.], [1.]]), bboxes=torch.tensor([[.5, .5, .3, .3], [.4, .4, .2, .2]]))
        for step in range(2):
            optimizer.zero_grad()
            loss, _ = model(batch)
            loss.sum().backward()
            grad = model.enhancement.head.bias.grad
            self.assertTrue(torch.isfinite(loss).all())
            self.assertTrue(torch.isfinite(grad).all())
            for section in (slice(0, 3), slice(3, 4), slice(4, 12), slice(12, 13), slice(13, 14)):
                self.assertGreater(grad[section].abs().sum().item(), 0)
            if step:
                self.assertGreater(model.enhancement.features[0].weight.grad.abs().sum().item(), 0)
            optimizer.step()

    def test_detector_identity_and_checkpoint_roundtrip(self):
        base = DetectionModel('yolo11n.yaml', nc=10, verbose=False).eval()
        adaptive = AdaptiveDetectionModel(nc=10, verbose=False).eval()
        adaptive.load(base, verbose=False)
        image = torch.rand(1, 3, 64, 96)
        with torch.no_grad():
            torch.testing.assert_close(adaptive(image)[0], base(image)[0], atol=2e-5, rtol=1e-5)
            adaptive.enhancement.head.bias.fill_(.2)
            expected = adaptive(image)[0]
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'model.pt'
            torch.save({'model': copy.deepcopy(adaptive), 'train_args': {'task': 'detect', 'imgsz': 64}}, checkpoint)
            loaded = YOLO(str(checkpoint)).model.eval()
            self.assertIsInstance(loaded, AdaptiveDetectionModel)
            with torch.no_grad():
                torch.testing.assert_close(loaded(image)[0], expected)
                # The half-precision path is used by validation/EMA checkpoints.
                half = copy.deepcopy(loaded).half()
                enhanced = half.enhancement(image.half())
                self.assertEqual(enhanced.dtype, torch.float16)
                self.assertTrue(torch.isfinite(enhanced).all())


if __name__ == '__main__':
    unittest.main()
