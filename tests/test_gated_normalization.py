"""Checks for the optional, per-image filter normalization in Model 3."""
import copy
import tempfile
import unittest
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

from models.gated_yolo import FILTER_NAMES, GatedEnhancement, GatedDetectionTrainer


class NormalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(42)

    def test_shared_rgb_scale_and_gate_placement(self):
        module = GatedEnhancement(enabled_filters=('gamma',), filter_normalization='minmax')
        image = torch.tensor([.2, .4, .6]).view(1, 3, 1, 1).expand(1, 3, 32, 48).clone()
        controls = module.controls(image)
        controls['global_gate'] = torch.ones(1, 1)
        controls['filter_gates'] = torch.ones(1, 5)
        expected = torch.tensor([0., .5, 1.]).view(1, 3, 1, 1).expand_as(image)
        torch.testing.assert_close(module.apply_controls(image, controls), expected)
        # Even identity-valued filter parameters stretch a non-full-range image.
        self.assertGreater((module(image) - image).abs().max().item(), .01)
        controls['global_gate'].fill_(.25)
        controls['filter_gates'].fill_(.4)
        torch.testing.assert_close(module.apply_controls(image, controls), image + .1 * (expected - image))
        controls['global_gate'].zero_()
        torch.testing.assert_close(module.apply_controls(image, controls), image, atol=0, rtol=0)
        controls['global_gate'].fill_(1)
        controls['filter_gates'].zero_()
        torch.testing.assert_close(module.apply_controls(image, controls), image, atol=0, rtol=0)
        disabled = GatedEnhancement(enabled_filters=(), filter_normalization='minmax')
        torch.testing.assert_close(disabled(image), image, atol=0, rtol=0)

    def test_batch_independence(self):
        module = GatedEnhancement(filter_normalization='minmax')
        with torch.no_grad():
            module.head.bias.copy_(torch.linspace(-.7, .8, 14))
        first = .2 + .3 * torch.rand(1, 3, 32, 48)
        other = torch.rand_like(first)
        other[:, :, :8] = 0
        other[:, :, 8:16] = 1
        alone = module(first)
        together = module(torch.cat((first, other)))[0:1]
        torch.testing.assert_close(alone, together, atol=2e-7, rtol=1e-6)

    def test_flat_images_half_precision_and_finite_gradients(self):
        module = GatedEnhancement(filter_normalization='minmax')
        image = torch.tensor([0., .4, 1., .2]).view(4, 1, 1, 1).expand(4, 3, 32, 48).clone()
        image[3, :, :8] += 5e-7
        image.requires_grad_()
        result = module(image)
        torch.testing.assert_close(result, image, atol=2e-7, rtol=1e-6)
        result.square().mean().backward()
        self.assertTrue(torch.isfinite(image.grad).all())
        for parameter in module.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        half = copy.deepcopy(module).half()
        with torch.no_grad():
            half.head.bias.copy_(torch.linspace(-10, 10, 14))
            half_result = half(image.detach().half())
        self.assertEqual(half_result.dtype, torch.float16)
        self.assertTrue(torch.isfinite(half_result).all())
        self.assertGreaterEqual(half_result.min().item(), 0)
        self.assertLessEqual(half_result.max().item(), 1)

    def test_trainer_detection_loss_and_checkpoint(self):
        trainer = object.__new__(GatedDetectionTrainer)
        trainer.args = get_cfg()
        trainer.data = dict(channels=3, nc=10)
        trainer.enabled_filters = FILTER_NAMES
        trainer.gate_init = .5
        trainer.filter_normalization = 'minmax'
        model = trainer.get_model(verbose=False)
        self.assertEqual(model.enhancement.filter_normalization, 'minmax')
        model.args = get_cfg()
        model.train()
        optimizer = trainer.build_optimizer(model, name='AdamW', lr=1e-3, decay=.0005)
        images = .2 + .5 * torch.rand(2, 3, 64, 64)
        batch = dict(img=images, batch_idx=torch.tensor([0., 1.]), cls=torch.tensor([[5.], [1.]]),
                     bboxes=torch.tensor([[.5, .5, .3, .3], [.4, .4, .2, .2]]))
        for step in range(2):
            optimizer.zero_grad()
            loss, _ = model(batch)
            self.assertTrue(torch.isfinite(loss).all())
            loss.sum().backward()
            for parameter in model.enhancement.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(model.enhancement.head.bias.grad.abs().sum().item(), 0)
            self.assertGreater(model.enhancement.gate_head.bias.grad.abs().sum().item(), 0)
            if step:
                self.assertGreater(model.enhancement.features[0].weight.grad.abs().sum().item(), 0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            expected = model(images)[0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'normalized.pt'
            torch.save({'model': copy.deepcopy(model), 'train_args': {'task': 'detect', 'imgsz': 64}}, path)
            loaded = YOLO(str(path)).model.eval()
            self.assertEqual(loaded.enhancement.filter_normalization, 'minmax')
            with torch.no_grad():
                torch.testing.assert_close(loaded(images)[0], expected)

    def test_invalid_mode_and_legacy_object(self):
        with self.assertRaises(ValueError):
            GatedEnhancement(filter_normalization='batch')
        original = GatedEnhancement()
        legacy = copy.deepcopy(original)
        del legacy.filter_normalization
        image = .2 + .3 * torch.rand(1, 3, 32, 48)
        torch.testing.assert_close(legacy(image), original(image), atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
