import copy
import tempfile
import unittest
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import ModelEMA

from models.adaptive_yolo import AdaptiveEnhancement
from models.gated_yolo import FILTER_NAMES, GatedEnhancement, GatedDetectionModel, GatedDetectionTrainer


class GatedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(42)

    def nonidentity_controls(self, module, image):
        with torch.no_grad():
            module.head.bias.copy_(torch.linspace(-0.7, 0.8, 14))
        return module.controls(image)

    def test_identity_gate_endpoints_and_model2_equivalence(self):
        module = GatedEnhancement()
        image = torch.rand(2, 3, 64, 96)
        image[0, :, :8] = 0
        image[1, :, :8] = 1
        torch.testing.assert_close(module(image), image, atol=2e-7, rtol=1e-6)
        controls = self.nonidentity_controls(module, image)
        controls['global_gate'] = torch.ones(2, 1)
        controls['filter_gates'] = torch.ones(2, 5)
        full = module.apply_controls(image, controls)
        self.assertGreater((full - image).abs().mean().item(), 0.01)
        torch.testing.assert_close(full, AdaptiveEnhancement().apply_controls(image, controls), atol=2e-7, rtol=1e-6)

        # Bypass one image while fully enhancing the other: gates are not batch-wide.
        controls['global_gate'] = torch.tensor([[0.], [1.]])
        mixed = module.apply_controls(image, controls)
        torch.testing.assert_close(mixed[0], image[0], atol=0, rtol=0)
        torch.testing.assert_close(mixed[1], full[1])
        controls['global_gate'].fill_(0.25)
        torch.testing.assert_close(module.apply_controls(image, controls), image + .25 * (full - image))
        controls['global_gate'].fill_(1)
        controls['filter_gates'].zero_()
        torch.testing.assert_close(module.apply_controls(image, controls), image, atol=0, rtol=0)

    def test_individual_filter_selection_and_disabled_filters(self):
        module = GatedEnhancement()
        image = torch.rand(2, 3, 32, 64)
        controls = self.nonidentity_controls(module, image)
        controls['global_gate'] = torch.ones(2, 1)
        for i, name in enumerate(FILTER_NAMES):
            controls['filter_gates'] = torch.zeros(2, 5)
            controls['filter_gates'][:, i] = 1
            # Independent reference: neutralize the other Model 2 controls.
            neutral = {
                'white_balance': torch.ones(2, 3), 'gamma': torch.ones(2, 1),
                'tone_slopes': torch.ones(2, 8), 'contrast': torch.zeros(2, 1), 'sharpen': torch.zeros(2, 1),
            }
            key = 'tone_slopes' if name == 'tone' else name
            neutral[key] = controls[key]
            torch.testing.assert_close(module.apply_controls(image, controls),
                                       AdaptiveEnhancement().apply_controls(image, neutral), atol=2e-7, rtol=1e-6)
        no_sharpen = GatedEnhancement(enabled_filters=FILTER_NAMES[:-1])
        self.assertTrue((no_sharpen.controls(image)['filter_gates'][:, -1] == 0).all())
        # Even an explicit gate override cannot activate a disabled filter.
        controls['filter_gates'] = torch.zeros(2, 5)
        controls['filter_gates'][:, -1] = 1
        torch.testing.assert_close(no_sharpen.apply_controls(image, controls), image, atol=0, rtol=0)
        torch.testing.assert_close(GatedEnhancement(enabled_filters=())(image), image, atol=0, rtol=0)

    def test_extremes_bounds_half_and_invalid_configuration(self):
        module = GatedEnhancement()
        image = torch.rand(2, 3, 32, 64)
        image[0, :, :8] = 0
        image[1, :, :8] = 1
        for value in (-100., 100.):
            with torch.no_grad():
                module.head.bias.fill_(value)
                module.gate_head.bias.fill_(value)
                for variant, input_image in ((module, image), (copy.deepcopy(module).half(), image.half())):
                    result = variant(input_image)
                    self.assertTrue(torch.isfinite(result).all())
                    self.assertGreaterEqual(result.min().item(), 0)
                    self.assertLessEqual(result.max().item(), 1)
                    self.assertEqual(result.dtype, input_image.dtype)
        for value in (0, 1, -1, float('nan')):
            with self.assertRaises(ValueError):
                GatedEnhancement(gate_init=value)
        for names in (('bogus',), ('gamma', 'gamma')):
            with self.assertRaises(ValueError):
                GatedEnhancement(enabled_filters=names)

    def test_detection_gradients_optimizer_and_ema(self):
        # Exercise the trainer's real model factory and optimizer, without a dataset run.
        trainer = object.__new__(GatedDetectionTrainer)
        trainer.args = get_cfg()
        trainer.data = dict(channels=3, nc=10)
        trainer.enabled_filters = FILTER_NAMES
        trainer.gate_init = .5
        model = trainer.get_model(verbose=False)
        model.args = get_cfg()
        model.train()
        optimizer = trainer.build_optimizer(model, name='AdamW', lr=1e-3, decay=.0005)
        optimized = {id(p) for group in optimizer.param_groups for p in group['params']}
        for p in model.enhancement.gate_head.parameters():
            self.assertIn(id(p), optimized)
        ema = ModelEMA(model)
        batch = dict(img=torch.rand(2, 3, 64, 64), batch_idx=torch.tensor([0., 1.]),
                     cls=torch.tensor([[5.], [1.]]), bboxes=torch.tensor([[.5, .5, .3, .3], [.4, .4, .2, .2]]))
        initial_gates = model.enhancement.controls(batch['img'])['filter_gates'].detach().clone()
        for step in range(3):
            optimizer.zero_grad()
            loss, _ = model(batch)
            self.assertTrue(torch.isfinite(loss).all())
            loss.sum().backward()
            for parameter in model.enhancement.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
            grad = model.enhancement.head.bias.grad
            for section in (slice(0, 3), slice(3, 4), slice(4, 12), slice(12, 13), slice(13, 14)):
                self.assertGreater(grad[section].abs().sum().item(), 0)
            if step:
                self.assertTrue((model.enhancement.gate_head.bias.grad.abs() > 0).all())
                self.assertGreater(model.enhancement.features[0].weight.grad.abs().sum().item(), 0)
            optimizer.step()
            ema.update(model)
        learned = model.enhancement.controls(batch['img'])['filter_gates']
        self.assertFalse(torch.equal(learned, initial_gates))
        self.assertFalse(torch.equal(learned[0], learned[1]))
        self.assertFalse(torch.equal(ema.ema.enhancement.gate_head.weight,
                                    torch.zeros_like(ema.ema.enhancement.gate_head.weight)))

    def test_detector_initial_identity_and_checkpoint_roundtrip(self):
        base = DetectionModel('yolo11n.yaml', nc=10, verbose=False).eval()
        gated = GatedDetectionModel(nc=10, verbose=False, enabled_filters=FILTER_NAMES[:-1], gate_init=.3).eval()
        gated.load(base, verbose=False)
        image = torch.rand(1, 3, 64, 96)
        with torch.no_grad():
            torch.testing.assert_close(gated(image)[0], base(image)[0], atol=2e-5, rtol=1e-5)
            gated.enhancement.head.bias.copy_(torch.linspace(-.7, .8, 14))
            gated.enhancement.gate_head.bias.copy_(torch.linspace(-1, 1, 6))
            expected = gated(image)[0]
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'model.pt'
            torch.save({'model': copy.deepcopy(gated), 'train_args': {'task': 'detect', 'imgsz': 64}}, checkpoint)
            loaded = YOLO(str(checkpoint)).model.eval()
            self.assertIsInstance(loaded, GatedDetectionModel)
            self.assertEqual(loaded.enhancement.enabled_filters, FILTER_NAMES[:-1])
            self.assertEqual(loaded.enhancement.gate_init, .3)
            with torch.no_grad():
                torch.testing.assert_close(loaded(image)[0], expected)
                torch.testing.assert_close(loaded.enhancement.controls(image)['filter_gates'],
                                           gated.enhancement.controls(image)['filter_gates'])


if __name__ == '__main__':
    unittest.main()
