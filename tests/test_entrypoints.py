"""Protect held-out data isolation and the final experiment's configuration."""
import tempfile
import unittest
from pathlib import Path

import yaml
from scripts.dataset import ROOT, configuration
from scripts.train import training_configuration


class EntrypointTests(unittest.TestCase):
    def test_training_dataset_never_exposes_test_split(self):
        training = configuration('/tmp/example-data')
        testing = configuration('/tmp/example-data', include_test=True)
        self.assertNotIn('test', training)
        self.assertEqual(testing['test'], 'test/images')
        self.assertEqual(training, {k:v for k,v in testing.items() if k != 'test'})

    def test_three_models_share_settings_except_documented_changes(self):
        source = ROOT / 'configs/train.yaml'
        original = yaml.safe_load(source.read_text())
        with tempfile.TemporaryDirectory() as directory:
            configs = [training_configuration(i, source, Path(directory), Path('yolo11n.pt'),
                       Path(directory)/f'model{i}', 'cpu') for i in (1,2,3)]
        for cfg in configs:
            for key in ('epochs','imgsz','batch','optimizer','cos_lr','lrf','seed','warmup_epochs',
                        'weight_decay','mosaic','close_mosaic','fliplr','hsv_h','hsv_s','hsv_v','mixup'):
                self.assertEqual(cfg[key], original[key])
        self.assertEqual([c['lr0'] for c in configs], [.001,.001,.0005])
        self.assertEqual([c['patience'] for c in configs], [20,20,0])
        self.assertEqual(configs[2]['save_period'], 10)


if __name__ == '__main__':
    unittest.main()
