import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from models.gated_yolo import GatedEnhancement
from scripts.model3.localization import evaluate_localization, hungarian_matches, nms
from scripts.model3.monitoring import probe_gates


class MonitoringTests(unittest.TestCase):
    def test_box_metrics_ignore_wrong_labels_but_track_classification(self):
        records = [dict(gt_boxes=[[0, 0, 10, 10]], gt_classes=[1], boxes=[[0, 0, 10, 10]],
                        classes=[5], confidence=[.9])]
        result = evaluate_localization(records, {1: 'bruises', 5: 'laceration'})
        self.assertGreater(result['box_only']['AP75'], .99)
        self.assertEqual(result['fixed_threshold']['recall75'], 1)
        self.assertEqual(result['fixed_threshold']['classification_accuracy_matched50'], 0)

    def test_localization_threshold_and_empty_predictions(self):
        records = [dict(gt_boxes=[[0, 0, 10, 10]], gt_classes=[1], boxes=[[0, 0, 7, 10]],
                        classes=[1], confidence=[.9]),
                   dict(gt_boxes=[[0, 0, 10, 10]], gt_classes=[1], boxes=[], classes=[], confidence=[])]
        result = evaluate_localization(records, {1: 'bruises'})
        self.assertEqual(result['fixed_threshold']['recall50'], .5)
        self.assertEqual(result['fixed_threshold']['recall75'], 0)
        self.assertEqual(result['box_only']['AP75'], 0)
        self.assertAlmostEqual(result['fixed_threshold']['mean_iou_matched50'], .7)

    def test_matching_prioritizes_count_and_nms_removes_cross_class_duplicates(self):
        pairs = hungarian_matches(np.array([[.99, .51], [.51, .49]]), .5)
        self.assertEqual(set(pairs), {(0, 1), (1, 0)})
        np.testing.assert_array_equal(nms([[0, 0, 10, 10], [0, 0, 10, 10]], [.7, .9]), [1])
        records = [dict(gt_boxes=[], gt_classes=[], boxes=[[0, 0, 10, 10]], classes=[1], confidence=[.9])]
        result = evaluate_localization(records, {1: 'bruises'})
        self.assertEqual(result['box_only']['AP50'], 0)
        self.assertIsNone(result['fixed_threshold']['classification_accuracy_matched50'])

    def test_gate_probe_is_repeatable_and_preserves_weights_and_mode(self):
        torch.set_num_threads(2)
        enhancer = GatedEnhancement(filter_normalization='minmax').train()
        before = {k: v.clone() for k, v in enhancer.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'image.png'
            cv2.imwrite(str(path), np.random.default_rng(42).integers(40, 190, (40, 60, 3), dtype=np.uint8))
            probes = [dict(image=str(path), classes=[1, 7])]
            first = probe_gates(enhancer, probes, 64)
            second = probe_gates(enhancer, probes, 64)
        self.assertEqual(first, second)
        self.assertEqual(first['overall']['gates']['global']['mean'], .5)
        self.assertTrue(enhancer.training)
        for k, value in enhancer.state_dict().items():
            torch.testing.assert_close(value, before[k], atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
