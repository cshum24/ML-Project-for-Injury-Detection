import copy
import hashlib
import json
import unittest
from scripts.prepare_dataset import reviewed_selections


class VisualReviewTests(unittest.TestCase):
    def setUp(self):
        self.rows = [[0, .5, .5, .2, .2]]
        self.records = [dict(pixel_sha256='pixel', source='a.jpg', sha256='bytes',
                             rows=self.rows, suspected_binary_mask=False),
                        dict(pixel_sha256='pixel', source='b.jpg', sha256='other',
                             rows=[[0, .5, .5, .4, .4]], suspected_binary_mask=False)]
        self.review = dict(schema_version=1, reviewer='assistant_visual_review', decisions={
            'pixel': dict(action='select', selected_source='a.jpg', source_sha256='bytes',
                          rows=self.rows, notes='Fits the visible wound.',
                          variant_id=hashlib.sha256(json.dumps(self.rows).encode()).hexdigest()[:16])})

    def test_selects_existing_alternative(self):
        self.assertEqual(reviewed_selections(self.records, self.review), {'pixel': 0})

    def test_rejects_changed_image_annotation_and_variant(self):
        for field, value in [('source_sha256', 'changed'), ('rows', []), ('variant_id', 'wrong'),
                             ('selected_source', '../elsewhere.jpg'), ('action', 'custom')]:
            review = copy.deepcopy(self.review)
            review['decisions']['pixel'][field] = value
            with self.assertRaises(ValueError):
                reviewed_selections(self.records, review)

    def test_rejects_unknown_masks_and_class_conflicts(self):
        for field, value in [('pixel_sha256', 'different'), ('suspected_binary_mask', True),
                             ('rows', [[1, .5, .5, .2, .2]])]:
            records = copy.deepcopy(self.records)
            for record in records if field != 'rows' else records[1:]:
                record[field] = value
            with self.assertRaises(ValueError):
                reviewed_selections(records, self.review)

    def test_pending_remains_unselected(self):
        review = dict(schema_version=1, reviewer='assistant_visual_review', decisions={},
                      pending={'pixel': {'notes': 'Unclear boundary.'}})
        self.assertEqual(reviewed_selections(self.records, review), {})
        self.assertTrue(all(r['review_note'] == 'Unclear boundary.' for r in self.records))

    def test_pending_cannot_also_be_selected(self):
        self.review['pending'] = {'pixel': {'notes': 'Uncertain'}}
        with self.assertRaises(ValueError):
            reviewed_selections(self.records, self.review)


if __name__ == '__main__':
    unittest.main()
