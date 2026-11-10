import copy
import hashlib
import json
import unittest
from scripts.prepare_dataset import human_selections

class HumanReviewTests(unittest.TestCase):
    def setUp(self):
        self.records = [dict(source=f'{i}.jpg', source_label=f'{i}.txt', sha256=str(i),
            pixel_sha256='pixel', suspected_binary_mask=False,
            rows=[[i, .5, .5, .2, .2]], status='quarantined_conflicting_labels') for i in range(2)]
        self.manifest = json.dumps(self.records).encode()
        self.variant = hashlib.sha256(json.dumps(self.records[1]['rows']).encode()).hexdigest()[:16]
        self.review = dict(schema_version=1, dataset_id=hashlib.sha256(self.manifest).hexdigest(),
            decisions={'pixel': dict(action='select', variant_id=self.variant, notes='', reviewed_at='2026-11-10')})

    def test_human_can_resolve_class_disagreement(self):
        self.assertEqual(human_selections(self.records, self.review, self.manifest), {'pixel': 1})

    def test_rejects_wrong_dataset_variant_case_and_action(self):
        for field, value in [('dataset_id','wrong'), ('variant_id','wrong'), ('action','custom')]:
            review=copy.deepcopy(self.review)
            (review if field=='dataset_id' else review['decisions']['pixel'])[field]=value
            with self.assertRaises(ValueError): human_selections(self.records,review,self.manifest)
        self.review['decisions']['unknown']=self.review['decisions'].pop('pixel')
        with self.assertRaises(ValueError): human_selections(self.records,self.review,self.manifest)

    def test_rejects_changed_raw_source_or_annotations(self):
        for field,value in [('sha256','changed'),('rows',[]),('suspected_binary_mask',True)]:
            records=copy.deepcopy(self.records);records[0][field]=value
            with self.assertRaises(ValueError): human_selections(records,self.review,self.manifest)

    def test_partial_review_does_not_invent_choices(self):
        self.review['decisions']={}
        self.assertEqual(human_selections(self.records,self.review,self.manifest),{})

if __name__=='__main__': unittest.main()
