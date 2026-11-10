import unittest
from scripts.annotation_similarity import box_iou, set_similarity, resolve_similar

class SimilarityTests(unittest.TestCase):
    def test_exact_and_reordered(self):
        a=[[0,.3,.3,.2,.2],[0,.7,.7,.2,.2]]
        self.assertAlmostEqual(set_similarity(a,list(reversed(a))),1)

    def test_counts_and_classes_never_auto_resolve(self):
        a=[[0,.5,.5,.2,.2]]
        for b in ([],a+a,[[1,.5,.5,.2,.2]]):
            self.assertIsNone(resolve_similar([a,b])[0])

    def test_one_to_one_matching(self):
        a=[[0,.3,.3,.2,.2],[0,.7,.7,.2,.2]]
        b=[a[0],a[0]]
        self.assertEqual(set_similarity(a,b),0)

    def test_no_transitive_chain(self):
        sets=[[[0,x,.5,.4,.4]] for x in (.4,.44,.48)]
        self.assertGreater(set_similarity(sets[0],sets[1]),.7)
        self.assertGreater(set_similarity(sets[1],sets[2]),.7)
        self.assertIsNone(resolve_similar(sets,.7)[0])

    def test_medoid_is_existing_annotation(self):
        sets=[[[0,x,.5,.4,.4]] for x in (.4,.44,.48)]
        selected, minimum=resolve_similar(sets,.6)
        self.assertEqual(selected,1)
        self.assertAlmostEqual(minimum,2/3)

    def test_duplicate_votes_do_not_change_choice(self):
        sets=[[[0,x,.5,.4,.4]] for x in (.4,.44,.48)]
        chosen,_=resolve_similar(sets+[sets[0]]*10,.6)
        self.assertEqual(chosen,1)

    def test_bad_threshold(self):
        for threshold in (0,-1,1.1):
            with self.assertRaises(ValueError):resolve_similar([[]],threshold)

if __name__=='__main__':unittest.main()
