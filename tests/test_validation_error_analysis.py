import unittest
from scripts.validation_error_analysis import match

class MatchingTests(unittest.TestCase):
    def record(self, gt, classes, boxes, predicted, scores):
        return dict(gt_boxes=gt,gt_classes=classes,boxes=boxes,classes=predicted,confidence=scores)

    def test_duplicate_is_not_second_true_positive(self):
        r=self.record([[0,0,10,10]],[0],[[0,0,10,10]]*2,[0,0],[.9,.8])
        pairs,errors,_=match(r)
        self.assertEqual(len(pairs),1)
        self.assertEqual(errors[0][0],'duplicate')

    def test_confusion_localization_and_threshold(self):
        r=self.record([[0,0,10,10],[20,20,30,30],[40,40,50,50]],[0,1,5],
                      [[0,0,10,10],[20,20,25,30],[40,40,50,50]],[1,1,5],[.9,.8,.1])
        pairs,errors,_=match(r)
        self.assertEqual(len(pairs),1)  # IoU exactly .5 is accepted.
        self.assertEqual([e[0] for e in errors],['confusion','miss'])
        r['boxes'][1]=[20,20,24,30]
        self.assertEqual([e[0] for e in match(r)[1]],['confusion','localization','miss'])

    def test_one_prediction_cannot_explain_two_objects(self):
        r=self.record([[0,0,10,10]]*2,[0,0],[[0,0,10,10]],[1],[.9])
        pairs,errors,_=match(r)
        self.assertEqual([e[0] for e in errors],['confusion','miss'])

    def test_empty_image(self):
        self.assertEqual(match(self.record([],[],[],[],[])),([],[],[]))
