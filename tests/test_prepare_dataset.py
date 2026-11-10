import tempfile
from pathlib import Path
import unittest
from scripts.prepare_dataset import labels, source_key


class PreparationTests(unittest.TestCase):
    def parse(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'label.txt'
            path.write_text(text)
            return labels(path)

    def test_mixed_polygon_and_box(self):
        rows, changes = self.parse('0 0.5 0.5 0.2 0.4\n1 0.1 0.2 0.5 0.2 0.5 0.8\n')
        self.assertEqual(rows, [(0, .5, .5, .2, .4), (1, .3, .5, .4, .6)])
        self.assertEqual(changes['polygon_rows_converted'], 1)

    def test_clipping_and_duplicate_rows(self):
        rows, changes = self.parse('2 0.05 0.5 0.2 0.4\n2 0.05 0.5 0.2 0.4\n')
        self.assertEqual(rows, [(2, .075, .5, .15, .4)])
        self.assertEqual(changes['duplicate_rows_removed'], 1)

    def test_invalid_and_degenerate(self):
        for text in ['10 .5 .5 .2 .2', '0 nan .5 .2 .2', '0 .5 .5 0 .2', '0 .2 .2 .2 .4 .2 .6']:
            with self.assertRaises(ValueError):
                self.parse(text)

    def test_background(self):
        self.assertEqual(self.parse('')[0], [])

    def test_variant_grouping(self):
        self.assertEqual(source_key('mirrored_116_0_684_jpg.rf.abc.jpg'), source_key('116_jpg.rf.def.jpg'))
        self.assertNotEqual(source_key('abrasions-19-_jpg.rf.a.jpg'), source_key('abrasions-20-_jpg.rf.b.jpg'))


if __name__ == '__main__':
    unittest.main()
