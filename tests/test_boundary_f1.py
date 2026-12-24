import unittest

import numpy as np

from metrics import StreamSegMetrics


def score_for(target, prediction):
    metrics = StreamSegMetrics(2)
    metrics.update([target], [prediction])
    return metrics.get_results()['Boundary F1']


class BoundaryF1Tests(unittest.TestCase):
    def test_straight_road_edge_at_and_beyond_tolerance(self):
        target = np.zeros((8, 14), dtype=np.uint8)
        target[:, 4:] = 1
        for shift, expected in ((0, 1.0), (2, 1.0), (3, 0.0)):
            with self.subTest(shift=shift):
                prediction = np.zeros_like(target)
                prediction[:, 4 + shift:] = 1
                self.assertEqual(score_for(target, prediction), expected)

    def test_diagonal_matching_uses_euclidean_distance(self):
        target = np.zeros((8, 8), dtype=np.uint8)
        target[3, 3] = 1
        for pos, expected in (((4, 4), 1.0), ((4, 5), 0.0)):
            with self.subTest(position=pos):
                prediction = np.zeros_like(target)
                prediction[pos] = 1
                self.assertEqual(score_for(target, prediction), expected)

    def test_ignore_regions_and_frame_do_not_create_contours(self):
        for fill in (0, 1):
            with self.subTest(fill=fill):
                target = np.full((7, 9), fill, dtype=np.uint8)
                target[2:5, 3:6] = 255
                prediction = np.where(target == 255, 1 - fill, fill)
                self.assertTrue(np.isnan(score_for(target, prediction)))
        void = np.full((7, 9), 255, dtype=np.uint8)
        self.assertTrue(np.isnan(score_for(void, np.zeros_like(void))))

    def test_false_and_missing_edges_are_counted_across_images(self):
        empty = np.zeros((9, 15), dtype=np.uint8)
        short = empty.copy()
        short[4, 2] = 1
        long = short.copy()
        long[4, 7] = long[4, 12] = 1
        self.assertEqual(score_for(short, empty), 0.0)
        self.assertEqual(score_for(empty, short), 0.0)
        self.assertAlmostEqual(score_for(long, short), 0.5)

        metrics = StreamSegMetrics(2)
        metrics.update([long, empty], [long, short])
        metrics.update([long], [empty])
        # Three matches on each side, four predicted and six reference pixels.
        self.assertAlmostEqual(metrics.get_results()['Boundary F1'], 0.6)
        metrics.reset()
        self.assertTrue(np.isnan(metrics.get_results()['Boundary F1']))
        metrics.update([empty, long], [long, empty])
        self.assertEqual(metrics.get_results()['Boundary F1'], 0.0)
