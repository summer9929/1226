"""Verify recorded values, run isolation and interruption without a model training run."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from metrics import StreamSegMetrics
from utils.training_history import TrainingHistory


def sample_score(perfect=False):
    metrics = StreamSegMetrics(2)
    target = np.array([[0, 0, 1, 1]])
    prediction = target if perfect else np.array([[0, 1, 1, 1]])
    metrics.update(target, prediction)
    return metrics.get_results()


class TrainingHistoryTests(unittest.TestCase):
    def test_csv_values_all_metrics_and_final_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            with TrainingHistory(folder, 'orfd6', metadata={'classes': ['非可通行', '可通行']},
                                 learning_rate_names=['lr_backbone', 'lr_classifier'],
                                 initial_best_mean_iou=float('-inf')) as history:
                history.record_train(1, 1, 1., [.001, .01])
                history.record_train(2, 1, 3., [.0009, .009])
                first = sample_score()
                history.record_validation(2, 1, first)
                history.record_train(3, 2, 2., [.0008, .008])
                history.record_validation(3, 2, sample_score(perfect=True))
            with (history.directory / 'train_loss.csv').open(encoding='utf-8-sig', newline='') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([float(row['loss']) for row in rows], [1., 3., 2.])
            self.assertEqual(float(rows[0]['lr_classifier']), .01)
            with (history.directory / 'validation_metrics.csv').open(encoding='utf-8-sig', newline='') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([float(row['train_loss_mean']) for row in rows], [2., 2.])
            self.assertEqual(float(rows[0]['Mean IoU']), first['Mean IoU'])
            self.assertAlmostEqual(float(rows[0]['Traversable Precision']), 2 / 3)
            for key in first.keys() - {'Class IoU'}:
                self.assertAlmostEqual(float(rows[0][key]), first[key])
            self.assertEqual(float(rows[0]['Class IoU 0']), first['Class IoU'][0])
            self.assertEqual(float(rows[0]['Class IoU 1']), first['Class IoU'][1])
            summary = json.loads((history.directory / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['status'], 'completed')
            self.assertEqual(summary['train_loss_mean'], 2.)
            self.assertEqual(summary['training_steps_recorded'], 3)
            self.assertEqual(summary['best_mean_iou'], 1.)
            self.assertEqual(summary['best_validation_in_this_run']['iteration'], 3)
            self.assertEqual(summary['best_validation_in_this_run']['metrics']['Traversable Precision'], 1.)
            self.assertEqual(summary['validation_count'], 2)
            self.assertFalse((history.directory / 'summary.json.tmp').exists())

    def test_resume_segment_and_unique_run_directories(self):
        with tempfile.TemporaryDirectory() as folder:
            with TrainingHistory(folder, 'orfd6', metadata={}, learning_rate_names=[]) as previous:
                previous.record_train(1, 1, 1., [])
            with TrainingHistory(folder, 'orfd6', metadata={'previous_history_dir': str(previous.directory)},
                                 learning_rate_names=[], start_iteration=100,
                                 initial_best_mean_iou=.9) as resumed:
                resumed.record_train(101, 8, 2., [])
                resumed.record_validation(101, 8, sample_score())
            self.assertNotEqual(previous.directory, resumed.directory)
            summary = json.loads((resumed.directory / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['start_iteration'], 100)
            self.assertEqual(summary['last_iteration'], 101)
            self.assertEqual(summary['training_steps_recorded'], 1)
            self.assertEqual(summary['best_mean_iou'], .9)
            self.assertLess(summary['best_validation_in_this_run']['metrics']['Mean IoU'], .9)
            self.assertTrue((previous.directory / 'train_loss.csv').is_file())

    def test_unavailable_metrics_are_null_and_blank(self):
        metrics = StreamSegMetrics(2)
        metrics.update(np.ones((1, 2), dtype=np.uint8), np.ones((1, 2), dtype=np.uint8))
        with tempfile.TemporaryDirectory() as folder:
            with TrainingHistory(folder, 'missing_class', metadata={}, learning_rate_names=[]) as history:
                history.record_train(1, 1, float('nan'), [])
                history.record_validation(1, 1, metrics.get_results())
            content = (history.directory / 'summary.json').read_text(encoding='utf-8')
            self.assertNotIn('NaN', content)
            summary = json.loads(content)
            self.assertIsNone(summary['train_loss_mean'])
            self.assertIsNone(summary['last_validation']['metrics']['Non-traversable Error Rate'])
            self.assertIsNone(summary['last_validation']['metrics']['Class IoU']['0'])
            with (history.directory / 'validation_metrics.csv').open(encoding='utf-8-sig', newline='') as handle:
                row, = list(csv.DictReader(handle))
            self.assertEqual(row['Non-traversable Error Rate'], '')
            self.assertEqual(row['Class IoU 0'], '')

    def test_interrupt_keeps_written_rows_and_propagates(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(KeyboardInterrupt):
                with TrainingHistory(folder, 'interrupt', metadata={}, learning_rate_names=[]) as history:
                    history.record_train(1, 1, 2., [])
                    raise KeyboardInterrupt()
            summary = json.loads((history.directory / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['status'], 'interrupted')
            self.assertEqual(summary['last_iteration'], 1)
            with (history.directory / 'train_loss.csv').open(encoding='utf-8-sig', newline='') as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 1)


if __name__ == '__main__':
    unittest.main()
