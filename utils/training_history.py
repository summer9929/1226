"""Stream training/validation CSV files and keep a final JSON summary per run."""

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import tempfile

import numpy as np


def _json_metrics(value):
    if isinstance(value, dict):
        return {str(key): _json_metrics(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_metrics(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class TrainingHistory:
    """One process writes one run directory, including a separate segment on resume."""

    def __init__(self, results_dir, run_name, *, metadata, learning_rate_names,
                 start_iteration=0, initial_best_mean_iou=None):
        parent = Path(results_dir).expanduser().resolve() / 'training_logs'
        parent.mkdir(parents=True, exist_ok=True)
        started = datetime.now(timezone.utc)
        prefix = '%s_%s_' % (run_name, started.strftime('%Y%m%dT%H%M%SZ'))
        self.directory = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
        self._train_file = (self.directory / 'train_loss.csv').open(
            'w', encoding='utf-8-sig', newline='')
        self._validation_file = (self.directory / 'validation_metrics.csv').open(
            'w', encoding='utf-8-sig', newline='')
        self._train_writer = csv.writer(self._train_file)
        self._train_writer.writerow(['iteration', 'epoch', 'loss', *learning_rate_names])
        self._train_file.flush()
        self._validation_writer = None
        self._loss_sum = 0.0
        self._loss_count = 0
        self._window_loss_sum = 0.0
        self._window_loss_count = 0
        initial_best = _json_metrics(initial_best_mean_iou)
        self.summary = {
            'status': 'running',
            'started_at_utc': started.isoformat(timespec='seconds'),
            'finished_at_utc': None,
            'start_iteration': int(start_iteration),
            'last_iteration': int(start_iteration),
            'training_steps_recorded': 0,
            'validation_count': 0,
            'train_loss_mean': None,
            'last_train_loss': None,
            'initial_best_mean_iou': initial_best,
            'best_mean_iou': initial_best,
            'best_validation_in_this_run': None,
            'last_validation': None,
            'learning_rate_columns': list(learning_rate_names),
            'metadata': metadata,
        }
        self._write_summary()

    def __enter__(self):
        return self

    def record_train(self, iteration, epoch, loss, learning_rates):
        loss = float(loss)
        self._train_writer.writerow([int(iteration), int(epoch), loss, *learning_rates])
        self._train_file.flush()
        self._loss_sum += loss
        self._loss_count += 1
        self._window_loss_sum += loss
        self._window_loss_count += 1
        self.summary.update(
            last_iteration=int(iteration), training_steps_recorded=self._loss_count,
            last_train_loss=loss, train_loss_mean=self._loss_sum / self._loss_count)

    def record_validation(self, iteration, epoch, score):
        metrics = _json_metrics(score)
        loss_mean = _json_metrics(self._window_loss_sum / self._window_loss_count
                                  if self._window_loss_count else None)
        row = {'iteration': int(iteration), 'epoch': int(epoch), 'train_loss_mean': loss_mean}
        row.update({key: value for key, value in metrics.items() if key != 'Class IoU'})
        row.update({'Class IoU %s' % key: value for key, value in metrics['Class IoU'].items()})
        if self._validation_writer is None:
            self._validation_writer = csv.DictWriter(self._validation_file, fieldnames=list(row))
            self._validation_writer.writeheader()
        self._validation_writer.writerow(row)
        self._validation_file.flush()

        event = {'iteration': int(iteration), 'epoch': int(epoch),
                 'train_loss_mean': loss_mean, 'metrics': metrics}
        self.summary['last_validation'] = event
        self.summary['validation_count'] += 1
        mean_iou = metrics['Mean IoU']
        if mean_iou is not None:
            best_event = self.summary['best_validation_in_this_run']
            if best_event is None or mean_iou > best_event['metrics']['Mean IoU']:
                self.summary['best_validation_in_this_run'] = event
            best_score = self.summary['best_mean_iou']
            if best_score is None or mean_iou > best_score:
                self.summary['best_mean_iou'] = mean_iou
        self._window_loss_sum = 0.0
        self._window_loss_count = 0
        self._write_summary()

    def _write_summary(self):
        path = self.directory / 'summary.json'
        temporary = path.with_suffix('.json.tmp')
        with temporary.open('w', encoding='utf-8') as handle:
            json.dump(_json_metrics(self.summary), handle, ensure_ascii=False, indent=2, allow_nan=False)
        temporary.replace(path)

    def __exit__(self, exc_type, exc_value, traceback):
        self._train_file.close()
        self._validation_file.close()
        self.summary['finished_at_utc'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
        if exc_type is None:
            self.summary['status'] = 'completed'
        else:
            self.summary['status'] = 'interrupted' if issubclass(exc_type, KeyboardInterrupt) else 'failed'
            self.summary['error'] = '%s: %s' % (exc_type.__name__, exc_value)
        self._write_summary()
