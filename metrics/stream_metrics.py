import numpy as np
from scipy.ndimage import binary_dilation


BOUNDARY_TOLERANCE_PX = 2  # Euclidean distance at evaluation resolution.
_offsets = np.arange(-BOUNDARY_TOLERANCE_PX, BOUNDARY_TOLERANCE_PX + 1)
_BOUNDARY_DISK = _offsets[:, None] ** 2 + _offsets[None, :] ** 2 <= BOUNDARY_TOLERANCE_PX ** 2


def _traversable_boundary(labels, valid):
    """Keep foreground pixels with a valid 4-connected background neighbor."""
    return valid & (labels == 1) & binary_dilation(valid & (labels == 0))

class _StreamMetrics(object):
    def __init__(self):
        """ Overridden by subclasses """
        raise NotImplementedError()

    def update(self, gt, pred):
        """ Overridden by subclasses """
        raise NotImplementedError()

    def get_results(self):
        """ Overridden by subclasses """
        raise NotImplementedError()

    def to_str(self, metrics):
        """ Overridden by subclasses """
        raise NotImplementedError()

    def reset(self):
        """ Overridden by subclasses """
        raise NotImplementedError()      

class StreamSegMetrics(_StreamMetrics):
    """
    Stream Metrics for Semantic Segmentation Task
    """
    def __init__(self, n_classes):
        self.n_classes = n_classes
        self.reset()

    def update(self, label_trues, label_preds):
        for lt, lp in zip(label_trues, label_preds):
            self.confusion_matrix += self._fast_hist( lt.flatten(), lp.flatten() )
            if self.n_classes == 2:
                self._update_boundaries(np.atleast_2d(lt), np.atleast_2d(lp))

    def _update_boundaries(self, target, prediction):
        valid = (target == 0) | (target == 1)
        reference = _traversable_boundary(target, valid)
        predicted = _traversable_boundary(prediction, valid)
        n_reference = np.count_nonzero(reference)
        n_predicted = np.count_nonzero(predicted)
        self.reference_boundary_pixels += n_reference
        self.predicted_boundary_pixels += n_predicted
        if n_reference and n_predicted:
            self.matched_predicted_pixels += np.count_nonzero(
                predicted & binary_dilation(reference, structure=_BOUNDARY_DISK))
            self.matched_reference_pixels += np.count_nonzero(
                reference & binary_dilation(predicted, structure=_BOUNDARY_DISK))

    def _boundary_f1(self):
        if not (self.reference_boundary_pixels or self.predicted_boundary_pixels):
            return np.nan
        if not (self.matched_predicted_pixels and self.matched_reference_pixels):
            return 0.0
        precision = self.matched_predicted_pixels / self.predicted_boundary_pixels
        recall = self.matched_reference_pixels / self.reference_boundary_pixels
        return 2 * precision * recall / (precision + recall)
    
    @staticmethod
    def to_str(results):
        string = "\n"
        for k, v in results.items():
            if k!="Class IoU":
                string += "%s: %f\n"%(k, v)
        
        #string+='Class IoU:\n'
        #for k, v in results['Class IoU'].items():
        #    string += "\tclass %d: %f\n"%(k, v)
        return string

    def _fast_hist(self, label_true, label_pred):
        mask = (label_true >= 0) & (label_true < self.n_classes)
        hist = np.bincount(
            self.n_classes * label_true[mask].astype(int) + label_pred[mask],
            minlength=self.n_classes ** 2,
        ).reshape(self.n_classes, self.n_classes)
        return hist

    def get_results(self):
        """Return split-wide pixel metrics and traversability metrics for binary masks."""
        hist = self.confusion_matrix
        true_pixels = hist.sum(axis=1)
        predicted_pixels = hist.sum(axis=0)
        correct_pixels = hist.diagonal()
        total_pixels = true_pixels.sum()
        present = true_pixels > 0
        union = true_pixels + predicted_pixels - correct_pixels
        defined_iou = union > 0
        iou = np.full(self.n_classes, np.nan)
        iou[defined_iou] = correct_pixels[defined_iou] / union[defined_iou]
        results = {
            'Overall Acc': correct_pixels.sum() / total_pixels if total_pixels else np.nan,
            'Mean Acc': (correct_pixels[present] / true_pixels[present]).mean() if total_pixels else np.nan,
            'FreqW Acc': np.dot(true_pixels[present], iou[present]) / total_pixels if total_pixels else np.nan,
            'Mean IoU': iou[defined_iou].mean() if defined_iou.any() else np.nan,
            'Class IoU': dict(enumerate(iou)),
        }
        if self.n_classes == 2:
            false_traversable = int(hist[0, 1])
            non_traversable = int(true_pixels[0])
            results.update({
                'Traversable Precision': correct_pixels[1] / predicted_pixels[1] if predicted_pixels[1] else np.nan,
                'Boundary F1': self._boundary_f1(),
                'Non-traversable Error Rate': false_traversable / non_traversable if non_traversable else np.nan,
                'Non-traversable Errors': false_traversable,
                'Non-traversable Pixels': non_traversable,
                'Traversable Pixels': int(true_pixels[1]),
            })
        return results
        
    def reset(self):
        self.confusion_matrix = np.zeros((self.n_classes, self.n_classes), dtype=np.int64)
        self.reference_boundary_pixels = 0
        self.predicted_boundary_pixels = 0
        self.matched_reference_pixels = 0
        self.matched_predicted_pixels = 0

class AverageMeter(object):
    """Computes average values"""
    def __init__(self):
        self.book = dict()

    def reset_all(self):
        self.book.clear()
    
    def reset(self, id):
        item = self.book.get(id, None)
        if item is not None:
            item[0] = 0
            item[1] = 0

    def update(self, id, val):
        record = self.book.get(id, None)
        if record is None:
            self.book[id] = [val, 1]
        else:
            record[0]+=val
            record[1]+=1

    def get_results(self, id):
        record = self.book.get(id, None)
        assert record is not None
        return record[0] / record[1]
