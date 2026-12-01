# =============================================================================
# utils/metrics.py
#
# Fast slice-level Dice, used only during training (checkpoint selection and
# early stopping). The test-set metrics come from utils/metrics_3d.py.
# =============================================================================

import torch


def _dice_from_masks(pred_mask, gt_mask, eps=1e-5):
    """Dice over whatever tensor is passed in (single slice, or a whole
    batch of slices treated as one pooled mask). Both empty -> 1.0."""
    pred_mask = pred_mask.float()
    gt_mask = gt_mask.float()

    intersection = (pred_mask * gt_mask).sum()
    denom = pred_mask.sum() + gt_mask.sum()

    if denom.item() == 0:
        return 1.0

    return (2.0 * intersection / (denom + eps)).item()


def compute_brats_metrics(pred, label):
    """Compute WT/TC/ET Dice between predicted and ground-truth class-index
    tensors. Works for any matching shape (B, H, W) or (H, W) -- class
    indices are 0=background, 1=NCR, 2=ED, 3=ET (BraTS2023-GLI convention).

    Args:
        pred, label: torch tensors of class indices, same shape
    Returns:
        dict with 'WT', 'TC', 'ET' Dice scores (floats)
    """
    pred_wt = pred > 0
    gt_wt = label > 0

    pred_tc = (pred == 1) | (pred == 3)
    gt_tc = (label == 1) | (label == 3)

    pred_et = pred == 3
    gt_et = label == 3

    return {
        "WT": _dice_from_masks(pred_wt, gt_wt),
        "TC": _dice_from_masks(pred_tc, gt_tc),
        "ET": _dice_from_masks(pred_et, gt_et),
    }


class MetricTracker:
    """Accumulates metric dicts across batches and reports the running mean."""

    def __init__(self):
        self.sums = {}
        self.counts = {}

    def update(self, metrics: dict):
        for key, value in metrics.items():
            self.sums[key] = self.sums.get(key, 0.0) + float(value)
            self.counts[key] = self.counts.get(key, 0) + 1

    def average(self):
        return {key: self.sums[key] / self.counts[key] for key in self.sums}
