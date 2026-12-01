# =============================================================================
# utils/metrics.py  —  All evaluation metrics in one place
#
# Two tiers, both live here:
#
#   1. TRAINING-LOOP METRICS (compute_brats_metrics, MetricTracker)
#      Fast, patch-level Dice only. Used inside train.py every batch for
#      early stopping / checkpoint selection. Cheap on purpose.
#
#   2. WHOLE-VOLUME EVALUATION METRICS (compute_full_metrics, aggregate_metrics)
#      Dice + HD95 + IoU + Sensitivity + Specificity + Precision, per BraTS
#      region (WT/TC/ET), from a shared TP/FP/FN/TN confusion count. Used
#      ONLY by evaluate.py, on whole reconstructed volumes from
#      sliding_window_inference() — never on a random training patch, since
#      a patch can cut through a tumor boundary and make HD95 meaningless.
#
# NaN handling (tier 2 only): Sensitivity/Specificity/Precision/HD95 are
# undefined when their denominator is zero — e.g. an ET-free case has no
# ET ground truth, so Sensitivity_ET is undefined, NOT zero. These are
# recorded as NaN and aggregated with np.nanmean/np.nanstd; the number of
# NaN-excluded cases per metric is returned alongside the aggregate for
# auditability.
# =============================================================================

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

REGIONS = ["WT", "TC", "ET"]


# =============================================================================
# TIER 1 — fast patch-level Dice, used inside the training loop
# =============================================================================

def hard_dice(p, g, smooth=1e-6):
    inter = float((p & g).sum())
    union = float(p.sum() + g.sum())
    return (2.0 * inter + smooth) / (union + smooth)


def compute_brats_metrics(pred, target):
    """Quick WT/TC/ET Dice on a batch of patches. Training-loop use only."""
    if isinstance(pred,   torch.Tensor): pred   = pred.cpu().numpy()
    if isinstance(target, torch.Tensor): target = target.cpu().numpy()
    pred   = pred.flatten().astype(np.int32)
    target = target.flatten().astype(np.int32)
    wt = hard_dice(pred >= 1,              target >= 1)
    tc = hard_dice(np.isin(pred, [1, 3]),  np.isin(target, [1, 3]))
    et = hard_dice(pred == 3,              target == 3)
    return {'WT': wt, 'TC': tc, 'ET': et}


class MetricTracker:
    """Accumulate and average per-batch Dice over a full epoch."""
    def __init__(self):
        self.reset()
    def reset(self):
        self._s = {'WT': 0., 'TC': 0., 'ET': 0., 'loss': 0.}
        self._n = {'WT': 0,  'TC': 0,  'ET': 0,  'loss': 0}
    def update(self, metrics: dict, loss: float = None):
        for k in ['WT', 'TC', 'ET']:
            if k in metrics:
                self._s[k] += metrics[k]; self._n[k] += 1
        if loss is not None:
            self._s['loss'] += loss; self._n['loss'] += 1
    def average(self):
        return {k: self._s[k] / max(self._n[k], 1) for k in self._s}
    def summary(self):
        a = self.average()
        return (f"Loss {a['loss']:.4f}  "
                f"WT {a['WT']:.4f}  TC {a['TC']:.4f}  ET {a['ET']:.4f}")


# =============================================================================
# TIER 2 — whole-volume evaluation suite, used by evaluate.py only
# =============================================================================

def get_region_masks(label_volume):
    """Split an integer label volume {0,1,2,3} into WT/TC/ET boolean masks.

    WT = Whole Tumour  = labels {1, 2, 3}
    TC = Tumour Core   = labels {1, 3}
    ET = Enhancing     = label  {3}
    """
    wt = label_volume >= 1
    tc = np.isin(label_volume, [1, 3])
    et = label_volume == 3
    return {"WT": wt, "TC": tc, "ET": et}


def confusion_counts(pred_mask, gt_mask):
    pred_mask = pred_mask.astype(bool)
    gt_mask   = gt_mask.astype(bool)
    tp = int(np.logical_and(pred_mask,  gt_mask).sum())
    fp = int(np.logical_and(pred_mask, ~gt_mask).sum())
    fn = int(np.logical_and(~pred_mask, gt_mask).sum())
    tn = int(np.logical_and(~pred_mask, ~gt_mask).sum())
    return tp, fp, fn, tn


def dice_from_confusion(tp, fp, fn, smooth=1e-6):
    denom = 2 * tp + fp + fn
    if denom == 0:
        return np.nan
    return (2 * tp + smooth) / (denom + smooth)


def iou_from_confusion(tp, fp, fn, smooth=1e-6):
    denom = tp + fp + fn
    if denom == 0:
        return np.nan
    return (tp + smooth) / (denom + smooth)


def sensitivity_from_confusion(tp, fn):
    if (tp + fn) == 0:
        return np.nan
    return tp / (tp + fn)


def specificity_from_confusion(tn, fp):
    if (tn + fp) == 0:
        return np.nan
    return tn / (tn + fp)


def precision_from_confusion(tp, fp):
    if (tp + fp) == 0:
        return np.nan
    return tp / (tp + fp)


def hd95(pred_mask, gt_mask, spacing=(1.0, 1.0, 1.0)):
    """95th percentile symmetric surface distance, in physical mm.

    Returns NaN if either mask is empty — never silently returns 0, which
    would misleadingly imply a perfect boundary match.
    """
    pred_mask = pred_mask.astype(bool)
    gt_mask   = gt_mask.astype(bool)

    if pred_mask.sum() == 0 or gt_mask.sum() == 0:
        return np.nan

    dt_gt   = distance_transform_edt(~gt_mask,   sampling=spacing)
    dt_pred = distance_transform_edt(~pred_mask, sampling=spacing)

    surface_pred_to_gt = dt_gt[pred_mask]
    surface_gt_to_pred = dt_pred[gt_mask]

    all_dists = np.concatenate([surface_pred_to_gt, surface_gt_to_pred])
    return float(np.percentile(all_dists, 95))


def compute_full_metrics(pred_volume, gt_volume, spacing=(1.0, 1.0, 1.0)):
    """Compute Dice + HD95 + IoU + Sensitivity + Specificity + Precision for
    WT/TC/ET on ONE whole-volume case.

    Args:
        pred_volume: (H, W, D) int array — sliding-window argmax prediction
        gt_volume:   (H, W, D) int array — ground-truth labels
        spacing:     voxel spacing in mm (isotropic 1mm default; pass the
                     NIfTI affine-derived spacing for physically accurate
                     HD95 if the volume isn't already isotropic)

    Returns:
        dict: {region: {'Dice':.., 'HD95':.., 'IoU':.., 'Sensitivity':..,
                         'Specificity':.., 'Precision':..}}
    """
    pred_masks = get_region_masks(pred_volume)
    gt_masks   = get_region_masks(gt_volume)

    out = {}
    for region in REGIONS:
        p, g = pred_masks[region], gt_masks[region]
        tp, fp, fn, tn = confusion_counts(p, g)
        out[region] = {
            "Dice":        dice_from_confusion(tp, fp, fn),
            "IoU":         iou_from_confusion(tp, fp, fn),
            "Sensitivity": sensitivity_from_confusion(tp, fn),
            "Specificity": specificity_from_confusion(tn, fp),
            "Precision":   precision_from_confusion(tp, fp),
            "HD95":        hd95(p, g, spacing=spacing),
        }
    return out


def aggregate_metrics(per_case_metrics):
    """Aggregate a list of compute_full_metrics() dicts across a cohort.

    Args:
        per_case_metrics: list of dicts, one per patient (same shape as
                           compute_full_metrics() output)

    Returns:
        dict: {region: {metric: {'mean':.., 'std':.., 'n_valid':.., 'n_nan':..}}}
    """
    n_cases = len(per_case_metrics)
    metric_names = ["Dice", "IoU", "Sensitivity", "Specificity", "Precision", "HD95"]

    summary = {}
    for region in REGIONS:
        summary[region] = {}
        for metric in metric_names:
            values = np.array([c[region][metric] for c in per_case_metrics], dtype=float)
            n_nan  = int(np.isnan(values).sum())
            summary[region][metric] = {
                "mean":    float(np.nanmean(values)) if n_nan < n_cases else float("nan"),
                "std":     float(np.nanstd(values))  if n_nan < n_cases else float("nan"),
                "n_valid": n_cases - n_nan,
                "n_nan":   n_nan,
            }
    return summary
