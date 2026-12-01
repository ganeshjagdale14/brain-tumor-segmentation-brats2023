# =============================================================================
# utils/metrics_3d.py
#
# Whole-volume metrics per patient and region (WT/TC/ET): Dice, HD95, IoU,
# sensitivity, specificity and precision. Used by evaluate.py.
# (utils/metrics.py holds the faster slice-level Dice used during training.)
#
# HD95 convention (matches the official BraTS evaluation convention):
#   - both prediction and ground truth empty for a region -> HD95 = 0.0
#   - exactly one of them empty                            -> HD95 = image
#     diagonal (maximum possible distance), as a fixed penalty. This avoids
#     an undefined/infinite Hausdorff distance while still penalizing a
#     complete miss. (E.g. 240x240x155 @ 1mm^3 -> diagonal ~= 373.13 mm.)
#
# IoU / Sensitivity / Specificity / Precision conventions:
#   All four are derived from a single confusion-matrix count (TP/FP/FN/TN)
#   per region, computed once and reused, rather than recomputing mask
#   overlaps separately for each metric.
#
#   - IoU:         both empty -> 1.0 (matches dice_score's convention).
#   - Sensitivity: undefined when GT region is empty (0/0). If pred is
#                  also empty -> 1.0 (perfect agreement, nothing to miss).
#                  If GT empty but pred non-empty -> NaN (there's no
#                  meaningful "fraction of tumour detected" when there's
#                  no tumour; NOT scored as 0, since that would wrongly
#                  penalize a correct absence-adjacent case as if it were
#                  a miss). NaN-safe averaging should be used when
#                  aggregating across patients (see note below).
#   - Precision:   undefined when pred region is empty (0/0), symmetric
#                  to sensitivity: pred empty + gt empty -> 1.0,
#                  pred empty + gt non-empty -> NaN.
#   - Specificity: undefined only in the degenerate case where the GT
#                  region covers the entire volume (TN+FP == 0), which
#                  essentially never happens for tumour subregions but is
#                  handled the same way for robustness: gt-is-everything
#                  and pred-is-everything -> 1.0, else NaN.
#
#   IMPORTANT: when averaging sensitivity/specificity/precision across
#   patients (e.g. in evaluate.py), use np.nanmean rather than np.mean so
#   that NaN cases (regions absent in GT for a given patient/region, e.g.
#   an ET-free case) are excluded rather than silently corrupting the
#   average -- consistent with how HD95 aggregation already needs to be
#   NaN-safe.
# =============================================================================

import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion


def _surface_voxels(mask):
    """Boolean mask of the boundary voxels of a binary 3D mask."""
    if not mask.any():
        return mask
    eroded = binary_erosion(mask)
    return mask ^ eroded


def hausdorff_95(pred_mask, gt_mask, spacing=(1.0, 1.0, 1.0)):
    """Symmetric 95th-percentile Hausdorff Distance between two binary
    3D masks of the same shape.

    Args:
        pred_mask, gt_mask: boolean numpy arrays, same shape
        spacing: voxel spacing in mm (BraTS2023-GLI is isotropic 1mm^3,
                 so the default is correct for this dataset)

    Returns:
        float, in mm
    """
    pred_empty = not pred_mask.any()
    gt_empty = not gt_mask.any()

    if pred_empty and gt_empty:
        return 0.0

    diag = float(np.sqrt(sum((s * sp) ** 2 for s, sp in zip(pred_mask.shape, spacing))))

    if pred_empty or gt_empty:
        return diag

    pred_surface = _surface_voxels(pred_mask)
    gt_surface = _surface_voxels(gt_mask)

    dt_gt = distance_transform_edt(~gt_mask, sampling=spacing)
    dt_pred = distance_transform_edt(~pred_mask, sampling=spacing)

    pred_to_gt = dt_gt[pred_surface]
    gt_to_pred = dt_pred[gt_surface]

    if pred_to_gt.size == 0 or gt_to_pred.size == 0:
        return diag  # degenerate geometry fallback

    hd95 = max(
        float(np.percentile(pred_to_gt, 95)),
        float(np.percentile(gt_to_pred, 95)),
    )
    return hd95


def dice_score(pred_mask, gt_mask):
    """Standard Dice coefficient between two binary 3D masks.
    Both empty -> 1.0 (perfect agreement on absence), by convention.
    """
    pred_empty = not pred_mask.any()
    gt_empty = not gt_mask.any()
    if pred_empty and gt_empty:
        return 1.0

    intersection = np.logical_and(pred_mask, gt_mask).sum()
    denom = pred_mask.sum() + gt_mask.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * intersection / denom)


def confusion_counts(pred_mask, gt_mask):
    """Compute TP/FP/FN/TN voxel counts once, shared by IoU, sensitivity,
    specificity, and precision, rather than recomputing overlaps per metric.

    Returns:
        dict with keys 'TP', 'FP', 'FN', 'TN' (python ints)
    """
    tp = int(np.logical_and(pred_mask, gt_mask).sum())
    fp = int(np.logical_and(pred_mask, ~gt_mask).sum())
    fn = int(np.logical_and(~pred_mask, gt_mask).sum())
    tn = int(np.logical_and(~pred_mask, ~gt_mask).sum())
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn}


def iou_score(counts):
    """Intersection-over-Union (Jaccard index) from confusion counts.
    Both empty (TP=FP=FN=0) -> 1.0, matching dice_score's convention.
    """
    tp, fp, fn = counts["TP"], counts["FP"], counts["FN"]
    denom = tp + fp + fn
    if denom == 0:
        return 1.0
    return float(tp / denom)


def sensitivity_score(counts):
    """Sensitivity / Recall = TP / (TP + FN) = TP / (all GT-positive voxels).
    Undefined when GT region is empty: returns 1.0 if pred is also empty
    (nothing to miss, nothing missed), otherwise NaN (see module docstring).
    """
    tp, fn = counts["TP"], counts["FN"]
    denom = tp + fn
    if denom == 0:
        return 1.0 if counts["FP"] == 0 else float("nan")
    return float(tp / denom)


def specificity_score(counts):
    """Specificity = TN / (TN + FP) = TN / (all GT-negative voxels).
    Undefined only if the GT region covers the entire volume (degenerate,
    essentially never happens for tumour subregions). See module docstring.
    """
    tn, fp = counts["TN"], counts["FP"]
    denom = tn + fp
    if denom == 0:
        return 1.0 if counts["FN"] == 0 else float("nan")
    return float(tn / denom)


def precision_score(counts):
    """Precision / Positive Predictive Value = TP / (TP + FP) = TP / (all
    predicted-positive voxels). Undefined when the prediction is empty:
    returns 1.0 if GT is also empty (correctly predicted absence),
    otherwise NaN (see module docstring).
    """
    tp, fp = counts["TP"], counts["FP"]
    denom = tp + fp
    if denom == 0:
        return 1.0 if counts["FN"] == 0 else float("nan")
    return float(tp / denom)


def get_region_masks(label_volume):
    """Given a (H, W, D) int volume with values in {0,1,2,3}
    (0=background, 1=NCR, 2=ED, 3=ET), return boolean masks for the three
    BraTS evaluation regions.
    """
    wt = np.isin(label_volume, [1, 2, 3])
    tc = np.isin(label_volume, [1, 3])
    et = label_volume == 3
    return {"WT": wt, "TC": tc, "ET": et}


def compute_region_metrics(pred_volume, gt_volume, spacing=(1.0, 1.0, 1.0)):
    """Compute Dice + HD95 + IoU + Sensitivity + Specificity + Precision for
    WT/TC/ET between one predicted and one ground-truth (H, W, D) label
    volume.

    Returns:
        dict like:
        {
          "WT": {"dice": ..., "hd95": ..., "iou": ..., "sensitivity": ...,
                 "specificity": ..., "precision": ...},
          "TC": {...},
          "ET": {...},
        }
        Note: sensitivity/specificity/precision may be NaN for a given
        region/patient (see module docstring) -- use np.nanmean, not
        np.mean, when aggregating across patients.
    """
    pred_regions = get_region_masks(pred_volume)
    gt_regions = get_region_masks(gt_volume)

    results = {}
    for region in ("WT", "TC", "ET"):
        p, g = pred_regions[region], gt_regions[region]
        counts = confusion_counts(p, g)
        results[region] = {
            "dice": dice_score(p, g),
            "hd95": hausdorff_95(p, g, spacing=spacing),
            "iou": iou_score(counts),
            "sensitivity": sensitivity_score(counts),
            "specificity": specificity_score(counts),
            "precision": precision_score(counts),
        }
    return results
