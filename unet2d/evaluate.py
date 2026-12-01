# =============================================================================
# evaluate.py
#
# Whole-volume evaluation on the held-out test split. Each patient's 3D
# prediction is rebuilt slice by slice (predict_volume()), and Dice, HD95,
# IoU, sensitivity, specificity and precision are computed per region
# (WT/TC/ET). Sensitivity, specificity and precision can be undefined for a
# patient (e.g. no ET in the reference); they are averaged with np.nanmean
# and the number of excluded patients is stored in the output.
#
# Usage:
#   python evaluate.py --checkpoint outputs/checkpoints/best_model.pth --split test
#
# Output:
#   results/eval_<split>_<timestamp>.json  (per-patient values and mean +/- std)
# =============================================================================

import os
import json
import argparse
import datetime

import numpy as np
import torch
from tqdm import tqdm

import config
from models.unet2d import UNet2D
from data.dataset import (
    load_nii, zscore_normalise, get_modality_path, get_seg_path,
    get_patient_splits,
)
from utils.metrics_3d import compute_region_metrics


def load_model(checkpoint_path, device):
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = checkpoint.get('config', {})
    model = UNet2D(
        in_channels=cfg.get('in_channels', config.IN_CHANNELS),
        num_classes=cfg.get('num_classes', config.NUM_CLASSES),
        base_filters=cfg.get('base_filters', config.BASE_FILTERS),
        depth=cfg.get('depth', config.DEPTH)
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def predict_volume(model, patient_dir, device):
    """Reconstruct the full (H, W, D) prediction volume for one patient,
    restricted to the trained slice range -- matches predict.py.

    This is the 2D-to-3D bridge: the model only ever sees one slice at a
    time (that's all a 2D U-Net can accept), but by running it over every
    slice in [SLICE_START, SLICE_END) and writing each 2D prediction into
    its corresponding [:, :, s] position, the loop reconstructs a complete
    3D volume with the same geometry as the ground truth. Region metrics
    (Dice/HD95/IoU/etc.) are then computed on this reconstructed volume,
    not on individual slices -- matching how the 3D-native architectures
    (3D U-Net, nnU-Net, Swin-UNETR) are evaluated, for a fair comparison.
    """
    flair = zscore_normalise(load_nii(get_modality_path(patient_dir, "flair")))
    t1 = zscore_normalise(load_nii(get_modality_path(patient_dir, "t1")))
    t1ce = zscore_normalise(load_nii(get_modality_path(patient_dir, "t1ce")))
    t2 = zscore_normalise(load_nii(get_modality_path(patient_dir, "t2")))

    H, W, D = flair.shape
    pred_volume = np.zeros((H, W, D), dtype=np.int64)

    with torch.no_grad():
        for s in range(config.SLICE_START, config.SLICE_END):
            image_slice = np.stack([
                flair[:, :, s], t1[:, :, s], t1ce[:, :, s], t2[:, :, s],
            ], axis=0)
            tensor = torch.FloatTensor(image_slice).unsqueeze(0).to(device)
            logits = model(tensor)
            pred = logits.argmax(dim=1).squeeze(0)
            pred_volume[:, :, s] = pred.cpu().numpy()

    return pred_volume


def load_gt_volume(patient_dir):
    gt = load_nii(get_seg_path(patient_dir)).astype(np.int64)
    gt[gt == 4] = 3  # defensive no-op, see data/dataset.py header
    # Only the trained slice range is evaluated, for a fair comparison with
    # what the model was actually trained to predict.
    mask = np.zeros_like(gt)
    mask[:, :, config.SLICE_START:config.SLICE_END] = gt[:, :, config.SLICE_START:config.SLICE_END]
    return mask


def aggregate_region(per_patient_results, region):
    """Aggregate all six metrics for one region across patients.
    Dice/HD95/IoU are always defined -> plain mean/std.
    Sensitivity/Specificity/Precision can be NaN per patient (see
    utils/metrics_3d.py docstring) -> nanmean/nanstd, with the number of
    excluded (NaN) patients recorded explicitly for auditability.
    """
    dices = [r[region]["dice"] for r in per_patient_results]
    hd95s = [r[region]["hd95"] for r in per_patient_results]
    ious = [r[region]["iou"] for r in per_patient_results]
    sens = [r[region]["sensitivity"] for r in per_patient_results]
    spec = [r[region]["specificity"] for r in per_patient_results]
    prec = [r[region]["precision"] for r in per_patient_results]

    return {
        "dice_mean": float(np.mean(dices)),
        "dice_std": float(np.std(dices)),
        "hd95_mean": float(np.mean(hd95s)),
        "hd95_std": float(np.std(hd95s)),
        "iou_mean": float(np.mean(ious)),
        "iou_std": float(np.std(ious)),
        "sensitivity_mean": float(np.nanmean(sens)),
        "sensitivity_std": float(np.nanstd(sens)),
        "sensitivity_n_excluded_nan": int(np.sum(np.isnan(sens))),
        "specificity_mean": float(np.nanmean(spec)),
        "specificity_std": float(np.nanstd(spec)),
        "specificity_n_excluded_nan": int(np.sum(np.isnan(spec))),
        "precision_mean": float(np.nanmean(prec)),
        "precision_std": float(np.nanstd(prec)),
        "precision_n_excluded_nan": int(np.sum(np.isnan(prec))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str,
                         default=os.path.join(config.CHECKPOINT_DIR, "best_model.pth"))
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"],
                         help="Which split to evaluate ('test' = held-out patients).")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = load_model(args.checkpoint, device)

    train_patients, val_patients, test_patients = get_patient_splits(
        config.DATA_ROOT,
        max_patients=config.MAX_PATIENTS,
        seed=config.SEED,
        train_ratio=config.TRAIN_RATIO,
        val_ratio=config.VAL_RATIO,
        test_ratio=config.TEST_RATIO,
    )
    eval_patients = test_patients if args.split == "test" else val_patients

    print(f"\nEvaluating on {len(eval_patients)} {args.split} patients "
          f"(whole-volume Dice + HD95 + IoU + Sensitivity + Specificity + "
          f"Precision, slices [{config.SLICE_START}, {config.SLICE_END}))\n")

    per_patient_results = []

    for patient_dir in tqdm(eval_patients, desc="Evaluating"):
        patient_id = os.path.basename(patient_dir)
        pred_volume = predict_volume(model, patient_dir, device)
        gt_volume = load_gt_volume(patient_dir)

        region_metrics = compute_region_metrics(pred_volume, gt_volume)
        per_patient_results.append({
            "patient_id": patient_id,
            **region_metrics,
        })

    # ── Aggregate ────────────────────────────────────────────────────────
    aggregate = {
        region: aggregate_region(per_patient_results, region)
        for region in ("WT", "TC", "ET")
    }

    print("\n" + "=" * 90)
    print(f"Whole-volume results ({args.split} split, n={len(eval_patients)})")
    print("=" * 90)
    for region in ("WT", "TC", "ET"):
        a = aggregate[region]
        print(f"  {region}:")
        print(f"    Dice        = {a['dice_mean']:.4f} +/- {a['dice_std']:.4f}")
        print(f"    HD95        = {a['hd95_mean']:.2f} +/- {a['hd95_std']:.2f} mm")
        print(f"    IoU         = {a['iou_mean']:.4f} +/- {a['iou_std']:.4f}")
        print(f"    Sensitivity = {a['sensitivity_mean']:.4f} +/- {a['sensitivity_std']:.4f}"
              f"  (excluded {a['sensitivity_n_excluded_nan']} NaN patients)")
        print(f"    Specificity = {a['specificity_mean']:.4f} +/- {a['specificity_std']:.4f}"
              f"  (excluded {a['specificity_n_excluded_nan']} NaN patients)")
        print(f"    Precision   = {a['precision_mean']:.4f} +/- {a['precision_std']:.4f}"
              f"  (excluded {a['precision_n_excluded_nan']} NaN patients)")
    print("=" * 90)

    # ── Save structured JSON ────────────────────────────────────────────
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(config.RESULTS_DIR, f"eval_{args.split}_{timestamp}.json")
    with open(out_path, "w") as f:
        json.dump({
            "checkpoint": args.checkpoint,
            "split": args.split,
            "n_patients": len(eval_patients),
            "slice_range": [config.SLICE_START, config.SLICE_END],
            "seed": config.SEED,
            "aggregate": aggregate,
            "per_patient": per_patient_results,
        }, f, indent=2)

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
