# =============================================================================
# predict.py
#
# Inference on a single BraTS 2023-GLI patient with a trained checkpoint.
# Saves the predicted label map (NIfTI, labels 0-3) and overlay images.
# Only slices SLICE_START:SLICE_END (the training range) are predicted; the
# remaining slices are set to background. For test-set metrics, use
# evaluate.py.
#
# Usage:
#   python predict.py --patient_dir /path/to/BraTS-GLI-00001-000
# =============================================================================

import os
import argparse

import numpy as np
import nibabel as nib
import torch

import config
from models.unet2d import UNet2D
from data.dataset import load_nii, zscore_normalise, get_modality_path, get_seg_path
from utils.metrics import compute_brats_metrics, MetricTracker
from utils.visualize import save_segmentation_overlay


def predict_patient(patient_dir, checkpoint_path, device):
    """Run full 3D prediction on one patient by processing each 2D slice
    within the trained slice range [SLICE_START, SLICE_END).

    Returns:
        pred_volume: (H, W, D) int numpy array. Slices outside the trained
                     range are left as background (0).
        gt_volume:   (H, W, D) int numpy array, or None if no ground truth
        tracker:     MetricTracker over the trained slice range, or None
    """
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

    best_dice = checkpoint.get('val_dice_WT', 'N/A')
    print(f"Model loaded (best validation WT Dice during training: {best_dice})")

    print(f"\nLoading MRI volumes for: {os.path.basename(patient_dir)}")
    flair = zscore_normalise(load_nii(get_modality_path(patient_dir, "flair")))
    t1 = zscore_normalise(load_nii(get_modality_path(patient_dir, "t1")))
    t1ce = zscore_normalise(load_nii(get_modality_path(patient_dir, "t1ce")))
    t2 = zscore_normalise(load_nii(get_modality_path(patient_dir, "t2")))

    H, W, D = flair.shape
    print(f"Volume shape: {H} x {W} x {D} voxels")

    seg_path = get_seg_path(patient_dir)
    has_gt = os.path.exists(seg_path)
    gt_volume = None

    if has_gt:
        gt_volume = load_nii(seg_path).astype(np.int64)
        gt_volume[gt_volume == 4] = 3  # defensive no-op, see data/dataset.py header
        print("Ground truth segmentation found -- Dice scores will be computed.")
    else:
        print("No ground truth found -- skipping Dice computation.")

    print(f"\nRunning inference on trained slice range "
          f"[{config.SLICE_START}, {config.SLICE_END})...")

    pred_volume = np.zeros((H, W, D), dtype=np.int64)
    tracker = MetricTracker() if has_gt else None

    with torch.no_grad():
        for s in range(config.SLICE_START, config.SLICE_END):
            image_slice = np.stack([
                flair[:, :, s],
                t1[:, :, s],
                t1ce[:, :, s],
                t2[:, :, s],
            ], axis=0)

            tensor = torch.FloatTensor(image_slice).unsqueeze(0).to(device)

            logits = model(tensor)
            pred = logits.argmax(dim=1).squeeze(0)

            pred_volume[:, :, s] = pred.cpu().numpy()

            if has_gt:
                gt_slice = torch.LongTensor(gt_volume[:, :, s])
                metrics = compute_brats_metrics(pred.cpu(), gt_slice)
                tracker.update(metrics)

    return pred_volume, gt_volume, tracker


def save_prediction_nifti(pred_volume, reference_nii_path, save_path):
    """Save the predicted segmentation as a .nii.gz file, using the header
    (voxel spacing, affine) from one of the input modality files.

    No label remap needed on the way out: internal class index 3 already
    equals BraTS2023-GLI's native ET label (3).
    """
    ref_img = nib.load(reference_nii_path)

    pred_img = nib.Nifti1Image(
        pred_volume.astype(np.int16),
        affine=ref_img.affine,
        header=ref_img.header
    )
    nib.save(pred_img, save_path)
    print(f"Saved prediction NIfTI: {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run inference on a single BraTS2023-GLI patient"
    )
    parser.add_argument("--patient_dir", type=str, required=True,
                         help="Path to patient folder, e.g. .../BraTS-GLI-00001-000")
    parser.add_argument("--checkpoint", type=str,
                         default=os.path.join(config.CHECKPOINT_DIR, "best_model.pth"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    pred_volume, gt_volume, tracker = predict_patient(
        args.patient_dir, args.checkpoint, device
    )

    patient_id = os.path.basename(args.patient_dir)

    if tracker is not None:
        avg = tracker.average()
        print("\n" + "=" * 40)
        print(f"Results for {patient_id} (slice-level Dice; see evaluate.py for whole-volume metrics)")
        print("=" * 40)
        print(f"  Whole Tumour (WT) Dice: {avg.get('WT', 0):.4f}")
        print(f"  Tumour Core  (TC) Dice: {avg.get('TC', 0):.4f}")
        print(f"  Enhancing    (ET) Dice: {avg.get('ET', 0):.4f}")
        print("=" * 40)

    ref_path = get_modality_path(args.patient_dir, "flair")
    nifti_out = os.path.join(config.OUTPUT_DIR, f"{patient_id}_prediction.nii.gz")
    save_prediction_nifti(pred_volume, ref_path, nifti_out)

    print("\nSaving overlay images...")

    def load_norm(modality):
        vol = load_nii(get_modality_path(args.patient_dir, modality))
        return (vol - vol.mean()) / (vol.std() + 1e-8)

    flair_vol = load_norm("flair")
    t1ce_vol = load_norm("t1ce")
    t1_vol = load_norm("t1")
    t2_vol = load_norm("t2")

    slice_indices = np.linspace(config.SLICE_START, config.SLICE_END - 1, 5, dtype=int)

    for s in slice_indices:
        img_4ch = np.stack([
            flair_vol[:, :, s],
            t1_vol[:, :, s],
            t1ce_vol[:, :, s],
            t2_vol[:, :, s],
        ], axis=0)

        gt_sl = gt_volume[:, :, s] if gt_volume is not None else np.zeros_like(pred_volume[:, :, s])
        pred_sl = pred_volume[:, :, s]

        save_segmentation_overlay(
            image=img_4ch,
            ground_truth=gt_sl,
            prediction=pred_sl,
            patient_id=patient_id,
            slice_idx=int(s),
            save_path=os.path.join(
                config.OUTPUT_DIR, f"{patient_id}_overlay_slice{s:03d}.png"
            )
        )

    print(f"\nAll outputs saved to: {config.OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
