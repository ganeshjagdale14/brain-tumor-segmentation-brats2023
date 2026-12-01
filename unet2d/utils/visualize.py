# =============================================================================
# utils/visualize.py
#
# save_segmentation_overlay: saves a 3-panel PNG (input slice, ground truth
# overlay, prediction overlay) for qualitative inspection during/after
# training.
# save_training_plots: saves loss + validation Dice curves at the end of
# training.
# =============================================================================

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless-safe backend, no display required
import matplotlib.pyplot as plt


def _normalize_for_display(channel):
    ch = channel - channel.min()
    max_val = ch.max()
    if max_val > 0:
        ch = ch / max_val
    return ch


def save_segmentation_overlay(image, ground_truth, prediction, patient_id,
                               slice_idx, save_path, display_channel=0):
    """
    Args:
        image: (C, H, W) numpy array, e.g. the 4-modality stack for one slice
        ground_truth: (H, W) int array, class indices 0-3
        prediction: (H, W) int array, class indices 0-3
        patient_id: string, used in the figure title
        slice_idx: int, used in the figure title
        save_path: full path to save the .png to
        display_channel: which modality channel to show as the grayscale
                          background (default 0 = FLAIR/t2f in this project's
                          channel ordering)
    """
    if hasattr(image, "numpy"):
        image = image.numpy()
    if hasattr(ground_truth, "numpy"):
        ground_truth = ground_truth.numpy()
    if hasattr(prediction, "numpy"):
        prediction = prediction.numpy()

    base = _normalize_for_display(image[display_channel])

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(base, cmap="gray")
    axes[0].set_title("Input")
    axes[0].axis("off")

    axes[1].imshow(base, cmap="gray")
    gt_masked = np.ma.masked_where(ground_truth == 0, ground_truth)
    axes[1].imshow(gt_masked, cmap="jet", alpha=0.5, vmin=0, vmax=3)
    axes[1].set_title("Ground Truth")
    axes[1].axis("off")

    axes[2].imshow(base, cmap="gray")
    pred_masked = np.ma.masked_where(prediction == 0, prediction)
    axes[2].imshow(pred_masked, cmap="jet", alpha=0.5, vmin=0, vmax=3)
    axes[2].set_title("Prediction")
    axes[2].axis("off")

    fig.suptitle(f"{patient_id} — slice {slice_idx}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close(fig)


def save_training_plots(history, save_dir):
    """
    Args:
        history: dict with keys 'train_loss', 'val_loss', 'val_dice_WT',
                 'val_dice_TC', 'val_dice_ET' -> lists of per-epoch values
        save_dir: directory to save training_curves.png into
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(history["train_loss"], label="Train")
    axes[0].plot(history["val_loss"], label="Val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history["val_dice_WT"], label="WT")
    axes[1].plot(history["val_dice_TC"], label="TC")
    axes[1].plot(history["val_dice_ET"], label="ET")
    axes[1].set_title("Validation Dice (2D slice-wise proxy)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f"Saved training curves: {out_path}")
