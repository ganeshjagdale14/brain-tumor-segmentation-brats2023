"""
Training curves of the 2D U-Net.

The loss was only logged for epochs 1-4 and 63-96 (the notebook output of
the epochs in between was lost), so the loss panel shows the logged epochs
with a visible gap and nothing is interpolated. The validation Dice panel
also uses the values stored in the periodic checkpoints (every 10 epochs).
"""

import os
import json
import glob

import numpy as np
import torch
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RECOVERED_LOG = os.path.join(PROJECT_ROOT, "outputs", "training_log_recovered.jsonl")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "outputs", "checkpoints")
SAVE_PATH = os.path.join(PROJECT_ROOT, "outputs", "training_curves_v2.png")


def load_recovered_history(log_path):
    history = {}
    with open(log_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            history[rec["epoch"]] = rec
    return history


def load_checkpoint_dice(checkpoint_dir):
    """Periodic checkpoints only have val_dice_WT/TC/ET, no loss."""
    dice_points = {}
    for path in glob.glob(os.path.join(checkpoint_dir, "checkpoint_epoch*.pth")):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        epoch = ckpt.get("epoch")
        if epoch is None:
            continue
        dice_points[epoch] = {
            "val_dice_WT": ckpt.get("val_dice_WT"),
            "val_dice_TC": ckpt.get("val_dice_TC"),
            "val_dice_ET": ckpt.get("val_dice_ET"),
        }
    return dice_points


def build_series(history, dice_extra, max_epoch):
    """Returns epoch-indexed arrays with np.nan for missing epochs, so
    matplotlib breaks the line instead of connecting across the gap."""
    epochs = np.arange(1, max_epoch + 1)
    train_loss = np.full(max_epoch, np.nan)
    val_loss = np.full(max_epoch, np.nan)
    wt = np.full(max_epoch, np.nan)
    tc = np.full(max_epoch, np.nan)
    et = np.full(max_epoch, np.nan)

    for e, rec in history.items():
        idx = e - 1
        if 0 <= idx < max_epoch:
            train_loss[idx] = rec.get("train_loss", np.nan)
            val_loss[idx] = rec.get("val_loss", np.nan)
            wt[idx] = rec.get("val_dice_WT", np.nan)
            tc[idx] = rec.get("val_dice_TC", np.nan)
            et[idx] = rec.get("val_dice_ET", np.nan)

    # fill in Dice-only points from periodic checkpoints where the main
    # history doesn't already have that epoch
    for e, rec in dice_extra.items():
        idx = e - 1
        if 0 <= idx < max_epoch and np.isnan(wt[idx]):
            wt[idx] = rec["val_dice_WT"]
            tc[idx] = rec["val_dice_TC"]
            et[idx] = rec["val_dice_ET"]

    return epochs, train_loss, val_loss, wt, tc, et


def plot_training_curves():
    history = load_recovered_history(RECOVERED_LOG)
    dice_extra = load_checkpoint_dice(CHECKPOINT_DIR)
    max_epoch = max(history.keys())

    epochs, train_loss, val_loss, wt, tc, et = build_series(history, dice_extra, max_epoch)

    n_missing_loss = int(np.sum(np.isnan(train_loss)))
    n_missing_dice = int(np.sum(np.isnan(wt)))
    print(f"Epochs with no loss data: {n_missing_loss} / {max_epoch}")
    print(f"Epochs with no Dice data: {n_missing_dice} / {max_epoch} "
          f"(after filling from periodic checkpoints)")

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))

    # NaN-aware plotting: matplotlib automatically breaks the line at NaN,
    # so real gaps show as gaps rather than being interpolated over.
    axes[0].plot(epochs, train_loss, label="Train", color="#1f77b4", linewidth=2, marker="o", markersize=3)
    axes[0].plot(epochs, val_loss, label="Val", color="#ff7f0e", linewidth=2, linestyle="--", marker="o", markersize=3)
    axes[0].set_title("Loss curves", fontsize=13)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (Dice + CE)")
    axes[0].legend(frameon=True)
    if n_missing_loss > 0:
        axes[0].text(
            0.5, 0.95, f"({n_missing_loss} epochs missing — not recorded in source logs)",
            transform=axes[0].transAxes, ha="center", va="top",
            fontsize=8, style="italic", color="gray",
        )

    axes[1].plot(epochs, wt, label="WT", color="green", linewidth=2, marker="o", markersize=3)
    axes[1].plot(epochs, tc, label="TC", color="orange", linewidth=2, marker="o", markersize=3)
    axes[1].plot(epochs, et, label="ET", color="red", linewidth=2, marker="o", markersize=3)
    axes[1].set_title("Validation Dice — WT / TC / ET", fontsize=13)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice Score")
    axes[1].set_ylim(0, 1.0)
    axes[1].legend(frameon=True, loc="lower right")

    fig.suptitle("2D U-Net Training — BraTS 2023 GLI  (RTX 5090)", fontsize=15, fontweight="bold")
    plt.tight_layout()
    fig.savefig(SAVE_PATH, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {SAVE_PATH}")
    plt.show()
    return fig


if __name__ == "__main__":
    plot_training_curves()
