# =============================================================================
# utils/visualize.py  —  Segmentation overlays and training curves
# =============================================================================
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import config

COLORS = {0: [0,0,0], 1: [255,0,0], 2: [0,200,0], 3: [0,100,255]}
NAMES = {1: "NCR", 2: "SNFH / Edema", 3: "Enhancing Tumour"}

def label_to_rgb(lbl):
    rgb = np.zeros((*lbl.shape, 3), dtype=np.uint8)
    for c, col in COLORS.items():
        rgb[lbl == c] = col
    return rgb

def save_patch_overlay(img_patch, gt_patch, pred_patch, tag="", save_dir=None):
    save_dir = save_dir or config.OVERLAY_DIR
    os.makedirs(save_dir, exist_ok=True)
    mid    = img_patch.shape[1] // 2
    t2f    = img_patch[2, mid]
    t1c    = img_patch[0, mid]
    gt_sl  = gt_patch[mid]
    pr_sl  = pred_patch[mid]
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f"Patch mid-slice  |  {tag}", fontsize=11, fontweight='bold')
    for ax, img, title in zip(axes[:2], [t2f, t1c], ["T2f / FLAIR", "T1c (contrast)"]):
        ax.imshow(img, cmap='gray', vmin=-3, vmax=3)
        ax.set_title(title, fontsize=10); ax.axis('off')
    for ax, lbl, title in zip(axes[2:], [gt_sl, pr_sl], ["Ground Truth", "Prediction"]):
        ax.imshow(t2f, cmap='gray', vmin=-3, vmax=3)
        ax.imshow(label_to_rgb(lbl), alpha=0.5)
        ax.set_title(title, fontsize=10); ax.axis('off')
    patches = [mpatches.Patch(color=np.array(COLORS[c])/255, label=NAMES[c]) for c in [1,2,3]]
    fig.legend(handles=patches, loc='lower center', ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.06))
    plt.tight_layout()
    path = os.path.join(save_dir, f"overlay_{tag}.png")
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"  Overlay → {path}")

def save_training_plots(history, save_dir=None):
    save_dir = save_dir or config.OUTPUT_DIR
    epochs   = list(range(1, len(history['train_loss']) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("3D U-Net Training — BraTS 2023 GLI", fontsize=12, fontweight='bold')
    ax1.plot(epochs, history['train_loss'], label='Train', color='steelblue', lw=2)
    ax1.plot(epochs, history['val_loss'],   label='Val',   color='coral',     lw=2, ls='--')
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss (Dice + CE)")
    ax1.set_title("Loss curves"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot(epochs, history['val_WT'], label='WT', color='green',  lw=2)
    ax2.plot(epochs, history['val_TC'], label='TC', color='orange', lw=2)
    ax2.plot(epochs, history['val_ET'], label='ET', color='red',    lw=2)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Dice Score")
    ax2.set_title("Validation Dice — WT / TC / ET")
    ax2.set_ylim(0, 1); ax2.legend(); ax2.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f"Training curves → {path}")
