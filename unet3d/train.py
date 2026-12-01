# =============================================================================
# train.py  —  3D U-Net training on BraTS 2023-GLI
#
# The training loop only tracks WT/TC/ET Dice on random training/validation
# patches, which is enough for early stopping and checkpoint selection.
# HD95, IoU, sensitivity, specificity and precision need whole-volume
# (sliding-window) predictions, so they are computed by evaluate.py on the
# held-out test split after training.
# =============================================================================

import os
import gc
import json
import time
import random
import argparse

import numpy as np
import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

import config
from data.dataset import get_dataloaders
from models.unet3d import UNet3D
from utils.losses import DiceCELoss3D
from utils.metrics import compute_brats_metrics, MetricTracker
from utils.visualize import save_patch_overlay, save_training_plots


# ─────────────────────────────────────────────────────────────────────────────
# Setup helpers
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def print_gpu_status(label=""):
    if not torch.cuda.is_available():
        return
    alloc = torch.cuda.memory_allocated()  / 1e9
    resrv = torch.cuda.memory_reserved()   / 1e9
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    bar   = int(alloc / total * 20)
    print(f"  VRAM [{label}]: {alloc:.1f} GB alloc  "
          f"{resrv:.1f} GB reserved  /  {total:.1f} GB total  "
          f"[{'█'*bar}{'░'*(20-bar)}]")


def log_epoch_jsonl(path, record):
    """Append one epoch's record to a JSONL log (written to disk at once, so
    it survives an interrupted run)."""
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────────────────────────────────────

def save_checkpoint(model, optimizer, scheduler, scaler, epoch,
                    history, best_dice, path):
    torch.save({
        'epoch':     epoch,
        'model':     model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'scaler':    scaler.state_dict(),
        'history':   history,
        'best_dice': best_dice,
        'config': {
            'in_channels':  config.IN_CHANNELS,
            'num_classes':  config.NUM_CLASSES,
            'base_filters': config.BASE_FILTERS,
            'depth':        config.DEPTH,
        }
    }, path)


def load_checkpoint(path, model, optimizer, scheduler, scaler, device):
    """Load checkpoint and return (start_epoch, history, best_dice)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    scheduler.load_state_dict(ckpt['scheduler'])
    scaler.load_state_dict(ckpt['scaler'])
    print(f"  Resumed from epoch {ckpt['epoch']}  "
          f"(best WT Dice: {ckpt['best_dice']:.4f})")
    return ckpt['epoch'], ckpt['history'], ckpt['best_dice']


# ─────────────────────────────────────────────────────────────────────────────
# Training epoch
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion,
                    scaler, device, epoch):
    model.train()
    tracker = MetricTracker()

    # mininterval=1.0 limits tqdm redraws (frequent updates can overload
    # Jupyter's output rate limit).
    pbar = tqdm(loader, desc=f"Ep {epoch:3d} [Train]",
                leave=False, ncols=95, mininterval=config.TQDM_MININTERVAL)

    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=config.USE_AMP):
            logits = model(images)
            loss, dice_v, ce_v = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            preds = logits.argmax(dim=1)
        metrics = compute_brats_metrics(preds.detach(), labels.detach())
        tracker.update(metrics, loss.item())

        pbar.set_postfix({
            'loss': f"{loss.item():.3f}",
            'dice': f"{dice_v:.3f}",
            'WT':   f"{metrics['WT']:.3f}"
        })

        del images, labels, logits, loss, preds

    return tracker.average()


# ─────────────────────────────────────────────────────────────────────────────
# Validation epoch
# ─────────────────────────────────────────────────────────────────────────────

def validate_one_epoch(model, loader, criterion, device, epoch,
                       save_overlay=False, overlay_tag=""):
    model.eval()
    tracker   = MetricTracker()
    saved_img = False

    with torch.no_grad():
        pbar = tqdm(loader, desc=f"Ep {epoch:3d} [Val]  ",
                    leave=False, ncols=95, mininterval=config.TQDM_MININTERVAL)

        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with autocast(enabled=config.USE_AMP):
                logits = model(images)
                loss, _, _ = criterion(logits, labels)

            preds   = logits.argmax(dim=1)
            metrics = compute_brats_metrics(preds, labels)
            tracker.update(metrics, loss.item())

            if save_overlay and not saved_img:
                save_patch_overlay(
                    img_patch  = images[0].cpu().numpy(),
                    gt_patch   = labels[0].cpu().numpy(),
                    pred_patch = preds[0].cpu().numpy(),
                    tag        = overlay_tag
                )
                saved_img = True

            del images, labels, logits, preds

    return tracker.average()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true",
                        help="Ignore any existing checkpoint and start from "
                             "epoch 1. Use this only if you really want to "
                             "discard prior progress — normal re-runs after "
                             "stopping training should NOT pass this flag.")
    parser.add_argument("--resume-from", type=str, default=None,
                        help="Resume from a specific checkpoint path instead "
                             "of the default outputs/checkpoints/latest_checkpoint.pth "
                             "(e.g. to resume from a periodic archival checkpoint "
                             "or best_model.pth instead of the latest one).")
    args = parser.parse_args()

    print("=" * 68)
    print("  3D U-Net  —  BraTS 2023 GLI  (GPU / AMP)")
    print("=" * 68)

    set_seed(config.SEED)

    if not torch.cuda.is_available():
        print("\n⚠  CUDA not found — falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device("cuda")
        gpu    = torch.cuda.get_device_properties(0)
        print(f"\nGPU : {gpu.name}")
        print(f"VRAM: {gpu.total_memory / 1e9:.1f} GB")

    torch.backends.cudnn.benchmark = True

    # ── Data ──────────────────────────────────────────────────────────────
    train_loader, val_loader = get_dataloaders()
    print(f"\nTrain batches: {len(train_loader)}  |  Val batches: {len(val_loader)}")

    # ── Model ─────────────────────────────────────────────────────────────
    print("\n── Model ────────────────────────────────────────────────────────")
    model = UNet3D().to(device)
    print(f"  Parameters : {model.count_parameters():,}")
    print(f"  Patch size : {config.PATCH_SIZE}")
    print(f"  Batch size : {config.BATCH_SIZE}")
    print(f"  Epochs     : {config.EPOCHS}  (early-stop patience {config.EARLY_STOP_PATIENCE})")
    print(f"  AMP        : {'ON (FP16)' if config.USE_AMP else 'OFF (FP32)'}")
    print_gpu_status("model loaded")

    # ── Optimizer / Scheduler / Scaler / Loss ────────────────────────────
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max',
        patience=config.LR_PATIENCE,
        factor=config.LR_FACTOR,
        min_lr=config.LR_MIN
        # NOTE: do not pass verbose=True here — breaks on PyTorch 2.4+.
    )
    scaler    = GradScaler(enabled=config.USE_AMP)
    criterion = DiceCELoss3D()

    # ── History + state ───────────────────────────────────────────────────
    history = {
        'train_loss': [], 'val_loss': [],
        'val_WT': [],     'val_TC': [],  'val_ET': [],
    }
    best_val_wt = 0.0
    no_improve  = 0
    start_epoch = 1

    log_path = os.path.join(config.LOG_DIR, "stage2_3dunet_training_log.jsonl")

    # ── Auto-resume ───────────────────────────────────────────────────────
    # Every epoch the full state (model, optimizer, scheduler, AMP scaler,
    # epoch, history, best Dice) is saved to latest_checkpoint.pth. If that
    # file exists, training resumes from it automatically, so a run can be
    # stopped and continued later by running `python train.py` again.
    #
    # --fresh          : ignore any existing checkpoint, start at epoch 1
    # --resume-from X  : resume from a specific checkpoint file instead of
    #                    latest_checkpoint.pth (e.g. an archival
    #                    checkpoint_epoch040.pth, or best_model.pth)
    latest_ckpt = os.path.join(config.CHECKPOINT_DIR, "latest_checkpoint.pth")
    resume_ckpt = args.resume_from if args.resume_from else latest_ckpt

    if args.fresh:
        print("\n── --fresh passed: starting from epoch 1, ignoring any "
              "existing checkpoint ──")
    elif os.path.exists(resume_ckpt):
        print(f"\n── Resuming: {resume_ckpt}")
        start_epoch, history, best_val_wt = load_checkpoint(
            resume_ckpt, model, optimizer, scheduler, scaler, device
        )
        start_epoch += 1
        no_improve   = 0
        if start_epoch > config.EPOCHS:
            print(f"\n  Checkpoint is already at epoch {start_epoch - 1}, "
                  f"which meets or exceeds config.EPOCHS={config.EPOCHS}.")
            print("  Nothing to resume — raise config.EPOCHS if you want to "
                  "train further, or run evaluate.py on the existing model.")
            return
    else:
        if args.resume_from:
            print(f"\n  ⚠ --resume-from checkpoint not found: {resume_ckpt}")
            print("  Starting from epoch 1 instead.")
        else:
            print(f"\n  No existing checkpoint at {latest_ckpt} — starting "
                  f"from epoch 1.")

    # ── Training loop ─────────────────────────────────────────────────────
    print(f"\n── Training  (epochs {start_epoch} → {config.EPOCHS}) ────────────────────────────")
    print(f"   Checkpoints : {config.CHECKPOINT_DIR}/")
    print(f"   Overlays    : {config.OVERLAY_DIR}/")
    print(f"   JSONL log   : {log_path}")
    print("   To stop safely: interrupt the kernel / cell any time AFTER an")
    print("   epoch's '─' separator line has printed. Progress up to the last")
    print("   completed epoch is saved — just re-run this script later to")
    print("   resume automatically from where you left off.")
    print("─" * 68)

    completed_normally = True

    try:
        for epoch in range(start_epoch, config.EPOCHS + 1):
            t0 = time.time()

            train_avg = train_one_epoch(
                model, train_loader, optimizer, criterion,
                scaler, device, epoch
            )

            do_overlay = (epoch % config.OVERLAY_EVERY_N == 0)
            val_avg = validate_one_epoch(
                model, val_loader, criterion, device, epoch,
                save_overlay = do_overlay,
                overlay_tag  = f"epoch{epoch:03d}"
            )

            elapsed = time.time() - t0
            wt, tc, et = val_avg['WT'], val_avg['TC'], val_avg['ET']
            lr = optimizer.param_groups[0]['lr']

            history['train_loss'].append(train_avg['loss'])
            history['val_loss'].append(val_avg['loss'])
            history['val_WT'].append(wt)
            history['val_TC'].append(tc)
            history['val_ET'].append(et)

            print(
                f"Ep {epoch:3d}/{config.EPOCHS}  "
                f"│ Tr {train_avg['loss']:.4f}  "
                f"│ Val {val_avg['loss']:.4f}  "
                f"│ WT {wt:.4f}  TC {tc:.4f}  ET {et:.4f}  "
                f"│ LR {lr:.2e}  "
                f"│ {elapsed:.1f}s"
            )
            print_gpu_status(f"ep {epoch}")

            log_epoch_jsonl(log_path, {
                "epoch": epoch, "train_loss": train_avg['loss'],
                "val_loss": val_avg['loss'], "val_WT": wt, "val_TC": tc,
                "val_ET": et, "lr": lr, "elapsed_sec": elapsed,
            })

            # ── LR step ────────────────────────────────────────────────
            scheduler.step(wt)

            # ── Always save latest (this is the resume checkpoint) ──────
            save_checkpoint(model, optimizer, scheduler, scaler,
                            epoch, history, best_val_wt, latest_ckpt)

            # ── Periodic full-state archival checkpoint ──────────────────
            if epoch % config.CHECKPOINT_EVERY_N == 0:
                periodic_path = os.path.join(
                    config.CHECKPOINT_DIR, f"checkpoint_epoch{epoch:03d}.pth"
                )
                save_checkpoint(model, optimizer, scheduler, scaler,
                                epoch, history, best_val_wt, periodic_path)

            # ── Save best ──────────────────────────────────────────────
            if wt > best_val_wt:
                best_val_wt = wt
                no_improve  = 0
                best_path   = os.path.join(config.CHECKPOINT_DIR, "best_model.pth")
                save_checkpoint(model, optimizer, scheduler, scaler,
                                epoch, history, best_val_wt, best_path)
                print(f"  ✓ Best model saved  (WT Dice: {wt:.4f})")
            else:
                no_improve += 1
                print(f"  No improvement ({no_improve}/{config.EARLY_STOP_PATIENCE})")

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print("─" * 68)

            if no_improve >= config.EARLY_STOP_PATIENCE:
                print(f"\nEarly stopping at epoch {epoch}.")
                break

    except KeyboardInterrupt:
        completed_normally = False
        print("\n" + "=" * 68)
        print("  Training interrupted by user.")
        print(f"  The last FULLY COMPLETED epoch's state (model, optimizer,")
        print(f"  scheduler, AMP scaler, history, best Dice so far) is saved at:")
        print(f"    {latest_ckpt}")
        print("  To resume later: just re-run `python train.py` (or re-run")
        print("  this notebook cell) — it will pick up automatically from the")
        print("  next epoch. No flags needed.")
        print("=" * 68)

    if not completed_normally:
        return

    # ── Final summary ─────────────────────────────────────────────────────
    print("\n" + "=" * 68)
    print(f"Training complete.  Best Validation WT Dice: {best_val_wt:.4f}")
    print("=" * 68)
    save_training_plots(history)
    print(f"\nBest checkpoint : {config.CHECKPOINT_DIR}/best_model.pth")
    print(f"Training curves : {config.OUTPUT_DIR}/training_curves.png")
    print("\nNext: run evaluate.py for whole-volume Dice/HD95/IoU/Sens/Spec/Precision")
    print("on the held-out test split (not touched by this training run).")


if __name__ == "__main__":
    main()
