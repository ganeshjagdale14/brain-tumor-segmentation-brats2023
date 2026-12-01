# =============================================================================
# train.py
#
# Training loop for the 2D U-Net on BraTS 2023-GLI axial slices.
#   - Loss: Dice + cross-entropy (utils/losses.py)
#   - Checkpoint selection and early stopping on the validation WT Dice
#   - Full checkpoints (model, optimizer, scheduler, epoch) every 10 epochs,
#     so a run can be resumed with RESUME_FROM
#   - One JSON line per epoch in outputs/training_log.jsonl
# =============================================================================

import os
import json
import random
import time
from datetime import datetime

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

import config
from data.dataset import get_dataloaders
from models.unet2d import UNet2D
from utils.losses import DiceCELoss
from utils.metrics import compute_brats_metrics, MetricTracker
from utils.visualize import save_segmentation_overlay, save_training_plots


# -----------------------------------------------------------------------
# RESUME CONFIG -- set RESUME_FROM to a checkpoint to continue a run,
# e.g. os.path.join(config.CHECKPOINT_DIR, "checkpoint_epoch090.pth").
# None = train from scratch.
# -----------------------------------------------------------------------
RESUME_FROM = None
BEST_MODEL_PATH = os.path.join(config.CHECKPOINT_DIR, "best_model.pth")
RESUME_LR = 1.25e-05  # LR used when the checkpoint has no optimizer state
                       # (the LR of our run at epochs 88-91)
# -----------------------------------------------------------------------


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()

    total_loss = 0.0
    n_batches = len(loader)

    # mininterval limits how often tqdm redraws (avoids flooding Jupyter
    # output at high iteration rates).
    pbar = tqdm(loader, desc=f"Epoch {epoch:3d} [Train]", leave=False,
                mininterval=1.0, miniters=50)

    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss, dice_loss, ce_loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'dice': f"{dice_loss:.4f}",
            'ce': f"{ce_loss:.4f}"
        })

    return total_loss / n_batches


def validate_one_epoch(model, loader, criterion, device, epoch):
    """Fast slice-level Dice, used only for checkpoint selection.
    The test-set numbers come from evaluate.py (whole-volume metrics)."""
    model.eval()

    total_loss = 0.0
    tracker = MetricTracker()

    with torch.no_grad():
        pbar = tqdm(loader, desc=f"Epoch {epoch:3d} [Val]  ", leave=False,
                    mininterval=1.0, miniters=20)

        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss, _, _ = criterion(logits, labels)

            total_loss += loss.item()

            predictions = logits.argmax(dim=1)
            metrics = compute_brats_metrics(predictions, labels)
            tracker.update(metrics)
            tracker.update({'loss': loss.item()})

    avg_loss = total_loss / len(loader)
    avg_metrics = tracker.average()

    return avg_loss, avg_metrics


def save_sample_overlays(model, loader, device, epoch, n_samples=3):
    model.eval()
    saved = 0

    with torch.no_grad():
        for images, labels in loader:
            if saved >= n_samples:
                break

            images_dev = images.to(device)
            logits = model(images_dev)
            preds = logits.argmax(dim=1)

            img_np = images[0].cpu().numpy()
            gt_np = labels[0].cpu().numpy()
            pred_np = preds[0].cpu().numpy()

            save_segmentation_overlay(
                image=img_np,
                ground_truth=gt_np,
                prediction=pred_np,
                patient_id=f"epoch{epoch:03d}_sample{saved+1}",
                slice_idx=0,
                save_path=os.path.join(
                    config.OUTPUT_DIR,
                    f"overlay_epoch{epoch:03d}_sample{saved+1}.png"
                )
            )
            saved += 1


def log_epoch_json(log_path, record):
    """Append one epoch's metrics as a JSON line, so the log survives a
    crashed or interrupted run."""
    with open(log_path, "a") as f:
        f.write(json.dumps(record) + "\n")


def main():
    print("=" * 60)
    print("  2D U-Net Training - BraTS2023-GLI Brain Tumor Segmentation")
    print("=" * 60)

    set_seed(config.SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    print("\nLoading dataset...")
    train_loader, val_loader, test_patients = get_dataloaders()
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, "
          f"Test patients held out: {len(test_patients)}")

    print("\nInitialising model...")
    model = UNet2D(
        in_channels=config.IN_CHANNELS,
        num_classes=config.NUM_CLASSES,
        base_filters=config.BASE_FILTERS,
        depth=config.DEPTH
    ).to(device)

    print(f"Total trainable parameters: {model.count_parameters():,}")

    optimizer = optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        patience=config.LR_PATIENCE,
        factor=config.LR_FACTOR,
        min_lr=config.LR_MIN,
    )

    criterion = DiceCELoss(
        dice_weight=config.DICE_WEIGHT,
        ce_weight=config.CE_WEIGHT
    )

    history = {
        'train_loss': [],
        'val_loss': [],
        'val_dice_WT': [],
        'val_dice_TC': [],
        'val_dice_ET': [],
    }

    best_val_dice = 0.0
    no_improve = 0
    start_epoch = 1

    log_path = os.path.join(config.OUTPUT_DIR, "training_log.jsonl")

    # -----------------------------------------------------------------
    # RESUME LOGIC
    # -----------------------------------------------------------------
    if RESUME_FROM is not None:
        print(f"\nResuming from checkpoint: {RESUME_FROM}")
        ckpt = torch.load(RESUME_FROM, map_location=device, weights_only=False)

        model.load_state_dict(ckpt['model_state_dict'])
        start_epoch = ckpt['epoch'] + 1

        has_optim = 'optimizer_state' in ckpt or 'optimizer_state_dict' in ckpt
        has_sched = 'scheduler_state_dict' in ckpt

        if has_optim:
            key = 'optimizer_state' if 'optimizer_state' in ckpt else 'optimizer_state_dict'
            optimizer.load_state_dict(ckpt[key])
            print("  Optimizer state restored from checkpoint.")
        else:
            for g in optimizer.param_groups:
                g['lr'] = RESUME_LR
            print(f"  Periodic checkpoint has no optimizer state. Optimizer "
                  f"momentum reset (minor, self-corrects in a few epochs). "
                  f"LR set to {RESUME_LR:.2e}.")

        # IMPORTANT: the periodic checkpoint's own val_dice_WT is just THAT
        # epoch's dice, not the running best -- the true best only lives in
        # best_model.pth. Load it separately for correct scheduler/early-stop
        # state, falling back to the periodic checkpoint's value only if
        # best_model.pth is missing.
        if os.path.exists(BEST_MODEL_PATH):
            best_ckpt = torch.load(BEST_MODEL_PATH, map_location=device, weights_only=False)
            best_val_dice = best_ckpt.get('val_dice_WT', 0.0)
            best_epoch = best_ckpt.get('epoch', None)
            print(f"  True best loaded from best_model.pth: WT={best_val_dice:.4f} "
                  f"at epoch {best_epoch}.")
        else:
            best_val_dice = ckpt.get('val_dice_WT', 0.0)
            best_epoch = None
            print("  best_model.pth not found -- falling back to periodic "
                  "checkpoint's own dice value (likely NOT the true best).")

        if has_sched:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
            print("  Scheduler state restored from checkpoint.")
        else:
            # Best-effort reconstruction: tell the scheduler the TRUE best
            # metric seen so far, so it doesn't reduce LR prematurely or
            # miss a real improvement in the running max.
            scheduler.best = best_val_dice
            scheduler.num_bad_epochs = 0
            print(f"  Scheduler re-initialised with best={best_val_dice:.4f}, "
                  f"num_bad_epochs=0 (conservative -- may take slightly "
                  f"longer to reduce LR further than the true schedule would).")

        # Reconstruct early-stopping counter: epochs since the true best,
        # up to (but not including) the epoch we're about to re-run.
        if best_epoch is not None:
            no_improve = max(0, (start_epoch - 1) - best_epoch)
            print(f"  Early-stop counter reconstructed: {no_improve} epochs "
                  f"without improvement (best was epoch {best_epoch}, "
                  f"resuming at epoch {start_epoch}). Check this against "
                  f"config.EARLY_STOP_PATIENCE.")
        else:
            no_improve = 0

        print(f"  Resuming from epoch {start_epoch}, best_val_dice so far: {best_val_dice:.4f}\n")

    print(f"\nStarting training for {config.EPOCHS} epochs "
          f"(from epoch {start_epoch})...")
    print(f"Checkpoints will be saved to: {config.CHECKPOINT_DIR}")
    print(f"Plots and overlays will be saved to: {config.OUTPUT_DIR}")
    print(f"Per-epoch JSON log: {log_path}")
    print("-" * 60)

    for epoch in range(start_epoch, config.EPOCHS + 1):
        epoch_start = time.time()

        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)

        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch
        )

        val_loss, val_metrics = validate_one_epoch(
            model, val_loader, criterion, device, epoch
        )

        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]['lr']

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_dice_WT'].append(val_metrics.get('WT', 0.0))
        history['val_dice_TC'].append(val_metrics.get('TC', 0.0))
        history['val_dice_ET'].append(val_metrics.get('ET', 0.0))

        wt = val_metrics.get('WT', 0)
        tc = val_metrics.get('TC', 0)
        et = val_metrics.get('ET', 0)

        print(
            f"Epoch {epoch:3d}/{config.EPOCHS}  "
            f"| Train Loss: {train_loss:.4f}  "
            f"| Val Loss: {val_loss:.4f}  "
            f"| WT: {wt:.4f}  TC: {tc:.4f}  ET: {et:.4f}  "
            f"| LR: {current_lr:.2e}  "
            f"| Time: {epoch_time:.1f}s"
        )

        # Per-epoch JSON log
        log_epoch_json(log_path, {
            'epoch': epoch,
            'timestamp': datetime.now().isoformat(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_dice_WT': wt,
            'val_dice_TC': tc,
            'val_dice_ET': et,
            'lr': current_lr,
            'epoch_time_sec': epoch_time,
        })

        scheduler.step(wt)

        if wt > best_val_dice:
            best_val_dice = wt
            no_improve = 0

            checkpoint_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_dice_WT': wt,
                'val_dice_TC': tc,
                'val_dice_ET': et,
                'val_loss': val_loss,
                'config': {
                    'in_channels': config.IN_CHANNELS,
                    'num_classes': config.NUM_CLASSES,
                    'base_filters': config.BASE_FILTERS,
                    'depth': config.DEPTH,
                }
            }, checkpoint_path)

            print(f"  New best model saved (WT Dice: {wt:.4f})")
        else:
            no_improve += 1

        if epoch % 10 == 0:
            periodic_path = os.path.join(
                config.CHECKPOINT_DIR, f"checkpoint_epoch{epoch:03d}.pth"
            )
            # FULL state now, not just model+epoch+dice, so a crash after
            # this point never loses more than 9 epochs of optimizer/
            # scheduler progress again.
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_dice_WT': wt,
                'val_dice_TC': tc,
                'val_dice_ET': et,
            }, periodic_path)

        if epoch % 5 == 0:
            save_sample_overlays(model, val_loader, device, epoch)

        if no_improve >= config.EARLY_STOP_PATIENCE:
            print(f"\nEarly stopping: no improvement in WT Dice for "
                  f"{config.EARLY_STOP_PATIENCE} epochs.")
            break

    print("\n" + "=" * 60)
    print(f"Training complete!")
    print(f"Best Validation Whole Tumour Dice (slice-wise proxy): {best_val_dice:.4f}")
    print(f"Run evaluate.py on the saved checkpoint for whole-volume Dice + HD95 "
          f"on the held-out test split.")
    print("=" * 60)

    save_training_plots(history, save_dir=config.OUTPUT_DIR)

    print(f"\nBest model checkpoint: {config.CHECKPOINT_DIR}/best_model.pth")
    print(f"Training plots:        {config.OUTPUT_DIR}/training_curves.png")


if __name__ == "__main__":
    main()
