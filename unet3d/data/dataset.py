# =============================================================================
# data/dataset.py  —  BraTS 2023-GLI patch dataset for the 3D U-Net
#
# get_patient_splits() makes the fixed-seed 70/15/15 train/val/test split.
# The test split is not used during training; evaluate.py reports on it.
# =============================================================================

import os
import glob
import json
import random

import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

import config


# ─────────────────────────────────────────────────────────────────────────────
# Low-level helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_volume(filepath):
    """Load a NIfTI .nii.gz file → float32 numpy array (H, W, D)."""
    img  = nib.load(filepath)
    data = np.asarray(img.dataobj, dtype=np.float32)
    return data


def zscore_normalise(volume):
    """Z-score normalise within the brain mask (non-zero voxels)."""
    mask = volume > 0
    if mask.sum() == 0:
        return volume
    mu  = volume[mask].mean()
    std = volume[mask].std()
    if std < 1e-8:
        return volume - mu
    out       = np.zeros_like(volume)
    out[mask] = (volume[mask] - mu) / std
    return out


def remap_seg(seg):
    """Remap BraTS 2023 GLI labels to contiguous 0–3.

    BraTS 2023 GLI already uses labels {0,1,2,3} with ET=3, so this is a
    no-op here. For older BraTS data (ET=4), uncomment the remap below.
    """
    out = seg.copy().astype(np.int64)
    # Uncomment only for pre-2023 BraTS data (ET stored as label 4):
    # out[seg == 4] = 3
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Patient discovery
# ─────────────────────────────────────────────────────────────────────────────

def discover_patients(data_root, max_patients=1251):
    """Find all valid BraTS 2023 GLI patient directories."""
    pattern  = os.path.join(data_root, "BraTS-GLI-*")
    all_dirs = sorted(glob.glob(pattern))

    if len(all_dirs) == 0:
        raise FileNotFoundError(
            f"\nNo 'BraTS-GLI-*' folders found in:\n  {data_root}\n"
            f"Check that DATA_ROOT in config.py points to the correct folder.\n"
            f"Expected folder names like: BraTS-GLI-00000-000"
        )

    print(f"Found {len(all_dirs)} total patient directories.")

    valid, skipped = [], 0
    for pdir in all_dirs:
        if len(valid) >= max_patients:
            break
        pid   = os.path.basename(pdir)
        files = [os.path.join(pdir, f"{pid}-{m}.nii.gz")
                 for m in config.MODALITY_SUFFIXES + [config.SEG_SUFFIX]]
        if all(os.path.exists(f) for f in files):
            valid.append(pdir)
        else:
            skipped += 1

    print(f"Valid patients (all 5 files present): {len(valid)}")
    if skipped:
        print(f"Skipped (incomplete):                 {skipped}")
    return valid


# ─────────────────────────────────────────────────────────────────────────────
# Train / Val / Test split — cached to disk for reproducibility across runs
# ─────────────────────────────────────────────────────────────────────────────

def get_patient_splits():
    """Return (train_dirs, val_dirs, test_dirs), cached in config.SPLIT_JSON.

    Test set is held out entirely from training (never used for checkpoint
    selection or early stopping) — only evaluate.py touches it. If a split
    file already exists it is reloaded rather than regenerated, so the
    split stays identical across resumed training sessions.
    """
    if os.path.exists(config.SPLIT_JSON):
        with open(config.SPLIT_JSON, "r") as f:
            ids = json.load(f)
        print(f"Loaded cached split from {config.SPLIT_JSON}")
        to_dir = lambda pid: os.path.join(config.DATA_ROOT, pid)
        train_dirs = [to_dir(p) for p in ids["train"]]
        val_dirs   = [to_dir(p) for p in ids["val"]]
        test_dirs  = [to_dir(p) for p in ids["test"]]
        return train_dirs, val_dirs, test_dirs

    all_pts = discover_patients(config.DATA_ROOT, config.MAX_PATIENTS)

    train_dirs, rest_dirs = train_test_split(
        all_pts, train_size=config.TRAIN_RATIO,
        random_state=config.SEED, shuffle=True
    )
    rel_val = config.VAL_RATIO / (config.VAL_RATIO + config.TEST_RATIO)
    val_dirs, test_dirs = train_test_split(
        rest_dirs, train_size=rel_val,
        random_state=config.SEED, shuffle=True
    )

    ids = {
        "train": [os.path.basename(p) for p in train_dirs],
        "val":   [os.path.basename(p) for p in val_dirs],
        "test":  [os.path.basename(p) for p in test_dirs],
    }
    os.makedirs(os.path.dirname(config.SPLIT_JSON), exist_ok=True)
    with open(config.SPLIT_JSON, "w") as f:
        json.dump(ids, f, indent=2)
    print(f"Saved new split → {config.SPLIT_JSON}")
    print(f"  Train: {len(train_dirs)}  |  Val: {len(val_dirs)}  |  Test: {len(test_dirs)}")

    return train_dirs, val_dirs, test_dirs


# ─────────────────────────────────────────────────────────────────────────────
# Patch extraction with foreground oversampling
# ─────────────────────────────────────────────────────────────────────────────

def extract_patch(image, label, patch_size, fg_coords=None):
    """Extract one 3D patch with optional foreground-centred sampling."""
    pd, ph, pw = patch_size
    _, H, W, D = image.shape

    use_fg = (fg_coords is not None and len(fg_coords) > 0
              and random.random() < config.FOREGROUND_RATIO)

    if use_fg:
        idx        = random.randint(0, len(fg_coords) - 1)
        ch, cw, cd = fg_coords[idx]
    else:
        ch = random.randint(ph // 2, max(ph // 2, H - ph // 2 - 1))
        cw = random.randint(pw // 2, max(pw // 2, W - pw // 2 - 1))
        cd = random.randint(pd // 2, max(pd // 2, D - pd // 2 - 1))

    h0 = max(0, int(ch) - ph // 2);  h1 = h0 + ph
    w0 = max(0, int(cw) - pw // 2);  w1 = w0 + pw
    d0 = max(0, int(cd) - pd // 2);  d1 = d0 + pd

    if h1 > H: h0, h1 = H - ph, H
    if w1 > W: w0, w1 = W - pw, W
    if d1 > D: d0, d1 = D - pd, D

    h0, w0, d0 = max(0, h0), max(0, w0), max(0, d0)

    return image[:, h0:h1, w0:w1, d0:d1].copy(), label[h0:h1, w0:w1, d0:d1].copy()


def augment_patch(image, label):
    """3D augmentations applied on CPU in DataLoader workers."""
    for ax in [1, 2, 3]:
        if random.random() > 0.5:
            image = np.flip(image, axis=ax).copy()
            label = np.flip(label, axis=ax - 1).copy()

    if random.random() > 0.5:
        k     = random.choice([1, 2, 3])
        image = np.rot90(image, k=k, axes=(1, 2)).copy()
        label = np.rot90(label, k=k, axes=(0, 1)).copy()

    if random.random() > 0.5:
        for c in range(image.shape[0]):
            scale    = random.uniform(0.9, 1.1)
            shift    = random.uniform(-0.1, 0.1)
            image[c] = image[c] * scale + shift

    if random.random() > 0.3:
        sigma = random.uniform(0.01, 0.05)
        noise = np.random.normal(0, sigma, image.shape).astype(np.float32)
        image = image + noise

    return image, label


# ─────────────────────────────────────────────────────────────────────────────
# Dataset class
# ─────────────────────────────────────────────────────────────────────────────

class BraTS3DDataset(Dataset):
    """BraTS 2023 GLI 3D patch dataset."""

    def __init__(self, patient_dirs, augment=False):
        self.patient_dirs = patient_dirs
        self.augment      = augment

        self.index = [
            (pdir, i)
            for pdir in patient_dirs
            for i in range(config.PATCHES_PER_VOLUME)
        ]

        print(f"  {len(patient_dirs)} patients × "
              f"{config.PATCHES_PER_VOLUME} patches = "
              f"{len(self.index)} samples/epoch")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        pdir, _ = self.index[idx]
        pid     = os.path.basename(pdir)

        def fp(suf):
            return os.path.join(pdir, f"{pid}-{suf}.nii.gz")

        vols = [zscore_normalise(load_volume(fp(m)))
                for m in config.MODALITY_SUFFIXES]
        image = np.stack(vols, axis=0)

        seg = remap_seg(load_volume(fp(config.SEG_SUFFIX)).astype(np.int64))

        fg_coords = np.argwhere(seg > 0)

        img_p, lbl_p = extract_patch(image, seg, config.PATCH_SIZE, fg_coords)

        if self.augment:
            img_p, lbl_p = augment_patch(img_p, lbl_p)

        return torch.FloatTensor(img_p.copy()), torch.LongTensor(lbl_p.copy())


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────────────

def get_dataloaders():
    """Build train and val DataLoaders. Test split is intentionally NOT
    wrapped in a patch-based loader here — it's evaluated whole-volume by
    evaluate.py via sliding-window inference, never via random patches.
    """
    print("\n── Patient split (train/val/test, held out) ─────────────")
    train_pts, val_pts, _test_pts = get_patient_splits()

    print("\n── Training dataset ─────────────────────────────────────")
    train_ds = BraTS3DDataset(train_pts, augment=True)

    print("\n── Validation dataset ───────────────────────────────────")
    val_ds = BraTS3DDataset(val_pts, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size          = config.BATCH_SIZE,
        shuffle              = True,
        num_workers          = config.NUM_WORKERS,
        pin_memory           = True,
        persistent_workers   = config.NUM_WORKERS > 0,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size          = config.BATCH_SIZE,
        shuffle              = False,
        num_workers          = config.NUM_WORKERS,
        pin_memory           = True,
        persistent_workers   = config.NUM_WORKERS > 0,
    )

    return train_loader, val_loader
