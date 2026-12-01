# =============================================================================
# data/dataset.py
#
# BraTS 2023-GLI slice dataset for the 2D U-Net.
#   - get_modality_path() / get_seg_path(): file naming used by all scripts
#     ({patient_id}-t1n/t1c/t2w/t2f.nii.gz and {patient_id}-seg.nii.gz)
#   - get_patient_splits(): fixed-seed 70/15/15 train/val/test split
#   - check_label_convention(): checks that the labels are {0,1,2,3} (ET = 3)
#   - LRU volume cache + PatientGroupedSampler: keeps RAM bounded on the
#     full dataset by reading one patient's slices at a time
# =============================================================================

import os
import glob
import random
from collections import OrderedDict

import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from sklearn.model_selection import train_test_split

import config


# ─────────────────────────────────────────────────────────────────────────────
# Single source of truth for on-disk file naming (BraTS2023-GLI convention)
# ─────────────────────────────────────────────────────────────────────────────

# internal name -> on-disk suffix, per BraTS2023-GLI naming (hyphen-separated)
MODALITY_SUFFIXES = {
    "flair": "t2f",
    "t1": "t1n",
    "t1ce": "t1c",
    "t2": "t2w",
}


def get_modality_path(patient_dir, modality):
    """modality is one of 'flair', 't1', 't1ce', 't2'."""
    patient_id = os.path.basename(patient_dir)
    suffix = MODALITY_SUFFIXES[modality]
    return os.path.join(patient_dir, f"{patient_id}-{suffix}.nii.gz")


def get_seg_path(patient_dir):
    patient_id = os.path.basename(patient_dir)
    return os.path.join(patient_dir, f"{patient_id}-seg.nii.gz")


# ─────────────────────────────────────────────────────────────────────────────
# Helper: load one .nii.gz file and return a numpy float32 array
# ─────────────────────────────────────────────────────────────────────────────

def load_nii(filepath):
    """Load a NIfTI file and return its data as a float32 numpy array."""
    img = nib.load(filepath)
    data = img.get_fdata()
    return data.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: Z-score normalise a single modality volume
# ─────────────────────────────────────────────────────────────────────────────

def zscore_normalise(volume):
    """Normalise a 3D MRI volume to zero mean and unit standard deviation,
    computed only within the brain mask (non-zero voxels)."""
    brain_mask = volume > 0

    if brain_mask.sum() == 0:
        return volume

    mean = volume[brain_mask].mean()
    std = volume[brain_mask].std()

    if std == 0:
        return volume - mean

    normalised = np.zeros_like(volume)
    normalised[brain_mask] = (volume[brain_mask] - mean) / std
    return normalised


# ─────────────────────────────────────────────────────────────────────────────
# Helper: scan the dataset folder to get all patient directories
# ─────────────────────────────────────────────────────────────────────────────

def get_patient_dirs(data_root, max_patients=None, seed=42):
    """Return a sorted (or randomly capped) list of patient subdirectory paths."""
    pattern = os.path.join(data_root, "BraTS-GLI-*")
    dirs = sorted(glob.glob(pattern))

    if len(dirs) == 0:
        raise FileNotFoundError(
            f"No BraTS-GLI-* folders found in: {data_root}\n"
            f"Please check that DATA_ROOT in config.py points to the right folder."
        )

    print(f"Found {len(dirs)} patient directories in {data_root}")

    if max_patients is not None and max_patients < len(dirs):
        rng = random.Random(seed)
        dirs = sorted(rng.sample(dirs, max_patients))
        print(f"Capped to {len(dirs)} patients (MAX_PATIENTS={max_patients}, seed={seed})")

    return dirs


def get_patient_splits(data_root, max_patients=None, seed=42,
                        train_ratio=0.70, val_ratio=0.15, test_ratio=0.15):
    """Three-way, fixed-seed split. TEST is never touched by training or
    checkpoint selection -- only evaluate.py should read it, at the end.

    Returns:
        train_patients, val_patients, test_patients (lists of dir paths)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    all_patients = get_patient_dirs(data_root, max_patients=max_patients, seed=seed)

    train_val, test = train_test_split(
        all_patients, test_size=test_ratio, random_state=seed, shuffle=True
    )
    relative_val = val_ratio / (train_ratio + val_ratio)
    train, val = train_test_split(
        train_val, test_size=relative_val, random_state=seed, shuffle=True
    )

    print(f"\nSplit ({len(all_patients)} total): "
          f"{len(train)} train / {len(val)} val / {len(test)} test  (seed={seed})")

    return train, val, test


# ─────────────────────────────────────────────────────────────────────────────
# Sanity check: verify the assumed label convention BEFORE training
# ─────────────────────────────────────────────────────────────────────────────

def check_label_convention(patient_dirs, n_samples=10, seed=42):
    """Sample a few patients and print the unique segmentation label values
    found. Warns (does not hard-assert) if label 4 is present, since that
    would mean this data uses the pre-2023 convention and the remap logic
    in this file / predict.py / evaluate.py needs revisiting.

    Does NOT assert on the absence of label 3 (ET) in any single case --
    ET-free cases are biologically normal and should not fail a check.
    """
    rng = random.Random(seed)
    sample = rng.sample(patient_dirs, min(n_samples, len(patient_dirs)))

    all_values = set()
    for pdir in sample:
        seg = load_nii(get_seg_path(pdir)).astype(np.int64)
        all_values.update(np.unique(seg).tolist())

    print(f"\n[label check] Unique label values across {len(sample)} sampled "
          f"patients: {sorted(all_values)}")

    if 4 in all_values:
        print("  WARNING: label value 4 found. This dataset may be using the "
              "pre-2023 BraTS convention (ET=4) rather than BraTS2023-GLI's "
              "contiguous {0,1,2,3} convention. Do not proceed without "
              "re-checking the remap logic in this file and in evaluate.py.")
    unexpected = all_values - {0, 1, 2, 3}
    if unexpected - {4}:
        print(f"  WARNING: unexpected label values found: {unexpected - {4}}")
    if all_values <= {0, 1, 2, 3}:
        print("  OK: labels are contiguous {0,1,2,3} as expected for BraTS2023-GLI.")


# ─────────────────────────────────────────────────────────────────────────────
# Main Dataset class
# ─────────────────────────────────────────────────────────────────────────────

class BraTS2DDataset(Dataset):
    """PyTorch Dataset for 2D axial slice-based BraTS2023-GLI segmentation.

    Caching: an LRU cache capped at `cache_size` patients (default:
    config.PATIENT_CACHE_SIZE). This keeps RAM bounded at roughly
    `cache_size * 0.2 GB`, instead of ~212 GB if all ~1251 patients were
    cached.

    For this to actually be fast (not just RAM-safe), __getitem__ needs to
    be called on slices from the SAME patient consecutively most of the
    time -- see PatientGroupedSampler below, which the train DataLoader
    uses instead of shuffle=True.

    Only correct with NUM_WORKERS=0 (config.py is set this way
    deliberately) -- with multiple worker processes each gets an
    independent copy of the cache.
    """

    def __init__(self, patient_dirs, augment=False, cache_size=None):
        self.patient_dirs = patient_dirs
        self.augment = augment
        self.cache_size = cache_size or config.PATIENT_CACHE_SIZE
        self._volume_cache = OrderedDict()  # patient_dir -> (flair, t1, t1ce, t2, seg)

        self.index = []
        for pdir in patient_dirs:
            for s in range(config.SLICE_START, config.SLICE_END):
                self.index.append((pdir, s))

        print(f"  Dataset: {len(patient_dirs)} patients × "
              f"{config.SLICE_END - config.SLICE_START} slices = "
              f"{len(self.index)} total samples "
              f"(LRU cache: {self.cache_size} patients)")

    def __len__(self):
        return len(self.index)

    def _load_patient_volumes(self, patient_dir):
        if patient_dir in self._volume_cache:
            self._volume_cache.move_to_end(patient_dir)  # mark as most-recently-used
            return self._volume_cache[patient_dir]

        flair = zscore_normalise(load_nii(get_modality_path(patient_dir, "flair")))
        t1 = zscore_normalise(load_nii(get_modality_path(patient_dir, "t1")))
        t1ce = zscore_normalise(load_nii(get_modality_path(patient_dir, "t1ce")))
        t2 = zscore_normalise(load_nii(get_modality_path(patient_dir, "t2")))
        seg = load_nii(get_seg_path(patient_dir)).astype(np.int64)

        self._volume_cache[patient_dir] = (flair, t1, t1ce, t2, seg)
        self._volume_cache.move_to_end(patient_dir)

        while len(self._volume_cache) > self.cache_size:
            self._volume_cache.popitem(last=False)  # evict least-recently-used

        return self._volume_cache[patient_dir]

    def __getitem__(self, idx):
        patient_dir, slice_idx = self.index[idx]

        flair, t1, t1ce, t2, seg = self._load_patient_volumes(patient_dir)

        flair_sl = flair[:, :, slice_idx]
        t1_sl = t1[:, :, slice_idx]
        t1ce_sl = t1ce[:, :, slice_idx]
        t2_sl = t2[:, :, slice_idx]
        seg_sl = seg[:, :, slice_idx].copy()

        # Defensive no-op on BraTS2023-GLI (native labels are already 0-3);
        # protects against accidentally pointing DATA_ROOT at pre-2023 data.
        seg_sl[seg_sl == 4] = 3

        image = np.stack([flair_sl, t1_sl, t1ce_sl, t2_sl], axis=0)

        if self.augment:
            if random.random() > 0.5:
                image = np.flip(image, axis=2).copy()
                seg_sl = np.flip(seg_sl, axis=1).copy()
            if random.random() > 0.5:
                image = np.flip(image, axis=1).copy()
                seg_sl = np.flip(seg_sl, axis=0).copy()

        image_tensor = torch.FloatTensor(image)
        label_tensor = torch.LongTensor(seg_sl)

        return image_tensor, label_tensor


# ─────────────────────────────────────────────────────────────────────────────
# Sampler: shuffles patient order + within-patient slice order each epoch,
# but keeps one patient's slices consecutive -- makes the LRU cache above
# actually effective. Without this, DataLoader(shuffle=True) shuffles at
# the individual-slice level, which jumps between patients constantly and
# defeats any small cache (and re-reading .nii.gz files is not free --
# gzip doesn't support cheap random access).
# ─────────────────────────────────────────────────────────────────────────────

class PatientGroupedSampler(Sampler):
    """Yields dataset indices grouped by patient: all of one patient's
    slice-indices consecutively (in a random order), before moving to the
    next patient (also in a random order). Patient order and within-patient
    slice order both reshuffle each epoch via set_epoch().
    """

    def __init__(self, dataset, shuffle=True, seed=42):
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

        self.patient_to_indices = OrderedDict()
        for i, (pdir, _) in enumerate(dataset.index):
            self.patient_to_indices.setdefault(pdir, []).append(i)
        self.patients = list(self.patient_to_indices.keys())
        self._length = len(dataset.index)

    def set_epoch(self, epoch):
        """Call once per epoch (e.g. train_loader.sampler.set_epoch(epoch))
        so the shuffle order actually changes between epochs."""
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        patients = self.patients[:]
        if self.shuffle:
            rng.shuffle(patients)
        for p in patients:
            idxs = self.patient_to_indices[p][:]
            if self.shuffle:
                rng.shuffle(idxs)
            for i in idxs:
                yield i

    def __len__(self):
        return self._length


# ─────────────────────────────────────────────────────────────────────────────
# Convenience function: build train and validation DataLoaders + test dirs
# ─────────────────────────────────────────────────────────────────────────────

def get_dataloaders(data_root=None, batch_size=None, seed=None):
    """Build and return (train_loader, val_loader, test_patient_dirs).

    test_patient_dirs is a plain list of directory paths, not a DataLoader --
    evaluate.py needs whole-volume reconstruction per patient, not a
    slice-shuffled loader.
    """
    data_root = data_root or config.DATA_ROOT
    batch_size = batch_size or config.BATCH_SIZE
    seed = seed or config.SEED

    train_patients, val_patients, test_patients = get_patient_splits(
        data_root,
        max_patients=config.MAX_PATIENTS,
        seed=seed,
        train_ratio=config.TRAIN_RATIO,
        val_ratio=config.VAL_RATIO,
        test_ratio=config.TEST_RATIO,
    )

    check_label_convention(train_patients, seed=seed)

    print("\nBuilding training dataset...")
    train_dataset = BraTS2DDataset(train_patients, augment=True)

    print("\nBuilding validation dataset...")
    val_dataset = BraTS2DDataset(val_patients, augment=False)

    # shuffle=True is NOT used here -- PatientGroupedSampler handles
    # shuffling (at the patient level, with within-patient slice shuffling
    # too) while keeping one patient's slices consecutive for cache locality.
    train_sampler = PatientGroupedSampler(train_dataset, shuffle=True, seed=seed)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, sampler=train_sampler,
        num_workers=config.NUM_WORKERS, pin_memory=True
    )

    # val_dataset.index is already built patient-by-patient in order (see
    # BraTS2DDataset.__init__), so shuffle=False naturally preserves
    # per-patient grouping -- no custom sampler needed here.
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=True
    )

    return train_loader, val_loader, test_patients
