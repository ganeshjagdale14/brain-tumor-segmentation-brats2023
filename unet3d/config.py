# =============================================================================
# config.py
#
# Paths and hyperparameters for the 3D U-Net.
# Set DATA_ROOT (or the BRATS_ROOT environment variable) to your copy of the
# BraTS 2023-GLI training data before running. The defaults below were used
# on one NVIDIA RTX 5090 (32 GB).
# =============================================================================

import os

# ─────────────────────────────────────────────────────────────────────────────
# PATHS  —  EDIT DATA_ROOT BEFORE RUNNING
# ─────────────────────────────────────────────────────────────────────────────

DATA_ROOT      = os.environ.get(
    "BRATS_ROOT", "path/to/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData")
OUTPUT_DIR     = "outputs"
CHECKPOINT_DIR = "outputs/checkpoints"
OVERLAY_DIR    = "outputs/overlays"
RESULTS_DIR    = "results"
LOG_DIR        = "outputs/logs"

# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────

# Full dataset: 1251 patients (same as the 2D U-Net).
# Set lower (e.g. 50) only for a quick smoke-test run.
MAX_PATIENTS = 1251

# Three-way split, same ratios as the 2D U-Net. The test split is never
# used during training; it is only used by evaluate.py.
TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15
TEST_RATIO   = 0.15

# The split is computed once and saved here, so it stays the same across
# resumed or repeated runs.
SPLIT_JSON = os.path.join(RESULTS_DIR, "stage2_3dunet_split_case_ids.json")
SEED       = 42

# ─────────────────────────────────────────────────────────────────────────────
# PATCH SIZE  —  Tuned for 31 GB VRAM
# ─────────────────────────────────────────────────────────────────────────────

PATCH_SIZE         = (128, 128, 128)   # BraTS standard, matches nnU-Net/Swin-UNETR
PATCHES_PER_VOLUME = 2
FOREGROUND_RATIO    = 0.5              # 50% of patches centred on tumor voxels

# ─────────────────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────────────────

IN_CHANNELS  = 4     # t1c, t1n, t2f, t2w
NUM_CLASSES  = 4     # 0=BG, 1=NCR, 2=SNFH, 3=ET  (native BraTS2023-GLI labels)
BASE_FILTERS = 32
DEPTH        = 4

# ─────────────────────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────────────────────

# Same epoch budget as the 2D U-Net; EARLY_STOP_PATIENCE decides the
# actual stopping point.
EPOCHS     = 150
BATCH_SIZE = 2

LEARNING_RATE = 1e-4
WEIGHT_DECAY  = 1e-5

LR_PATIENCE = 10
LR_FACTOR   = 0.5
LR_MIN      = 1e-7

EARLY_STOP_PATIENCE = 25

DICE_WEIGHT = 0.5
CE_WEIGHT   = 0.5

# Windows + Jupyter: 0 workers (more workers were unstable in this setup).
NUM_WORKERS = 0

# Gradient accumulation: not needed with batch=2 on 31 GB VRAM
ACCUMULATION_STEPS = 1

USE_AMP = True

# Save a training-curve overlay image every N epochs
OVERLAY_EVERY_N = 10

# Save a full-state periodic checkpoint every N epochs, in addition to
# "latest" (every epoch) and "best" (on improvement).
CHECKPOINT_EVERY_N = 10

# Limit tqdm redraws (frequent updates can crash a Jupyter kernel).
TQDM_MININTERVAL = 1.0

# ─────────────────────────────────────────────────────────────────────────────
# Evaluation (used by evaluate.py, not the training loop)
# ─────────────────────────────────────────────────────────────────────────────

SLIDING_WINDOW_OVERLAP = 0.5

# ─────────────────────────────────────────────────────────────────────────────
# BraTS 2023 GLI file naming
# ─────────────────────────────────────────────────────────────────────────────

MODALITY_SUFFIXES = ["t1c", "t1n", "t2f", "t2w"]
SEG_SUFFIX        = "seg"

# ─────────────────────────────────────────────────────────────────────────────
# Create output directories
# ─────────────────────────────────────────────────────────────────────────────

for _d in [OUTPUT_DIR, CHECKPOINT_DIR, OVERLAY_DIR, RESULTS_DIR, LOG_DIR]:
    os.makedirs(_d, exist_ok=True)
