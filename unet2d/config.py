# =============================================================================
# config.py
#
# Paths and hyperparameters for the 2D U-Net.
# Set DATA_ROOT (or the BRATS_ROOT environment variable) to your copy of the
# BraTS 2023-GLI training data before running.
# =============================================================================

import os

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────

DATA_ROOT = os.environ.get(
    "BRATS_ROOT", "path/to/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData")

CHECKPOINT_DIR = "outputs/checkpoints"
OUTPUT_DIR = "outputs"
RESULTS_DIR = "results"  # evaluate.py writes per-patient + aggregate JSON here

# Cap the number of patients used. Set to None to use every patient found.
MAX_PATIENTS = None

# ─────────────────────────────────────────────────────────────────────────────
# DATASET SETTINGS
# ─────────────────────────────────────────────────────────────────────────────

SLICE_START = 15
SLICE_END = 140

IMG_SIZE = 240
IN_CHANNELS = 4
NUM_CLASSES = 4  # background, NCR, ED, ET (BraTS2023-GLI native labels 0-3)

# Three-way split. Must sum to 1.0.
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15   # used for checkpoint selection / early stopping only
TEST_RATIO = 0.15  # held out, never seen during training -- this is what evaluate.py reports

assert abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-6, \
    "TRAIN_RATIO + VAL_RATIO + TEST_RATIO must sum to 1.0"

# ─────────────────────────────────────────────────────────────────────────────
# MODEL SETTINGS
# ─────────────────────────────────────────────────────────────────────────────

BASE_FILTERS = 32
DEPTH = 4

# ─────────────────────────────────────────────────────────────────────────────
# TRAINING SETTINGS
# ─────────────────────────────────────────────────────────────────────────────

EPOCHS = 150
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5

LR_PATIENCE = 15
LR_FACTOR = 0.5
LR_MIN = 1e-6

EARLY_STOP_PATIENCE = 30

DICE_WEIGHT = 0.5
CE_WEIGHT = 0.5

# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION SETTINGS (used by evaluate.py)
# ─────────────────────────────────────────────────────────────────────────────

HD95_PERCENTILE = 95

# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM
# ─────────────────────────────────────────────────────────────────────────────

NUM_WORKERS = 0
SEED = 42

# Max patients' full volumes held in RAM at once by the LRU cache in
# data/dataset.py (separately for train and val -- so peak RAM is roughly
# 2 * PATIENT_CACHE_SIZE * 0.2 GB). Independent of MAX_PATIENTS above.
# 4-8 is enough because PatientGroupedSampler reads one patient at a time.
PATIENT_CACHE_SIZE = 6

# ─────────────────────────────────────────────────────────────────────────────
# DERIVED (do not edit)
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
