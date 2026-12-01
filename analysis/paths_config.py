"""
paths_config.py  -  paths and shared settings for the analysis scripts.

Set three environment variables (or edit the defaults below):
  BRATS_ROOT      BraTS 2023-GLI training data
  nnUNet_raw      nnU-Net raw folder (the same variable nnU-Net itself uses)
  nnUNet_results  nnU-Net results folder
Everything else is relative to this repository.
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Data ────────────────────────────────────────────────────────────────────
DATA_ROOT = os.environ.get("BRATS_ROOT", "path/to/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData")

# ── Trained networks (code in this repository) ──────────────────────────────
DIR_2D = os.path.join(REPO, "unet2d")
DIR_3D = os.path.join(REPO, "unet3d")
CKPT_2D = os.path.join(DIR_2D, "outputs", "checkpoints", "best_model.pth")
CKPT_3D = os.path.join(DIR_3D, "outputs", "checkpoints", "best_model.pth")

# Held-out test patients of each network (column patient_id).
# The 2D U-Net and nnU-Net share the same 188 test patients.
CASE_DIR = os.path.join(REPO, "analysis", "test_cases")
CASES_2D = os.path.join(CASE_DIR, "unet2d_test.csv")
CASES_3D = os.path.join(CASE_DIR, "unet3d_test.csv")
CASES_NN = os.path.join(CASE_DIR, "nnunet_test.csv")

# ── nnU-Net ─────────────────────────────────────────────────────────────────
NNUNET_RAW = os.environ.get("nnUNet_raw", "path/to/nnUNet_raw")
NNUNET_RESULTS = os.environ.get("nnUNet_results", "path/to/nnUNet_results")
NN_DATASET = "Dataset001_BraTS2023GLI"
NN_TRAINER_DIR = os.path.join(NNUNET_RESULTS, NN_DATASET,
                              "nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres")
NN_IMAGES = os.path.join(NNUNET_RAW, NN_DATASET, "imagesTr")
NN_CASE_MAP = os.path.join(NNUNET_RAW, NN_DATASET, "case_id_mapping.json")
# Out-of-fold predictions of the 5-fold cross-validation.
NN_FOLD_DIRS = {k: os.path.join(NN_TRAINER_DIR, f"fold_{k}") for k in range(5)}
NN_CHANNELS = {"t1c": 0, "t1n": 1, "t2f": 2, "t2w": 3}   # from dataset.json

# ── Outputs ─────────────────────────────────────────────────────────────────
OUT_DIR = os.path.join(REPO, "analysis", "outputs")
MASK_DIR = os.path.join(OUT_DIR, "masks")          # masks/<model_tag>/<patient_id>.nii.gz
METRIC_DIR = os.path.join(OUT_DIR, "metrics")      # per-patient CSVs
TABLE_DIR = os.path.join(OUT_DIR, "tables")
FIG_DIR = os.path.join(OUT_DIR, "figures")
TIMING_DIR = os.path.join(OUT_DIR, "timing")

# Model tags used everywhere (folder names under MASK_DIR).
MODELS = {"2d_unet": "2D U-Net", "3d_unet": "3D U-Net", "nnunet": "nnU-Net"}
PARAMS = {"2d_unet": 7_763_428, "3d_unet": 14_977_924, "nnunet": 31_199_796}

# Missing-sequence conditions (BraTS 2023 file suffixes).
DROPS = ["t1n", "t1c", "t2w", "t2f"]
DROP_LABEL = {"t1n": "T1n", "t1c": "T1c", "t2w": "T2w", "t2f": "FLAIR"}

for _d in (OUT_DIR, MASK_DIR, METRIC_DIR, TABLE_DIR, FIG_DIR, TIMING_DIR):
    os.makedirs(_d, exist_ok=True)
