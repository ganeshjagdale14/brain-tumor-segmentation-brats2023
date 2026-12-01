"""
prepare_dataset.py  --  convert BraTS 2023-GLI to the nnU-Net v2 raw format

Copies the four sequences and the label map of every patient into
  $nnUNet_raw/Dataset001_BraTS2023GLI/imagesTr  (BraTS_xxxxx_000{0..3}.nii.gz)
  $nnUNet_raw/Dataset001_BraTS2023GLI/labelsTr  (BraTS_xxxxx.nii.gz)
writes dataset.json, and saves case_id_mapping.json (nnU-Net case id ->
original BraTS patient id). The original data is not modified.

Channels: 0 = T1c, 1 = T1n, 2 = T2f (FLAIR), 3 = T2w.
Labels:   0 = background, 1 = NCR, 2 = SNFH (edema), 3 = ET.

Usage:
  set BRATS_ROOT and nnUNet_raw (environment variables), then
  python prepare_dataset.py
"""
import os
import glob
import json
import shutil

from tqdm import tqdm

BRATS_SOURCE = os.environ.get("BRATS_ROOT", "path/to/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData")
NNUNET_RAW = os.environ.get("nnUNet_raw", "path/to/nnUNet_raw")

DATASET_ID = 1
DATASET_NAME = f"Dataset{DATASET_ID:03d}_BraTS2023GLI"

MODALITY_MAP = {
    "t1c": "0000",
    "t1n": "0001",
    "t2f": "0002",
    "t2w": "0003",
}


def main():
    dataset_dir = os.path.join(NNUNET_RAW, DATASET_NAME)
    images_dir = os.path.join(dataset_dir, "imagesTr")
    labels_dir = os.path.join(dataset_dir, "labelsTr")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    patient_dirs = sorted(glob.glob(os.path.join(BRATS_SOURCE, "BraTS-GLI-*")))
    print(f"Found {len(patient_dirs)} patient folders")

    converted, skipped, case_id_map = [], 0, {}
    for i, pdir in enumerate(tqdm(patient_dirs, desc="Converting")):
        pid = os.path.basename(pdir)
        case_id = f"BraTS_{i:05d}"
        case_id_map[case_id] = pid

        src_files = {}
        for suffix in ["t1c", "t1n", "t2f", "t2w", "seg"]:
            src = os.path.join(pdir, f"{pid}-{suffix}.nii.gz")
            if not os.path.exists(src):
                break
            src_files[suffix] = src
        if len(src_files) < 5:
            skipped += 1
            continue

        for suffix, channel_id in MODALITY_MAP.items():
            dst = os.path.join(images_dir, f"{case_id}_{channel_id}.nii.gz")
            if not os.path.exists(dst):
                shutil.copy2(src_files[suffix], dst)
        seg_dst = os.path.join(labels_dir, f"{case_id}.nii.gz")
        if not os.path.exists(seg_dst):
            shutil.copy2(src_files["seg"], seg_dst)
        converted.append(case_id)

    print(f"Converted: {len(converted)} patients, skipped (missing files): {skipped}")

    with open(os.path.join(dataset_dir, "case_id_mapping.json"), "w") as f:
        json.dump(case_id_map, f, indent=2)

    dataset_json = {
        "channel_names": {"0": "T1c", "1": "T1n", "2": "T2f", "3": "T2w"},
        "labels": {"background": 0, "NCR": 1, "SNFH": 2, "ET": 3},
        "numTraining": len(converted),
        "file_ending": ".nii.gz",
        "name": "BraTS2023GLI",
        "description": "BraTS 2023 Glioma Challenge Training Data",
        "reference": "https://www.synapse.org/brats2023",
        "licence": "CC-BY-NC 4.0",
        "release": "2023",
        "overwrite_image_reader_writer": "NibabelIOWithReorient",
    }
    with open(os.path.join(dataset_dir, "dataset.json"), "w") as f:
        json.dump(dataset_json, f, indent=4)
    print(f"dataset.json written to {dataset_dir}")


if __name__ == "__main__":
    main()
