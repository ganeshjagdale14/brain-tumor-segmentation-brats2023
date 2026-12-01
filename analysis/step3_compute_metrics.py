"""
step3_compute_metrics.py  -  one pass over all saved masks -> per-patient CSVs.

For every folder in outputs/masks/ (2d_unet, 3d_unet, nnunet and every
*_drop_* condition) and every patient in it, computes against the FULL BraTS
reference (all 155 slices):
  Dice WT/TC/ET; reference and predicted volume (ml); boundary F1 at 1 and 2 mm;
  connected components (pred, ref, spurious fragments, missed components);
  label transitions along z and in-plane; reference voxels outside slices 15-139.
For 2D U-Net folders it also gives Dice against the reference cropped to slices
15-139 (the range used by unet2d/evaluate.py), as a sanity check.

Usage:  python step3_compute_metrics.py [--tags 2d_unet 3d_unet nnunet] [--workers 4]
Output: outputs/metrics/<tag>.csv
"""
import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import paths_config as P
import common as C

# Mean Dice (WT, TC, ET) from our own runs, used as a sanity check.
EXPECTED_DICE = {"2d_unet": (0.9130, 0.8612, 0.8366), "3d_unet": (0.9352, 0.8953, 0.8707),
                 "nnunet": (0.9361, 0.9093, 0.8715)}


def one_case(args):
    tag, pred_path = args
    pid = os.path.basename(pred_path).replace(".nii.gz", "")
    pred, _ = C.load_label(pred_path)
    gt, spacing = C.load_label(C.gt_path(P.DATA_ROOT, pid))
    if pred.shape != gt.shape:
        raise ValueError(f"{tag}/{pid}: prediction {pred.shape} vs reference {gt.shape}")
    row = {"patient_id": pid, **C.case_metrics(pred, gt, spacing)}
    if tag.startswith("2d_unet"):
        gtc = np.zeros_like(gt)
        gtc[:, :, C.SLICE_START:C.SLICE_END] = gt[:, :, C.SLICE_START:C.SLICE_END]
        for r in C.REGIONS:
            row[f"{r}_dice_gtcrop"] = C.dice(C.region(pred, r), C.region(gtc, r))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    tags = a.tags or sorted(d for d in os.listdir(P.MASK_DIR)
                            if os.path.isdir(os.path.join(P.MASK_DIR, d)))
    for tag in tags:
        files = sorted(glob.glob(os.path.join(P.MASK_DIR, tag, "*.nii.gz")))
        if not files:
            print(f"{tag}: no masks, skipped")
            continue
        jobs = [(tag, f) for f in files]
        if a.workers > 1:
            with ProcessPoolExecutor(a.workers) as ex:
                rows = list(ex.map(one_case, jobs, chunksize=4))
        else:
            rows = [one_case(j) for j in jobs]
        df = pd.DataFrame(rows).sort_values("patient_id")
        out = os.path.join(P.METRIC_DIR, f"{tag}.csv")
        df.to_csv(out, index=False)
        msg = "  ".join(f"{r} {df[f'{r}_dice'].mean():.4f}" for r in C.REGIONS)
        print(f"{tag}: {len(df)} patients  Dice(full ref) {msg}  -> {out}")
        if tag in EXPECTED_DICE:
            col = "_dice_gtcrop" if tag == "2d_unet" else "_dice"
            got = [df[f"{r}{col}"].mean() for r in C.REGIONS]
            ok = all(abs(g - e) < 5e-4 for g, e in zip(got, EXPECTED_DICE[tag]))
            print(f"   check against our runs ({'cropped ref' if tag == '2d_unet' else 'full ref'}): "
                  + " ".join(f"{g:.4f}" for g in got)
                  + ("  OK" if ok else f"  differs from {EXPECTED_DICE[tag]}"))
        if tag == "2d_unet":
            n_out = (df[[f"{r}_ref_vox_outside_15_139" for r in C.REGIONS]] > 0).any(axis=1).sum()
            print(f"   patients with reference tumour outside slices 15-139: {n_out}")


if __name__ == "__main__":
    main()
