"""
step1a_export_2d_masks.py  -  save the 2D U-Net test-set masks as NIfTI.

Uses the 2D U-Net code in ../unet2d (model, dataset helpers, config) and the
same slice-by-slice loop as unet2d/evaluate.py: z-score per sequence inside the
brain mask, slices 15-139 predicted, other slices left as background.

Also used for the missing-sequence test (--drop) and for timing.

Usage (from the analysis folder):
  python step1a_export_2d_masks.py                 # all 188 test patients
  python step1a_export_2d_masks.py --drop t1c      # blank T1c (also t1n, t2w, t2f)
  python step1a_export_2d_masks.py --limit 3       # quick test

Output: outputs/masks/2d_unet[_drop_<seq>]/<patient_id>.nii.gz
        outputs/timing/2d_unet[_drop_<seq>].csv
"""
import argparse
import os
import sys
import time

import numpy as np

import paths_config as P
import common as C

sys.path.insert(0, P.DIR_2D)
os.chdir(P.DIR_2D)                       # 2D config.py uses relative output folders
import torch                             # noqa: E402
import config                            # noqa: E402  (2DUnet_conf/config.py)
from models.unet2d import UNet2D         # noqa: E402
from data.dataset import load_nii, zscore_normalise, get_modality_path  # noqa: E402

# 2D input order (data/dataset.py): flair, t1, t1ce, t2
ORDER = ["flair", "t1", "t1ce", "t2"]
SUFFIX_TO_2D = {"t2f": "flair", "t1n": "t1", "t1c": "t1ce", "t2w": "t2"}


def load_model(device):
    ckpt = torch.load(P.CKPT_2D, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = UNet2D(in_channels=cfg.get("in_channels", config.IN_CHANNELS),
                   num_classes=cfg.get("num_classes", config.NUM_CLASSES),
                   base_filters=cfg.get("base_filters", config.BASE_FILTERS),
                   depth=cfg.get("depth", config.DEPTH)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def read_raw(patient_dir):
    return {m: load_nii(get_modality_path(patient_dir, m)) for m in ORDER}


def predict_volume(model, raw, device, drop=None):
    """raw: dict of un-normalised volumes (file reading is not timed)."""
    vols = {m: zscore_normalise(raw[m]) for m in ORDER}
    if drop is not None:
        vols[SUFFIX_TO_2D[drop]] = np.zeros_like(vols[SUFFIX_TO_2D[drop]])
    H, W, D = vols["flair"].shape
    pred = np.zeros((H, W, D), dtype=np.uint8)
    with torch.no_grad():
        for s in range(config.SLICE_START, config.SLICE_END):
            x = np.stack([vols[m][:, :, s] for m in ORDER], axis=0)
            t = torch.FloatTensor(x).unsqueeze(0).to(device)
            pred[:, :, s] = model(t).argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", choices=P.DROPS, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    tag = "2d_unet" + (f"_drop_{a.drop}" if a.drop else "")
    out_dir = os.path.join(P.MASK_DIR, tag)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"2D U-Net loaded: {n_params:,} parameters  device={device}  condition={tag}")

    cases = C.read_case_list(P.CASES_2D)[: a.limit]
    rows = []
    for i, pid in enumerate(cases, 1):
        out = os.path.join(out_dir, f"{pid}.nii.gz")
        if os.path.exists(out) and not a.overwrite:
            continue
        raw = read_raw(os.path.join(P.DATA_ROOT, pid))
        if device.type == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        pred = predict_volume(model, raw, device, a.drop)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else np.nan
        C.save_label(pred, C.image_path(P.DATA_ROOT, pid, "t2f"), out)
        rows.append({"patient_id": pid, "seconds": dt, "peak_gpu_mb": mem, "params": n_params})
        print(f"[{i}/{len(cases)}] {pid}  {dt:.2f} s")

    if rows:
        import pandas as pd
        f = os.path.join(P.TIMING_DIR, f"{tag}.csv")
        pd.DataFrame(rows).to_csv(f, index=False)
        print(f"Timing -> {f}")
    print(f"Masks  -> {out_dir}")


if __name__ == "__main__":
    main()
