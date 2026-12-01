"""
step1b_export_3d_masks.py  -  save the 3D U-Net test-set masks as NIfTI.

Uses the 3D U-Net code in ../unet3d: models/unet3d.py, data/dataset.py
(load_volume, zscore_normalise) and predict.sliding_window_inference
(128^3 windows, overlap 0.5, AMP), the same as unet3d/evaluate.py.

Usage (from the analysis folder):
  python step1b_export_3d_masks.py                 # all 188 3D test patients
  python step1b_export_3d_masks.py --drop t2f      # blank FLAIR (also t1n, t1c, t2w)
  python step1b_export_3d_masks.py --limit 3

Output: outputs/masks/3d_unet[_drop_<seq>]/<patient_id>.nii.gz
        outputs/timing/3d_unet[_drop_<seq>].csv
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

import paths_config as P
import common as C

sys.path.insert(0, P.DIR_3D)
os.chdir(P.DIR_3D)                       # 3D config.py uses relative output folders
import torch                             # noqa: E402
import config                            # noqa: E402  (3Dunet_conf/config.py)
from models.unet3d import UNet3D         # noqa: E402
from data.dataset import load_volume, zscore_normalise  # noqa: E402
from predict import sliding_window_inference            # noqa: E402


def load_model(device):
    ckpt = torch.load(P.CKPT_3D, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = UNet3D(in_channels=cfg.get("in_channels", config.IN_CHANNELS),
                   num_classes=cfg.get("num_classes", config.NUM_CLASSES),
                   base_filters=cfg.get("base_filters", config.BASE_FILTERS),
                   depth=cfg.get("depth", config.DEPTH)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def read_raw(pid):
    pdir = os.path.join(P.DATA_ROOT, pid)
    return [load_volume(os.path.join(pdir, f"{pid}-{suf}.nii.gz"))
            for suf in config.MODALITY_SUFFIXES]    # t1c, t1n, t2f, t2w


def normalise(raw, drop=None):
    vols = []
    for suf, v in zip(config.MODALITY_SUFFIXES, raw):
        v = zscore_normalise(v)
        if suf == drop:
            v = np.zeros_like(v)                    # blanked after normalisation
        vols.append(v)
    return np.stack(vols, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", choices=P.DROPS, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    tag = "3d_unet" + (f"_drop_{a.drop}" if a.drop else "")
    out_dir = os.path.join(P.MASK_DIR, tag)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"3D U-Net loaded: {n_params:,} parameters  device={device}  condition={tag}")

    cases = C.read_case_list(P.CASES_3D)[: a.limit]
    rows = []
    for i, pid in enumerate(cases, 1):
        out = os.path.join(out_dir, f"{pid}.nii.gz")
        if os.path.exists(out) and not a.overwrite:
            continue
        raw = read_raw(pid)                          # file reading is not timed
        if device.type == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        image = normalise(raw, a.drop)
        pred = sliding_window_inference(model, image, config.PATCH_SIZE,
                                        overlap=config.SLIDING_WINDOW_OVERLAP, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else np.nan
        C.save_label(np.asarray(pred).astype(np.uint8),
                     C.image_path(P.DATA_ROOT, pid, "t1c"), out)
        rows.append({"patient_id": pid, "seconds": dt, "peak_gpu_mb": mem, "params": n_params})
        print(f"[{i}/{len(cases)}] {pid}  {dt:.2f} s")
        del image, pred

    if rows:
        f = os.path.join(P.TIMING_DIR, f"{tag}.csv")
        pd.DataFrame(rows).to_csv(f, index=False)
        print(f"Timing -> {f}")
    print(f"Masks  -> {out_dir}")


if __name__ == "__main__":
    main()
