"""
step2_nnunet_inference.py  -  nnU-Net inference for (a) the missing-sequence
test and (b) inference time per patient.

Each test patient is predicted by the same fold model that produced its
out-of-fold prediction, so the "all sequences" numbers stay comparable. Settings are nnU-Net defaults:
3d_fullres, tile step 0.5, Gaussian weighting, mirroring on.

A blanked sequence is set to 0 before nnU-Net preprocessing; nnU-Net's z-score
(use_mask_for_norm) then maps it to 0 inside the brain - the same as blanking
after normalisation in the U-Net scripts.

Usage (needs step1c first):
  python step2_nnunet_inference.py --drop t1c        # also t1n, t2w, t2f
  python step2_nnunet_inference.py --timing 20       # time 20 patients, all sequences

Output: outputs/masks/nnunet_drop_<seq>/<patient_id>.nii.gz
        outputs/masks/nnunet_rerun/...       (timing run; sanity check vs OOF)
        outputs/timing/nnunet[_drop_<seq>].csv
"""
import argparse
import copy
import os
import time

import numpy as np
import pandas as pd

import paths_config as P

os.environ.setdefault("nnUNet_raw", P.NNUNET_RAW)
os.environ.setdefault("nnUNet_preprocessed", P.NNUNET_PREPROCESSED)
os.environ.setdefault("nnUNet_results", P.NNUNET_RESULTS)
os.environ["nnUNet_compile"] = "f"
import torch  # noqa: E402
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor  # noqa: E402


def make_predictor(device):
    pr = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                         perform_everything_on_device=True, device=device,
                         verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    # folds 1-4 are untouched; fold weights are swapped in per patient below
    pr.initialize_from_trained_model_folder(P.NN_TRAINER_DIR, use_folds=(1,),
                                            checkpoint_name="checkpoint_final.pth")
    return pr


def load_fold_weights(fold):
    ck = torch.load(os.path.join(P.NN_FOLD_DIRS[fold], "checkpoint_final.pth"),
                    map_location="cpu", weights_only=False)
    return ck["network_weights"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", choices=P.DROPS, default=None)
    ap.add_argument("--timing", type=int, default=None,
                    help="all sequences, time this many patients (3 extra warm-up)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if (a.drop is None) == (a.timing is None):
        ap.error("give exactly one of --drop or --timing")

    cf = pd.read_csv(os.path.join(P.METRIC_DIR, "nnunet_case_fold.csv"))
    if a.timing:
        cf = cf.iloc[: a.timing + 3]
    tag = "nnunet_rerun" if a.timing else f"nnunet_drop_{a.drop}"
    out_dir = os.path.join(P.MASK_DIR, tag)
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pr = make_predictor(device)
    rw = pr.plans_manager.image_reader_writer_class()
    n_params = sum(p.numel() for p in pr.network.parameters())
    print(f"nnU-Net loaded: {n_params:,} parameters  device={device}  condition={tag}")

    rows, current_fold = [], None
    for i, r in enumerate(cf.itertuples(), 1):
        out = os.path.join(out_dir, f"{r.patient_id}.nii.gz")
        if os.path.exists(out) and not a.overwrite and not a.timing:
            continue
        if r.fold != current_fold:
            w = load_fold_weights(r.fold)
            pr.list_of_parameters = [w]
            pr.network.load_state_dict(w)
            current_fold = r.fold
        files = [os.path.join(P.NN_IMAGES, f"{r.case_id}_{c:04d}.nii.gz") for c in range(4)]
        img, props = rw.read_images(files)
        if a.drop:
            img[P.NN_CHANNELS[a.drop]] = 0
        if device.type == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        seg = pr.predict_single_npy_array(img, copy.deepcopy(props), None, None, False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else np.nan
        rw.write_seg(seg, out, props)
        rows.append({"patient_id": r.patient_id, "fold": r.fold, "seconds": dt,
                     "peak_gpu_mb": mem, "params": n_params})
        print(f"[{i}/{len(cf)}] {r.patient_id} (fold {r.fold})  {dt:.2f} s")

    if rows:
        name = "nnunet" if a.timing else tag
        pd.DataFrame(rows).to_csv(os.path.join(P.TIMING_DIR, f"{name}.csv"), index=False)
    print(f"Masks -> {out_dir}")


if __name__ == "__main__":
    main()
