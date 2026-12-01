# =============================================================================
# evaluate.py  —  Whole-volume evaluation on the held-out test split
#
# Runs sliding_window_inference() (from predict.py) on every test patient
# and reports Dice, HD95, IoU, sensitivity, specificity and precision per
# region (WT/TC/ET). Undefined values (e.g. no ET in the reference) are
# averaged with nanmean, and the number of excluded patients is reported.
#
# Run:  python evaluate.py
#       python evaluate.py --checkpoint outputs/checkpoints/best_model.pth
# =============================================================================

import os
import json
import argparse
import gc

import numpy as np
import torch

import config
from data.dataset import get_patient_splits, load_volume, zscore_normalise, remap_seg
from models.unet3d import UNet3D
from predict import sliding_window_inference
from utils.metrics import compute_full_metrics, aggregate_metrics, REGIONS


def load_case(pdir):
    pid = os.path.basename(pdir)

    def fp(suf):
        return os.path.join(pdir, f"{pid}-{suf}.nii.gz")

    vols = [zscore_normalise(load_volume(fp(m))) for m in config.MODALITY_SUFFIXES]
    image_4ch = np.stack(vols, axis=0)
    gt_vol = remap_seg(load_volume(fp(config.SEG_SUFFIX)).astype(np.int64))
    return pid, image_4ch, gt_vol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",
                        default=os.path.join(config.CHECKPOINT_DIR, "best_model.pth"))
    parser.add_argument("--overlap", type=float, default=config.SLIDING_WINDOW_OVERLAP)
    parser.add_argument("--split", choices=["test", "val"], default="test",
                        help="Which held-out split to report on ('test' for the final results, "
                             "'val' only for sanity checks).")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 68)
    print(f"  3D U-Net — Whole-volume evaluation on '{args.split}' split")
    print(f"  Device: {device}")
    print("=" * 68)

    _train_pts, val_pts, test_pts = get_patient_splits()
    case_dirs = test_pts if args.split == "test" else val_pts
    print(f"\nCases to evaluate: {len(case_dirs)}")

    ckpt  = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg   = ckpt.get('config', {})
    model = UNet3D(
        in_channels  = cfg.get('in_channels',  config.IN_CHANNELS),
        num_classes  = cfg.get('num_classes',  config.NUM_CLASSES),
        base_filters = cfg.get('base_filters', config.BASE_FILTERS),
        depth        = cfg.get('depth',        config.DEPTH),
    ).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    print(f"Checkpoint loaded (best WT Dice at train time: {ckpt.get('best_dice', 'N/A')})")

    per_case_metrics = []
    per_case_ids     = []

    for i, pdir in enumerate(case_dirs, 1):
        pid, image_4ch, gt_vol = load_case(pdir)
        print(f"\n[{i}/{len(case_dirs)}] {pid}")

        pred_vol = sliding_window_inference(
            model, image_4ch, config.PATCH_SIZE,
            overlap=args.overlap, device=device
        )

        case_metrics = compute_full_metrics(pred_vol, gt_vol)
        per_case_metrics.append(case_metrics)
        per_case_ids.append(pid)

        summary_line = "  ".join(
            f"{r}: Dice {case_metrics[r]['Dice']:.3f} HD95 {case_metrics[r]['HD95']:.2f}"
            for r in REGIONS
        )
        print(f"  {summary_line}")

        del pred_vol, image_4ch, gt_vol
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    aggregated = aggregate_metrics(per_case_metrics)

    print("\n" + "=" * 68)
    print(f"  FINAL RESULTS  —  3D U-Net  —  {len(case_dirs)}-case {args.split} set")
    print("=" * 68)
    for region in REGIONS:
        print(f"\n  {region}:")
        for metric, stats in aggregated[region].items():
            n_note = f" (n={stats['n_valid']}, excluded={stats['n_nan']})" if stats['n_nan'] else ""
            print(f"    {metric:12s}: {stats['mean']:.4f} ± {stats['std']:.4f}{n_note}")

    # ── Save structured JSON for cross-stage table aggregation ─────────────
    out = {
        "model": "3D U-Net",
        "dataset": "BraTS2023-GLI",
        "split": args.split,
        "n_cases": len(case_dirs),
        "checkpoint": args.checkpoint,
        "sliding_window_overlap": args.overlap,
        "aggregated": aggregated,
        "per_case": {pid: m for pid, m in zip(per_case_ids, per_case_metrics)},
    }
    out_path = os.path.join(config.RESULTS_DIR, f"stage2_3dunet_{args.split}_results.json")
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
