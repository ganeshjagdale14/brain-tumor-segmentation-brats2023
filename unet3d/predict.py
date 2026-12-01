# =============================================================================
# predict.py  —  Sliding-window inference on one BraTS 2023-GLI patient
#
# For looking at single cases. sliding_window_inference() is also used by
# evaluate.py for the test-set metrics.
#
# Usage:
#   python predict.py --patient_dir /path/to/BraTS-GLI-00000-000
# =============================================================================

import os
import argparse
import gc

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast

import config
from models.unet3d import UNet3D
from data.dataset import load_volume, zscore_normalise, remap_seg
from utils.metrics import compute_brats_metrics
from utils.visualize import save_patch_overlay


def sliding_window_inference(model, image_4ch, patch_size, overlap=0.5, device='cuda'):
    """Full-volume prediction via overlapping patch inference."""
    _, H, W, D = image_4ch.shape
    pd, ph, pw = patch_size
    C          = config.NUM_CLASSES

    prob_acc  = np.zeros((C, H, W, D), dtype=np.float32)
    count_acc = np.zeros((H, W, D),    dtype=np.float32)

    sd = max(1, int(pd * (1 - overlap)))
    sh = max(1, int(ph * (1 - overlap)))
    sw = max(1, int(pw * (1 - overlap)))

    def make_starts(total, patch, step):
        s = list(range(0, total - patch + 1, step))
        if not s or s[-1] + patch < total:
            s.append(max(0, total - patch))
        return s

    d_starts = make_starts(D, pd, sd)
    h_starts = make_starts(H, ph, sh)
    w_starts = make_starts(W, pw, sw)

    total = len(d_starts) * len(h_starts) * len(w_starts)
    print(f"  Sliding window: {total} patches "
          f"({len(h_starts)}h × {len(w_starts)}w × {len(d_starts)}d)  "
          f"overlap={int(overlap*100)}%")

    model.eval()
    done = 0

    with torch.no_grad():
        for d0 in d_starts:
            for h0 in h_starts:
                for w0 in w_starts:
                    h1, w1, d1 = h0+ph, w0+pw, d0+pd
                    patch  = image_4ch[:, h0:h1, w0:w1, d0:d1]
                    tensor = torch.FloatTensor(patch).unsqueeze(0).to(device)

                    with autocast(enabled=config.USE_AMP):
                        logits = model(tensor)
                    probs  = F.softmax(logits, dim=1)[0].cpu().numpy()

                    prob_acc[:, h0:h1, w0:w1, d0:d1]  += probs
                    count_acc[h0:h1, w0:w1, d0:d1]    += 1.0

                    done += 1
                    if done % 20 == 0:
                        print(f"    {done}/{total} patches")
                    del logits, probs, tensor

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    count_acc = np.maximum(count_acc, 1)
    for c in range(C):
        prob_acc[c] /= count_acc

    return prob_acc.argmax(axis=0).astype(np.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient_dir", required=True,
                        help="Path to BraTS-GLI-XXXXX-YYY folder")
    parser.add_argument("--checkpoint",
                        default=os.path.join(config.CHECKPOINT_DIR, "best_model.pth"))
    parser.add_argument("--overlap", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pid    = os.path.basename(args.patient_dir.rstrip("/\\"))

    print("=" * 60)
    print(f"  Inference: {pid}")
    print(f"  Device:    {device}")
    print("=" * 60)

    # weights_only=False required on PyTorch 2.6+ for trusted local checkpoints
    ckpt  = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg   = ckpt.get('config', {})
    model = UNet3D(
        in_channels  = cfg.get('in_channels',  config.IN_CHANNELS),
        num_classes  = cfg.get('num_classes',  config.NUM_CLASSES),
        base_filters = cfg.get('base_filters', config.BASE_FILTERS),
        depth        = cfg.get('depth',        config.DEPTH),
    ).to(device)
    model.load_state_dict(ckpt['model'])
    print(f"\nCheckpoint loaded  (best WT Dice: {ckpt.get('best_dice', 'N/A')})")

    def fp(suf):
        return os.path.join(args.patient_dir, f"{pid}-{suf}.nii.gz")

    print("\nLoading volumes...")
    vols = []
    for m in config.MODALITY_SUFFIXES:
        v = zscore_normalise(load_volume(fp(m)))
        vols.append(v)
        print(f"  {m}: {v.shape}")
    image_4ch = np.stack(vols, axis=0)

    seg_path = fp(config.SEG_SUFFIX)
    has_gt   = os.path.exists(seg_path)
    gt_vol   = remap_seg(load_volume(seg_path).astype(np.int64)) if has_gt else None

    print(f"\nRunning sliding-window inference (patch={config.PATCH_SIZE})...")
    pred_vol = sliding_window_inference(
        model, image_4ch, config.PATCH_SIZE,
        overlap=args.overlap, device=device
    )

    if has_gt:
        m = compute_brats_metrics(
            torch.LongTensor(pred_vol), torch.LongTensor(gt_vol)
        )
        print("\n" + "─" * 40)
        print(f"  Results: {pid}")
        print("─" * 40)
        print(f"  Whole Tumour (WT) : {m['WT']:.4f}")
        print(f"  Tumour Core  (TC) : {m['TC']:.4f}")
        print(f"  Enhancing    (ET) : {m['ET']:.4f}")
        print("  (Run evaluate.py for HD95/IoU/Sensitivity/Specificity/Precision)")
        print("─" * 40)

    ref      = nib.load(fp(config.MODALITY_SUFFIXES[0]))
    out_nii  = nib.Nifti1Image(pred_vol.astype(np.int16),
                                affine=ref.affine, header=ref.header)
    out_path = os.path.join(config.OUTPUT_DIR, f"{pid}_seg_pred.nii.gz")
    nib.save(out_nii, out_path)
    print(f"\nPrediction saved: {out_path}")

    H, W, D = image_4ch.shape[1:]
    ps      = 64
    h0, w0, d0 = H//2 - ps//2, W//2 - ps//2, D//2 - ps//2
    h1, w1, d1 = h0+ps, w0+ps, d0+ps

    save_patch_overlay(
        img_patch  = image_4ch[:, h0:h1, w0:w1, d0:d1],
        gt_patch   = gt_vol[h0:h1, w0:w1, d0:d1] if has_gt
                     else np.zeros((ps, ps, ps), dtype=np.int64),
        pred_patch = pred_vol[h0:h1, w0:w1, d0:d1],
        tag        = f"{pid}_inference",
        save_dir   = config.OUTPUT_DIR
    )
    print("Done.")


if __name__ == "__main__":
    main()
