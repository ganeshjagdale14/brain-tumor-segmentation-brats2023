r"""
qualitative_grid_3dunet.py  -  example slices for the 3D U-Net (run before compose_qualitative_figure.py)

Draws a 4-row figure (input | reference | prediction) for the 3D U-Net and saves
the panels (fig_grid_3dunet_panels.npz) that compose_qualitative_figure.py combines
into one figure for all three networks.

How the slices are chosen:
  * only patients in the test sets of all three networks (COMMON_IDS below)
  * the slice comes from the reference only (largest slice showing NCR, ED and ET),
    then 4 patients from small to large tumor. Predictions are not used, so the
    three scripts pick the same slices and nothing is chosen by prediction quality.
  * to choose slices yourself: SELECTED = [("BraTS-GLI-01199-000", 85), ...]
  * for a different set of 4 (same value in all three scripts): change SELECTION_SHIFT

Output (analysis/outputs/figures): fig_grid_3dunet.png / .pdf, fig_grid_3dunet_slices.txt,
fig_grid_3dunet_panels.npz
"""
import os, sys
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ------------------------------ EDIT ONLY THIS ------------------------------
PROJECT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unet3d")
N_ROWS = 4
MODALITY = "t2f"          # picture shown in column 1: t2f = FLAIR, or t1c / t1n / t2w
CROP = 128                # show a CROP x CROP window around the tumour (display only); 0 = full slice
SELECTION_SHIFT = 0       # 0,1,2,... gives a different set of 4 slices (keep identical in all three scripts)
SELECTED = None           # or e.g. [("BraTS-GLI-01199-000", 85), ("BraTS-GLI-01000-000", 58), ...]
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "figures")
OUT_NAME = "fig_grid_3dunet"
Z_MIN, Z_MAX = 15, 140    # slice range of the 2D model; used for all three models so slices are comparable
MIN_PX = {"NCR": 30, "ED": 30, "ET": 30}   # a slice must show all three regions with at least this many pixels
# -----------------------------------------------------------------------------

COMMON_IDS = set("""
BraTS-GLI-00028-000 BraTS-GLI-00031-000 BraTS-GLI-00046-000 BraTS-GLI-00048-000 BraTS-GLI-00053-000
BraTS-GLI-00059-000 BraTS-GLI-00060-000 BraTS-GLI-00064-000 BraTS-GLI-00074-000 BraTS-GLI-00087-001
BraTS-GLI-00106-000 BraTS-GLI-00115-000 BraTS-GLI-00120-000 BraTS-GLI-00176-000 BraTS-GLI-00199-000
BraTS-GLI-00206-000 BraTS-GLI-00233-000 BraTS-GLI-00237-000 BraTS-GLI-00239-000 BraTS-GLI-00271-000
BraTS-GLI-00376-000 BraTS-GLI-00380-000 BraTS-GLI-00426-000 BraTS-GLI-00444-000 BraTS-GLI-00468-000
BraTS-GLI-00479-000 BraTS-GLI-00481-000 BraTS-GLI-00530-000 BraTS-GLI-00533-000 BraTS-GLI-00537-000
BraTS-GLI-00540-000 BraTS-GLI-00540-001 BraTS-GLI-00542-000 BraTS-GLI-00575-000 BraTS-GLI-00590-000
BraTS-GLI-00630-001 BraTS-GLI-00645-001 BraTS-GLI-00650-000 BraTS-GLI-00661-000 BraTS-GLI-00674-001
BraTS-GLI-00680-000 BraTS-GLI-00694-000 BraTS-GLI-00718-000 BraTS-GLI-00725-000 BraTS-GLI-00730-001
BraTS-GLI-00736-000 BraTS-GLI-00739-000 BraTS-GLI-00742-000 BraTS-GLI-00750-000 BraTS-GLI-00773-000
BraTS-GLI-00795-000 BraTS-GLI-00806-000 BraTS-GLI-00810-000 BraTS-GLI-01010-000 BraTS-GLI-01012-000
BraTS-GLI-01021-000 BraTS-GLI-01029-000 BraTS-GLI-01031-000 BraTS-GLI-01045-000 BraTS-GLI-01058-000
BraTS-GLI-01077-000 BraTS-GLI-01086-000 BraTS-GLI-01095-000 BraTS-GLI-01101-000 BraTS-GLI-01112-000
BraTS-GLI-01135-000 BraTS-GLI-01199-000 BraTS-GLI-01231-000 BraTS-GLI-01237-000 BraTS-GLI-01247-000
BraTS-GLI-01256-000 BraTS-GLI-01265-000 BraTS-GLI-01269-000 BraTS-GLI-01275-000 BraTS-GLI-01282-000
BraTS-GLI-01304-000 BraTS-GLI-01317-000 BraTS-GLI-01338-000 BraTS-GLI-01341-000 BraTS-GLI-01355-000
BraTS-GLI-01364-000 BraTS-GLI-01368-000 BraTS-GLI-01386-000 BraTS-GLI-01395-000 BraTS-GLI-01401-000
BraTS-GLI-01414-000 BraTS-GLI-01422-000 BraTS-GLI-01438-000 BraTS-GLI-01442-000 BraTS-GLI-01455-000
BraTS-GLI-01459-000 BraTS-GLI-01469-000 BraTS-GLI-01484-000 BraTS-GLI-01487-000 BraTS-GLI-01490-000
BraTS-GLI-01496-000 BraTS-GLI-01509-000 BraTS-GLI-01515-000 BraTS-GLI-01521-000 BraTS-GLI-01657-000
BraTS-GLI-01662-000
""".split())


# ============================ shared helpers (same in all three scripts) ============================
LABELS = {"NCR": 1, "ED": 2, "ET": 3}


def pid_of(pdir):
    return os.path.basename(str(pdir).rstrip("/\\"))


def load_nii(path):
    return nib.load(path).get_fdata().astype(np.float32)


def load_gt(data_root, pid):
    g = load_nii(os.path.join(data_root, pid, f"{pid}-seg.nii.gz")).astype(np.int64)
    g[g == 4] = 3
    return g


def load_image(data_root, pid, suffix):
    return load_nii(os.path.join(data_root, pid, f"{pid}-{suffix}.nii.gz"))


def auto_select(pids, data_root):
    """Ground-truth-only, deterministic. Returns [(pid, z), ...] from small to large tumour."""
    cands = []
    for pid in sorted(pids):
        seg = load_gt(data_root, pid)
        best = None
        for z in range(Z_MIN, Z_MAX):
            s = seg[:, :, z]
            if all((s == v).sum() >= MIN_PX[k] for k, v in LABELS.items()):
                wt = int((s > 0).sum())
                if best is None or wt > best[1]:
                    best = (z, wt)
        if best:
            cands.append((best[1], pid, best[0]))
    cands.sort()
    M = len(cands)
    assert M >= N_ROWS, f"only {M} suitable patients found"
    ranks, used = [], set()
    for q in np.linspace(0.2, 0.9, N_ROWS):
        r = (int(round(q * (M - 1))) + SELECTION_SHIFT) % M
        while r in used:
            r = (r + 1) % M
        used.add(r); ranks.append(r)
    picked = [(cands[r][1], cands[r][2]) for r in sorted(ranks, key=lambda r: cands[r][0])]
    print(f"{M} patients had a suitable slice; chosen (small -> large tumour):")
    for pid, z in picked:
        print(f"   {pid}  slice {z}")
    return picked


def _norm(sl):
    nz = sl[sl > 0]
    if nz.size < 10:
        return np.zeros_like(sl)
    lo, hi = np.percentile(nz, [1, 99])
    return np.clip((sl - lo) / max(hi - lo, 1e-6), 0, 1) * (sl > 0)


def _window(gt_sl, size):
    H, W = gt_sl.shape
    if not size or size >= min(H, W):
        return slice(0, H), slice(0, W)
    xs, ys = np.nonzero(gt_sl > 0)
    cx, cy = (int(round(xs.mean())), int(round(ys.mean()))) if xs.size else (H // 2, W // 2)
    x0 = int(np.clip(cx - size // 2, 0, H - size)); y0 = int(np.clip(cy - size // 2, 0, W - size))
    return slice(x0, x0 + size), slice(y0, y0 + size)


def dice(a, b):
    s = a.sum() + b.sum()
    return float("nan") if s == 0 else float(2.0 * np.logical_and(a, b).sum() / s)


def draw_grid(rows, pred_title, out_base):
    n = len(rows); width = 7.2; cell = width / 3.0; fig_h = cell * n + 0.85
    fig, axes = plt.subplots(n, 3, figsize=(width, fig_h), squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.99, top=1 - 0.30 / fig_h, bottom=0.85 / fig_h, wspace=0.30, hspace=0.22)
    titles = ["Test Input Image", "Ground Truth", pred_title]
    for i, r in enumerate(rows):
        xs, ys = _window(r["gt"], CROP)
        img = _norm(r["image"])[xs, ys]; gt = r["gt"][xs, ys]; pr = r["pred"][xs, ys]
        panels = [(img, dict(cmap="gray", vmin=0, vmax=1)),
                  (gt, dict(cmap="viridis", vmin=0, vmax=3, interpolation="nearest")),
                  (pr, dict(cmap="viridis", vmin=0, vmax=3, interpolation="nearest"))]
        for j, (arr, kw) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(np.rot90(arr), **kw)                  # display orientation
            ticks = list(range(0, arr.shape[0], 25))
            ax.set_xticks(ticks); ax.set_yticks(ticks); ax.tick_params(labelsize=6, length=2, pad=1.5)
            if i == 0:
                ax.set_title(titles[j], fontsize=8.5, pad=4)
    lax = fig.add_axes([0.0, 0.0, 1.0, 0.75 / fig_h]); lax.axis("off"); lax.set_xlim(0, 1); lax.set_ylim(0, 1)
    v = plt.get_cmap("viridis"); col = {"NCR": v(1 / 3), "ED": v(2 / 3), "ET": v(1.0)}
    y, cw, ch, x = 0.52, 0.030, 0.30, 0.035
    for names, label in ((["NCR", "ET", "ED"], "Whole Tumor"), (["NCR", "ET"], "Tumor Core"), (["ET"], "Enhancing Tumor")):
        for k, nm in enumerate(names):
            lax.add_patch(Rectangle((x, y - ch / 2), cw, ch, color=col[nm], ec="k", lw=0.4, transform=lax.transAxes, clip_on=False))
            x += cw
            if k < len(names) - 1:
                lax.text(x + 0.008, y, "+", fontsize=7, va="center", ha="center", transform=lax.transAxes); x += 0.016
        lax.text(x + 0.012, y, f"= {label}", fontsize=7.5, va="center", ha="left", transform=lax.transAxes)
        x += 0.012 + 0.0125 * len(f"= {label}") + 0.035
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=300)
    return fig


def make_figure(test_pids, data_root, predict_fn, model_name):
    """test_pids: this model's own test patients. predict_fn(pid) -> predicted label volume (H, W, D)."""
    pool = [p for p in test_pids if p in COMMON_IDS]
    print(f"{len(test_pids)} own test patients; {len(pool)} of them are test patients of all three models")
    if SELECTED is None:
        picks = auto_select(pool, data_root)
    else:
        picks = [(p, int(z)) for p, z in SELECTED]
        for p, _ in picks:
            assert p in set(test_pids), f"{p} is NOT in this model's test split - refusing to show a training/validation patient"
            if p not in COMMON_IDS:
                print(f"note: {p} is a test patient for this model but not for all three models")
    rows, lines = [], []
    for pid, z in picks:
        pred = predict_fn(pid)
        gt = load_gt(data_root, pid)
        assert pred.shape == gt.shape, f"prediction shape {pred.shape} != ground truth {gt.shape} for {pid}"
        img = load_image(data_root, pid, MODALITY)
        g, p = gt[:, :, z], pred[:, :, z]
        rows.append({"image": img[:, :, z], "gt": g, "pred": p})
        d = {k: dice(g == v, p == v) for k, v in LABELS.items()}
        lines.append(f"{pid}  slice {z}   Dice NCR/ED/ET = {d['NCR']:.3f}/{d['ED']:.3f}/{d['ET']:.3f}")
    out_base = os.path.join(OUT_DIR, OUT_NAME)
    np.savez_compressed(out_base + "_panels.npz", picks=np.array([f"{p}|{z}" for p, z in picks]), **{f"{k}_{i}": r[k] for i, r in enumerate(rows) for k in ("image", "gt", "pred")})  # for compose_qualitative_figure.py
    fig = draw_grid(rows, f"{model_name} Prediction", out_base)
    with open(out_base + "_slices.txt", "w") as f:
        f.write(f"{model_name}: display = {MODALITY}, window {CROP}x{CROP} px around tumour (display only)\n" + "\n".join(lines) + "\n")
    print("\n".join(lines)); print("Saved:", os.path.abspath(out_base + ".png"))
    plt.show()


# ============================ 3D U-Net specific part ============================
# Same model, checkpoint, test split and sliding-window inference as unet3d/evaluate.py.
os.chdir(PROJECT_ROOT); sys.path.insert(0, PROJECT_ROOT)
import torch
import config
from data.dataset import get_patient_splits, load_volume, zscore_normalise, remap_seg
from models.unet3d import UNet3D
from predict import sliding_window_inference

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_, _, test_dirs = get_patient_splits()                      # same (saved) split as in training
ckpt = torch.load(os.path.join(config.CHECKPOINT_DIR, "best_model.pth"), map_location=device, weights_only=False)
cfg = ckpt.get("config", {})
model = UNet3D(in_channels=cfg.get("in_channels", config.IN_CHANNELS),
               num_classes=cfg.get("num_classes", config.NUM_CLASSES),
               base_filters=cfg.get("base_filters", config.BASE_FILTERS),
               depth=cfg.get("depth", config.DEPTH)).to(device)
model.load_state_dict(ckpt["model"])
model.eval()


def predict_3d(pid):
    pdir = os.path.join(config.DATA_ROOT, pid)
    vols = [zscore_normalise(load_volume(os.path.join(pdir, f"{pid}-{m}.nii.gz"))) for m in config.MODALITY_SUFFIXES]
    image_4ch = np.stack(vols, axis=0)
    pred = sliding_window_inference(model, image_4ch, config.PATCH_SIZE,
                                    overlap=config.SLIDING_WINDOW_OVERLAP, device=device)
    return np.asarray(pred).astype(np.int64)


make_figure([pid_of(d) for d in test_dirs], config.DATA_ROOT, predict_3d, "3D U-Net")
