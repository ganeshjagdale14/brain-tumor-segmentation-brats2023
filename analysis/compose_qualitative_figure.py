r"""
compose_qualitative_figure.py  -  accuracy figure for all three networks

Combines the panels saved by qualitative_grid_2dunet.py, qualitative_grid_3dunet.py
and qualitative_grid_nnunet.py (run those first) into one figure:
    FLAIR | Reference | 2D U-Net | 3D U-Net | nnU-Net
Only the rows listed in KEEP_ROWS are drawn (by default rows 3 and 4 of the four
picks, relabelled (a) and (b)). No axis ticks, one shared legend, colour-blind-safe
label colours, and the slice-level Dice of NCR / ED / ET under each prediction.

Output (analysis/outputs/figures): fig_accuracy.png (300 dpi) and fig_accuracy.pdf
"""
import os

# ─── PATHS to the three *_panels.npz files ──────────────────────────────────
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "figures")
NPZ = {
    "2D U-Net": os.path.join(FIG_DIR, "fig_grid_2dunet_panels.npz"),
    "3D U-Net": os.path.join(FIG_DIR, "fig_grid_3dunet_panels.npz"),
    "nnU-Net":  os.path.join(FIG_DIR, "fig_grid_nnunet_panels.npz"),
}
OUT_BASE = os.path.join(FIG_DIR, "fig_accuracy")
KEEP_ROWS = [2, 3]    # 0-based rows of the four picks
CROP = 128            # same display window as the grid scripts
FIG_WIDTH_IN = 7.16   # IEEE double-column width; use 3.5 for single column
OVERLAY = True        # True: labels drawn on FLAIR; False: label maps on a plain background
ALPHA = 0.60          # label opacity in overlay mode
# Okabe-Ito colour-blind-safe palette
COLORS = {"NCR": "#D55E00", "ED": "#56B4E9", "ET": "#F0E442"}
# ────────────────────────────────────────────────────────────────────────────

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

LABELS = {"NCR": 1, "ED": 2, "ET": 3}


def norm(sl):
    nz = sl[sl > 0]
    if nz.size < 10:
        return np.zeros_like(sl, dtype=float)
    lo, hi = np.percentile(nz, [1, 99])
    return np.clip((sl - lo) / max(hi - lo, 1e-6), 0, 1) * (sl > 0)


def window(gt, size):
    H, W = gt.shape
    if not size or size >= min(H, W):
        return slice(0, H), slice(0, W)
    xs, ys = np.nonzero(gt > 0)
    cx, cy = (int(round(xs.mean())), int(round(ys.mean()))) if xs.size else (H // 2, W // 2)
    x0 = int(np.clip(cx - size // 2, 0, H - size)); y0 = int(np.clip(cy - size // 2, 0, W - size))
    return slice(x0, x0 + size), slice(y0, y0 + size)


def to_rgb(hex_color):
    h = hex_color.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def label_image(lab, flair):
    """RGB image: FLAIR in grey with coloured labels (OVERLAY) or labels on black."""
    base = np.repeat(flair[..., None], 3, axis=2) if OVERLAY else np.zeros(lab.shape + (3,))
    out = base.copy()
    for name, v in LABELS.items():
        m = lab == v
        a = ALPHA if OVERLAY else 1.0
        out[m] = (1 - a) * base[m] + a * to_rgb(COLORS[name])
    return out


def dice(a, b):
    s = a.sum() + b.sum()
    return float("nan") if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def fmt(d):
    return "–" if np.isnan(d) else f"{d:.2f}"


def main():
    data = {m: np.load(p, allow_pickle=False) for m, p in NPZ.items()}
    picks = [list(d["picks"]) for d in data.values()]
    assert all(p == picks[0] for p in picks), f"the three scripts picked different slices: {picks}"
    picks = picks[0]
    ref = data["2D U-Net"]
    for m, d in data.items():
        for i in range(len(picks)):
            assert np.array_equal(d[f"gt_{i}"], ref[f"gt_{i}"]), f"{m}: reference slice {i} differs"
    keep = [k for k in KEEP_ROWS if 0 <= k < len(picks)]
    assert keep, f"KEEP_ROWS {KEEP_ROWS} selects no rows (the figure has {len(picks)})"

    n_rows, n_cols = len(keep), 5
    cell = FIG_WIDTH_IN / n_cols
    fig_h = cell * n_rows + 0.75
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(FIG_WIDTH_IN, fig_h), squeeze=False)
    fig.subplots_adjust(left=0.035, right=0.995, top=1 - 0.28 / fig_h, bottom=0.62 / fig_h,
                        wspace=0.03, hspace=0.16)
    titles = ["FLAIR", "Reference", "2D U-Net", "3D U-Net", "nnU-Net"]

    for i, k in enumerate(keep):          # i = new row position, k = row index in the .npz files
        gt_full = ref[f"gt_{k}"]
        xs, ys = window(gt_full, CROP)
        flair = norm(ref[f"image_{k}"])[xs, ys]
        panels = [(flair, dict(cmap="gray", vmin=0, vmax=1)),
                  (label_image(gt_full[xs, ys], flair), {})]
        for m in ("2D U-Net", "3D U-Net", "nnU-Net"):
            panels.append((label_image(data[m][f"pred_{k}"][xs, ys], flair), {}))
        for j, (arr, kw) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(np.rot90(arr), interpolation="nearest", **kw)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
            if i == 0:
                ax.set_title(titles[j], fontsize=8, pad=3)
            if j >= 2:
                m = titles[j]
                p, g = data[m][f"pred_{k}"], gt_full
                txt = " / ".join(fmt(dice(p == v, g == v)) for v in LABELS.values())
                ax.text(0.5, -0.02, txt, transform=ax.transAxes, ha="center", va="top", fontsize=5.5)
        axes[i, 0].text(-0.08, 0.5, f"({'abcdefgh'[i]})", transform=axes[i, 0].transAxes,
                        ha="right", va="center", fontsize=8)

    lax = fig.add_axes([0.0, 0.0, 1.0, 0.5 / fig_h]); lax.axis("off")
    items = [(n, COLORS[n]) for n in ("NCR", "ED", "ET")]
    x = 0.22
    for name, c in items:
        lax.add_patch(Rectangle((x, 0.35), 0.025, 0.35, color=c, ec="k", lw=0.4, transform=lax.transAxes))
        lax.text(x + 0.032, 0.52, name, fontsize=7, va="center", transform=lax.transAxes)
        x += 0.12
    lax.text(x + 0.02, 0.52, "Numbers: slice Dice NCR / ED / ET", fontsize=6.5, va="center",
             transform=lax.transAxes)

    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT_BASE}.{ext}", dpi=300)
    print("Rows:")
    for i, k in enumerate(keep):
        print(f"  ({'abcdefgh'[i]}) {picks[k].replace('|', '  slice ')}")
    print(f"Saved {OUT_BASE}.png and {OUT_BASE}.pdf")


if __name__ == "__main__":
    main()
