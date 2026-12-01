r"""
step5_example_figures.py  -  example figures for failures and for volume errors.

Same style as the accuracy figure (compose_qualitative_figure.py): 7.16 in wide,
128 x 128 window around the tumor, labels drawn on the MR image,
NCR #D55E00, ED #56B4E9, ET #F0E442, one shared legend.

Failure figure
    Rows: test patients on which the 2D U-Net fails on the tumor core
    (patient-level TC Dice < 0.5) while both volumetric networks succeed
    (TC Dice >= 0.65). Only patients in the test sets of all three networks
    can be used.
    Columns: T1c | Reference | 2D U-Net | 3D U-Net | nnU-Net
    Slice: the axial slice with the largest reference tumor-core area.
    Numbers: patient-level TC Dice, from metrics/<model>.csv.

Volume figure
    Rows: test patients with a tumor volume of at least 10 ml on which the
    2D U-Net is off by >= 15 % while both volumetric networks stay within 8 %
    (WT and TC are searched separately).
    Columns: FLAIR | Reference | 2D U-Net | 3D U-Net | nnU-Net | tumor area per
    axial slice (the area under each curve is the tumor volume).
    Slice shown: where the 2D U-Net area differs most from the reference
    (dotted line in the profile).
    Numbers: region volume in ml and its % error, from metrics/<model>.csv.

Usage:
    python step5_example_figures.py                        # both figures, automatic picks
    python step5_example_figures.py --fig failures
    python step5_example_figures.py --fig volume
    python step5_example_figures.py --failure-pids BraTS-GLI-01509-000 BraTS-GLI-00530-000
    python step5_example_figures.py --volume-picks BraTS-GLI-01058-000:WT BraTS-GLI-00742-000:TC

Outputs (outputs/figures):
    fig_failures.png / .pdf
    fig_volume.png / .pdf
    selection_failures.csv, selection_volume.csv   (the numbers behind each row)
"""
import argparse
import os

import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import paths_config as P  # noqa: E402
import common as C  # noqa: E402

# ─── settings (same as the accuracy figure) ──────────────────────────────
FIG_WIDTH_IN = 7.16
CROP = 128
ALPHA = 0.60
COLORS = {1: "#D55E00", 2: "#56B4E9", 3: "#F0E442"}          # NCR, ED, ET
NAMES = {1: "NCR", 2: "ED", 3: "ET"}
MODEL_COL = {"2d_unet": "#2a78d6", "3d_unet": "#eb6834", "nnunet": "#1baf7a"}
MODEL_LS = {"2d_unet": "-", "3d_unet": "--", "nnunet": "-."}
TAGS = ["2d_unet", "3d_unet", "nnunet"]
# Patients already shown in the accuracy figure (not repeated here).
ACCURACY_FIG_PIDS = ["BraTS-GLI-00533-000", "BraTS-GLI-01438-000",
             "BraTS-GLI-00810-000", "BraTS-GLI-01496-000"]

# Selection rules
FAIL_DICE = 0.5          # 2D TC Dice below this = failure
OK_DICE = 0.65           # both volumetric models at least this TC Dice
FAIL_N = 4
VOL_MIN_ML = 10.0       # reference volume of the region
VOL_2D_ERR = 15.0       # |% error| of the 2D U-Net at least this
VOL_3D_ERR = 8.0        # |% error| of 3D U-Net and nnU-Net at most this
VOL_N = {"WT": 2, "TC": 1}

plt.rcParams.update({"font.family": "sans-serif", "font.size": 7, "pdf.fonttype": 42,
                     "axes.linewidth": 0.4})


# ─── helpers ────────────────────────────────────────────────────────────────
def load_metrics():
    M = {t: pd.read_csv(os.path.join(P.METRIC_DIR, f"{t}.csv"), dtype={"patient_id": str})
         .set_index("patient_id") for t in TAGS}
    shared = M["2d_unet"].index.intersection(M["3d_unet"].index).intersection(M["nnunet"].index)
    return M, shared


def load_vol(path):
    return np.asarray(nib.load(path).dataobj).astype(np.float32)


def load_case(pid, img_suffix):
    gt, _ = C.load_label(C.gt_path(P.DATA_ROOT, pid))
    preds = {t: C.load_label(os.path.join(P.MASK_DIR, t, f"{pid}.nii.gz"))[0] for t in TAGS}
    img = load_vol(C.image_path(P.DATA_ROOT, pid, img_suffix))
    for t, p in preds.items():
        assert p.shape == gt.shape, f"{pid} {t}: mask shape {p.shape} != reference {gt.shape}"
    return img, gt, preds


def norm(sl):
    nz = sl[sl > 0]
    if nz.size < 10:
        return np.zeros_like(sl, dtype=float)
    lo, hi = np.percentile(nz, [1, 99])
    return np.clip((sl - lo) / max(hi - lo, 1e-6), 0, 1) * (sl > 0)


def window(mask2d, size=CROP):
    H, W = mask2d.shape
    xs, ys = np.nonzero(mask2d)
    cx, cy = (int(round(xs.mean())), int(round(ys.mean()))) if xs.size else (H // 2, W // 2)
    x0 = int(np.clip(cx - size // 2, 0, H - size))
    y0 = int(np.clip(cy - size // 2, 0, W - size))
    return slice(x0, x0 + size), slice(y0, y0 + size)


def overlay(base, lab):
    rgb = np.repeat(base[..., None], 3, axis=2)
    for k, c in COLORS.items():
        m = lab == k
        rgb[m] = (1 - ALPHA) * rgb[m] + ALPHA * np.array(to_rgb(c))
    return rgb


def show(ax, arr, **kw):
    ax.imshow(np.rot90(arr), interpolation="nearest", **kw)   # same orientation as Fig. 1
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)


def label_legend(fig, y, extra=None):
    h = [Patch(facecolor=COLORS[k], edgecolor="k", linewidth=0.4, label=NAMES[k]) for k in (1, 2, 3)]
    if extra:
        h += extra
    fig.legend(handles=h, loc="lower center", ncol=len(h), frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, y), handlelength=1.2, columnspacing=1.4)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(P.FIG_DIR, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print(f"  saved {os.path.join(P.FIG_DIR, name)}.png / .pdf")


# ─── Failure figure ────────────────────────────────────────────────────────────
def pick_failures(M, shared, n=FAIL_N):
    d = pd.DataFrame({t: M[t].loc[shared, "TC_dice"] for t in TAGS})
    d = d[~d.index.isin(ACCURACY_FIG_PIDS)]
    ok = d[(d["2d_unet"] < FAIL_DICE) & (d["3d_unet"] >= OK_DICE) & (d["nnunet"] >= OK_DICE)].copy()
    ok["gain"] = ok[["3d_unet", "nnunet"]].min(axis=1) - ok["2d_unet"]
    ok = ok.sort_values("gain", ascending=False)
    print(f"Failure figure: {len(ok)} shared test patients with 2D TC Dice < {FAIL_DICE} "
          f"and both volumetric models >= {OK_DICE}")
    if len(ok) < n:
        print(f"  WARNING: only {len(ok)} patients meet the rule; showing all of them.")
    return list(ok.index[:n])


def fig_failures(M, pids):
    rows = len(pids)
    cell = FIG_WIDTH_IN / 5
    fig_h = cell * rows + 0.62
    fig, axes = plt.subplots(rows, 5, figsize=(FIG_WIDTH_IN, fig_h), squeeze=False)
    fig.subplots_adjust(left=0.035, right=0.995, top=1 - 0.24 / fig_h, bottom=0.50 / fig_h,
                        wspace=0.03, hspace=0.20)
    titles = ["T1c", "Reference", "2D U-Net", "3D U-Net", "nnU-Net"]
    rec = []
    for i, pid in enumerate(pids):
        img, gt, preds = load_case(pid, "t1c")
        tc_area = C.region(gt, "TC").sum(axis=(0, 1))
        z = int(np.argmax(tc_area))
        xs, ys = window(gt[:, :, z] > 0)
        base = norm(img[:, :, z])[xs, ys]
        panels = [(base, dict(cmap="gray", vmin=0, vmax=1)), (overlay(base, gt[:, :, z][xs, ys]), {})]
        panels += [(overlay(base, preds[t][:, :, z][xs, ys]), {}) for t in TAGS]
        for j, (arr, kw) in enumerate(panels):
            ax = axes[i, j]
            show(ax, arr, **kw)
            if i == 0:
                ax.set_title(titles[j], fontsize=8, pad=3)
            if j >= 2:
                t = TAGS[j - 2]
                d_tc = M[t].loc[pid, "TC_dice"]
                fail = d_tc < FAIL_DICE
                ax.text(0.5, -0.03, f"TC Dice {d_tc:.2f}" + ("  (failure)" if fail else ""),
                        transform=ax.transAxes, ha="center", va="top", fontsize=6,
                        color="#b00020" if fail else "black", fontweight="bold" if fail else "normal")
        axes[i, 0].text(-0.08, 0.5, f"({'abcdefgh'[i]})", transform=axes[i, 0].transAxes,
                        ha="right", va="center", fontsize=8)
        r = {"row": "abcdefgh"[i], "patient_id": pid, "slice": z,
             "TC_ref_ml": round(M["2d_unet"].loc[pid, "TC_vol_ref_ml"], 2)}
        r.update({f"TC_dice_{t}": round(M[t].loc[pid, "TC_dice"], 4) for t in TAGS})
        rec.append(r)
    label_legend(fig, 0.0)
    fig.text(0.995, 0.012, "Numbers: patient-level tumor-core Dice", ha="right", fontsize=6.5)
    save(fig, "fig_failures")
    pd.DataFrame(rec).to_csv(os.path.join(P.FIG_DIR, "selection_failures.csv"), index=False)
    return rec


# ─── Volume figure ────────────────────────────────────────────────────────────
def pct_err(M, t, pid, reg):
    ref = M[t].loc[pid, f"{reg}_vol_ref_ml"]
    return 100.0 * (M[t].loc[pid, f"{reg}_vol_pred_ml"] - ref) / ref


def pick_volume(M, shared, exclude):
    picks = []
    for reg, n in VOL_N.items():
        rows = []
        for pid in shared:
            if pid in exclude or pid in ACCURACY_FIG_PIDS:
                continue
            ref = M["2d_unet"].loc[pid, f"{reg}_vol_ref_ml"]
            if ref < VOL_MIN_ML:
                continue
            e = {t: pct_err(M, t, pid, reg) for t in TAGS}
            if abs(e["2d_unet"]) >= VOL_2D_ERR and abs(e["3d_unet"]) <= VOL_3D_ERR \
                    and abs(e["nnunet"]) <= VOL_3D_ERR:
                ml = abs(M["2d_unet"].loc[pid, f"{reg}_vol_pred_ml"] - ref)
                rows.append((ml, pid))
        rows.sort(reverse=True)
        print(f"Volume figure, {reg}: {len(rows)} shared test patients meet the rule "
              f"(ref >= {VOL_MIN_ML} ml, |2D err| >= {VOL_2D_ERR}%, |3D|,|nnU| <= {VOL_3D_ERR}%)")
        if len(rows) < n:
            print(f"  WARNING: only {len(rows)} {reg} patients meet the rule.")
        picks += [(pid, reg) for _, pid in rows[:n]]
    return picks


def fig_volume(M, picks):
    rows = len(picks)
    W = FIG_WIDTH_IN
    tile = 0.92                       # inches per image tile
    x_prof = 0.30 + 5 * (tile + 0.02) + 0.40   # left edge of the profile plot
    prof_w = W - x_prof - 0.06                  # profile plot width
    row_h = tile + 0.30
    fig_h = rows * row_h + 0.55
    fig = plt.figure(figsize=(W, fig_h))
    titles = ["FLAIR", "Reference", "2D U-Net", "3D U-Net", "nnU-Net"]
    rec = []
    for i, (pid, reg) in enumerate(picks):
        img, gt, preds = load_case(pid, "t2f")
        g = C.region(gt, reg)
        areas = {"ref": g.sum(axis=(0, 1)) / 100.0}                     # cm^2 per 1-mm slice
        for t in TAGS:
            areas[t] = C.region(preds[t], reg).sum(axis=(0, 1)) / 100.0
        diff = np.abs(areas["2d_unet"] - areas["ref"])
        z = int(np.argmax(diff)) if diff.max() > 0 else int(np.argmax(areas["ref"]))
        xs, ys = window(gt[:, :, z] > 0)
        base = norm(img[:, :, z])[xs, ys]
        top = 1 - (0.26 + i * row_h) / fig_h
        bottom = top - tile / fig_h
        panels = [(base, dict(cmap="gray", vmin=0, vmax=1)), (overlay(base, gt[:, :, z][xs, ys]), {})]
        panels += [(overlay(base, preds[t][:, :, z][xs, ys]), {}) for t in TAGS]
        for j, (arr, kw) in enumerate(panels):
            ax = fig.add_axes([(0.30 + j * (tile + 0.02)) / W, bottom, tile / W, tile / fig_h])
            show(ax, arr, **kw)
            if i == 0:
                ax.set_title(titles[j], fontsize=8, pad=3)
            if j == 1:
                v = M["2d_unet"].loc[pid, f"{reg}_vol_ref_ml"]
                ax.text(0.5, -0.03, f"{reg} {v:.1f} ml", transform=ax.transAxes,
                        ha="center", va="top", fontsize=6)
            if j >= 2:
                t = TAGS[j - 2]
                v = M[t].loc[pid, f"{reg}_vol_pred_ml"]
                e = pct_err(M, t, pid, reg)
                big = abs(e) >= VOL_2D_ERR
                ax.text(0.5, -0.03, f"{v:.1f} ml ({e:+.0f}%)", transform=ax.transAxes,
                        ha="center", va="top", fontsize=6, color="#b00020" if big else "black",
                        fontweight="bold" if big else "normal")
        fig.text(0.05 / W, (top + bottom) / 2, f"({'abcdefgh'[i]})", fontsize=8, va="center")
        # per-slice area profile
        pa = fig.add_axes([x_prof / W, bottom + 0.04 / fig_h, prof_w / W, (tile - 0.04) / fig_h])
        nzs = np.nonzero(np.maximum.reduce([areas[k] for k in areas]) > 0)[0]
        zr = np.arange(max(nzs.min() - 3, 0), min(nzs.max() + 4, len(areas["ref"])))
        pa.fill_between(zr, areas["ref"][zr], color="#d9d9d9", lw=0)
        pa.plot(zr, areas["ref"][zr], color="black", lw=1.1, label="Reference")
        for t in TAGS:
            pa.plot(zr, areas[t][zr], color=MODEL_COL[t], ls=MODEL_LS[t], lw=1.0, label=P.MODELS[t])
        pa.axvline(z, color="#777777", ls=":", lw=0.8)
        pa.set_xlim(zr[0], zr[-1]); pa.set_ylim(bottom=0)
        pa.tick_params(labelsize=5.5, length=2, pad=1)
        pa.set_ylabel(f"{reg} area (cm$^2$)", fontsize=6, labelpad=1)
        if i == rows - 1:
            pa.set_xlabel("axial slice", fontsize=6, labelpad=1)
        for s in ("top", "right"):
            pa.spines[s].set_visible(False)
        pa.grid(color="#eeeeee", lw=0.4)
        if i == 0:
            pa.set_title("Area per axial slice", fontsize=8, pad=3)
        r = {"row": "abcdefgh"[i], "patient_id": pid, "region": reg, "slice": z,
             "ref_ml": round(M["2d_unet"].loc[pid, f"{reg}_vol_ref_ml"], 2)}
        for t in TAGS:
            r[f"{t}_ml"] = round(M[t].loc[pid, f"{reg}_vol_pred_ml"], 2)
            r[f"{t}_err_pct"] = round(pct_err(M, t, pid, reg), 1)
        rec.append(r)
    extra = [Line2D([0], [0], color="black", lw=1.1, label="Reference")] + \
            [Line2D([0], [0], color=MODEL_COL[t], ls=MODEL_LS[t], lw=1.0, label=P.MODELS[t]) for t in TAGS]
    label_legend(fig, 0.0, extra)
    save(fig, "fig_volume")
    pd.DataFrame(rec).to_csv(os.path.join(P.FIG_DIR, "selection_volume.csv"), index=False)
    return rec


# ─── main ───────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", choices=["failures", "volume", "both"], default="both")
    ap.add_argument("--failure-pids", nargs="*", default=None, help="override the automatic rows of the failure figure")
    ap.add_argument("--volume-picks", nargs="*", default=None, help="override, e.g. BraTS-GLI-01237-000:WT")
    a = ap.parse_args()

    M, shared = load_metrics()
    print(f"{len(shared)} patients are in all three test sets (the only ones that can show all three models).")
    used = []
    if a.fig in ("failures", "both"):
        pids = a.failure_pids or pick_failures(M, shared)
        for p in pids:
            assert p in shared, f"{p} is not in all three test sets"
        print("Failure figure rows:")
        for r in fig_failures(M, pids):
            print(f"  ({r['row']}) {r['patient_id']}  slice {r['slice']}  TC Dice 2D/3D/nnU = "
                  f"{r['TC_dice_2d_unet']:.2f} / {r['TC_dice_3d_unet']:.2f} / {r['TC_dice_nnunet']:.2f}")
        used = pids
    if a.fig in ("volume", "both"):
        if a.volume_picks:
            picks = [tuple(s.split(":")) for s in a.volume_picks]
        else:
            picks = pick_volume(M, shared, exclude=used)
        for p, reg in picks:
            assert p in shared, f"{p} is not in all three test sets"
            assert reg in C.REGIONS, f"unknown region {reg}"
        print("Volume figure rows:")
        for r in fig_volume(M, picks):
            print(f"  ({r['row']}) {r['patient_id']}  {r['region']}  slice {r['slice']}  ref {r['ref_ml']} ml; "
                  f"2D {r['2d_unet_err_pct']:+.1f}%, 3D {r['3d_unet_err_pct']:+.1f}%, nnU {r['nnunet_err_pct']:+.1f}%")
    print("Done.")


if __name__ == "__main__":
    main()
