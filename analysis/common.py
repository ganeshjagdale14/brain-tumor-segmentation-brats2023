"""
common.py  -  shared helpers for the analysis scripts (regions, metrics, statistics).

Conventions (same as unet2d/utils/metrics_3d.py):
  WT = labels {1,2,3}, TC = {1,3}, ET = {3}
  both masks empty -> Dice 1; exactly one empty -> Dice 0
  Wilcoxon signed-rank (zero_method="wilcox"), Holm, bootstrap 10,000 (seed 42),
  rank-biserial effect size.
"""
import os
import numpy as np
import pandas as pd
import nibabel as nib
from scipy import ndimage
from scipy.stats import rankdata, wilcoxon

REGIONS = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}
SLICE_START, SLICE_END = 15, 140          # 2D U-Net trained slice range


# ─── I/O ────────────────────────────────────────────────────────────────────
def read_case_list(csv_path):
    return pd.read_csv(csv_path)["patient_id"].astype(str).tolist()


def gt_path(data_root, pid):
    return os.path.join(data_root, pid, f"{pid}-seg.nii.gz")


def image_path(data_root, pid, suffix="t2f"):
    return os.path.join(data_root, pid, f"{pid}-{suffix}.nii.gz")


def load_label(path):
    img = nib.load(path)
    lab = np.asarray(img.dataobj).astype(np.uint8)
    spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
    return lab, spacing


def save_label(lab, ref_path, out_path):
    ref = nib.load(ref_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    nib.save(nib.Nifti1Image(lab.astype(np.uint8), ref.affine, ref.header), out_path)


def region(lab, name):
    return np.isin(lab, REGIONS[name])


# ─── Per-case metrics ───────────────────────────────────────────────────────
def dice(p, g):
    sp, sg = p.sum(), g.sum()
    if sp == 0 and sg == 0:
        return 1.0
    return float(2.0 * np.logical_and(p, g).sum() / (sp + sg))


def _bbox(mask, margin, shape):
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, shape)
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def _surface(m):
    st = ndimage.generate_binary_structure(3, 1)
    return m & ~ndimage.binary_erosion(m, structure=st, border_value=0)


def boundary_f1(p, g, spacing, taus=(1.0, 2.0)):
    """Boundary F1 at tolerance tau (mm): a surface voxel counts as correct if
    it lies within tau of the other mask's surface. Both empty -> 1, one -> 0."""
    if not p.any() and not g.any():
        return {t: 1.0 for t in taus}
    if not p.any() or not g.any():
        return {t: 0.0 for t in taus}
    sl = _bbox(p | g, 3, p.shape)                       # all surface voxels lie inside
    ps, gs = _surface(p[sl]), _surface(g[sl])
    d_to_g = ndimage.distance_transform_edt(~gs, sampling=spacing)
    d_to_p = ndimage.distance_transform_edt(~ps, sampling=spacing)
    out = {}
    for t in taus:
        prec = float((d_to_g[ps] <= t).mean())
        rec = float((d_to_p[gs] <= t).mean())
        out[t] = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return out


def label_transitions(lab, sl):
    """Number of neighbouring-voxel label changes along x, y and z (slice axis)
    inside the bounding box sl, on the multi-label map."""
    a = lab[sl]
    tx = int((a[1:, :, :] != a[:-1, :, :]).sum())
    ty = int((a[:, 1:, :] != a[:, :-1, :]).sum())
    tz = int((a[:, :, 1:] != a[:, :, :-1]).sum())
    return tx, ty, tz


def components(p, g):
    """Connected components (26-conn.). Returns (#pred comps, #ref comps,
    #pred comps with no overlap with ref = spurious fragments,
    #ref comps with no overlap with pred = missed components)."""
    st = np.ones((3, 3, 3), bool)
    lp, n_p = ndimage.label(p, structure=st)
    lg, n_g = ndimage.label(g, structure=st)
    hit_p = set(np.unique(lp[g & (lp > 0)]))
    hit_g = set(np.unique(lg[p & (lg > 0)]))
    return n_p, n_g, n_p - len(hit_p - {0}), n_g - len(hit_g - {0})


def case_metrics(pred, gt, spacing):
    """All per-patient metrics for one prediction against the full reference."""
    vox_ml = float(np.prod(spacing)) / 1000.0
    row = {}
    for r in REGIONS:
        p, g = region(pred, r), region(gt, r)
        row[f"{r}_dice"] = dice(p, g)
        row[f"{r}_vol_ref_ml"] = g.sum() * vox_ml
        row[f"{r}_vol_pred_ml"] = p.sum() * vox_ml
        bf = boundary_f1(p, g, spacing)
        row[f"{r}_bf1_1mm"], row[f"{r}_bf1_2mm"] = bf[1.0], bf[2.0]
        n_p, n_g, spur, miss = components(p, g)
        row.update({f"{r}_ncomp_pred": n_p, f"{r}_ncomp_ref": n_g,
                    f"{r}_spurious_frag": spur, f"{r}_missed_comp": miss})
        outside = g.copy()
        outside[:, :, SLICE_START:SLICE_END] = False
        row[f"{r}_ref_vox_outside_15_139"] = int(outside.sum())
    union = (pred > 0) | (gt > 0)
    if union.any():
        sl = _bbox(union, 1, pred.shape)
        px, py, pz = label_transitions(pred, sl)
        gx, gy, gz = label_transitions(gt, sl)
        row.update({"trans_z_pred": pz, "trans_z_ref": gz,
                    "trans_xy_pred": (px + py) / 2, "trans_xy_ref": (gx + gy) / 2})
    else:
        row.update({k: np.nan for k in ("trans_z_pred", "trans_z_ref",
                                        "trans_xy_pred", "trans_xy_ref")})
    return row


# ─── Statistics ───────────────────────────────
def rank_biserial(d):
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    rk = rankdata(np.abs(d))
    wp, wm = rk[d > 0].sum(), rk[d < 0].sum()
    return (wp - wm) / (wp + wm)


def bootstrap_ci(x, stat=np.mean, n_boot=10_000, seed=42):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, (n_boot, x.size))
    vals = np.apply_along_axis(stat, 1, x[idx]) if stat is not np.mean else x[idx].mean(1)
    return np.percentile(vals, [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = p.size
    adj, run = np.empty(m), 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def paired_test(a, b):
    """a, b aligned per-patient arrays. Returns dict for d = a - b."""
    d = np.asarray(a, float) - np.asarray(b, float)
    keep = ~np.isnan(d)
    d = d[keep]
    p = wilcoxon(d, zero_method="wilcox").pvalue if np.any(d != 0) else 1.0
    lo, hi = bootstrap_ci(d)
    return {"n_paired": d.size, "mean_diff": d.mean(), "ci95_low": lo, "ci95_high": hi,
            "median_diff": np.median(d), "p_raw": p, "r_rb": rank_biserial(d)}


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def lins_ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(), y.var()
    cov = ((x - mx) * (y - my)).mean()
    return 2 * cov / (vx + vy + (mx - my) ** 2)
