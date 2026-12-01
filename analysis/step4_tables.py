"""
step4_tables.py  -  result tables from the per-patient metrics

Reads outputs/metrics/<model>.csv (written by step3) and, if present,
outputs/timing/<model>.csv (written by steps 1a, 1b and 2), and writes
four tables as .csv to outputs/tables/:

  accuracy.csv          Dice (mean ± SD) per region, change between the
                        networks in Dice points, parameters, time, GPU memory
  reliability.csv       failures (Dice < 0.5), mean Dice of the worst 10%,
                        median TC Dice
  missing_sequence.csv  mean Dice with one input sequence set to zero
  volume_agreement.csv  Bland-Altman bias and limits of agreement, Lin's CCC
                        with a bootstrap 95% CI, median absolute volume error

Statistics: the 2D U-Net and nnU-Net were tested on the same patients and are
compared with the paired Wilcoxon signed-rank test; pairs involving the 3D
U-Net use the Mann-Whitney U test. p-values are Holm-adjusted within each
family of 9 tests (3 pairs x 3 regions).

Usage:  python step4_tables.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

import paths_config as P
import common as C

TAGS = list(P.MODELS)                 # 2d_unet, 3d_unet, nnunet
REG = list(C.REGIONS)                 # WT, TC, ET
PAIRS = [("2d_unet", "3d_unet"), ("3d_unet", "nnunet"), ("2d_unet", "nnunet")]
FAIL = 0.5                            # Dice below this = failed segmentation
N_BOOT = 2000                         # bootstrap resamples for the CCC interval


def load_metrics(tag):
    f = os.path.join(P.METRIC_DIR, f"{tag}.csv")
    return pd.read_csv(f).set_index("patient_id") if os.path.exists(f) else None


def load_timing(tag):
    f = os.path.join(P.TIMING_DIR, f"{tag}.csv")
    if not os.path.exists(f):
        return None
    t = pd.read_csv(f)
    return t.iloc[3:] if len(t) > 6 else t        # first 3 cases are warm-up


def compare(M, a, b, col):
    """p-value for the difference between models a and b in column col."""
    x, y = M[a][col], M[b][col]
    shared = x.index.intersection(y.index)
    if len(shared) == len(x) == len(y):           # same patients -> paired test
        d = (y.loc[shared] - x.loc[shared]).dropna()
        return wilcoxon(d, zero_method="wilcox").pvalue if np.any(d != 0) else 1.0
    return mannwhitneyu(x.dropna(), y.dropna(), alternative="two-sided").pvalue


def p_family(M, make_col):
    """Holm-adjusted p-values for all pairs and regions: {(a, b, region): p}."""
    keys = [(a, b, r) for a, b in PAIRS for r in REG]
    raw = [compare(M, a, b, make_col(M, r)) for a, b, r in keys]
    return dict(zip(keys, C.holm(raw)))


def fmt_p(p):
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


# ─── accuracy ───────────────────────────────────────────────────────────────
def accuracy(M):
    rows = []
    for tag in TAGS:
        df, tm = M[tag], load_timing(tag)
        row = {"Network": P.MODELS[tag], "n": str(len(df)),
               "Params (M)": f"{P.PARAMS[tag] / 1e6:.2f}",
               "Time (s)": "-" if tm is None else f"{tm['seconds'].median():.1f}",
               "Mem. (GB)": "-" if tm is None or tm["peak_gpu_mb"].isna().all()
               else f"{tm['peak_gpu_mb'].max() / 1024:.1f}"}
        for r in REG:
            d = df[f"{r}_dice"]
            row[f"Dice {r}"] = f"{d.mean():.4f} ± {d.std(ddof=0):.3f}"
        rows.append(row)

    p = p_family(M, lambda M, r: f"{r}_dice")
    for a, b in PAIRS:
        row = {"Network": f"Δ {P.MODELS[a]} → {P.MODELS[b]}", "n": ""}
        for r in REG:
            gain = 100 * (M[b][f"{r}_dice"].mean() - M[a][f"{r}_dice"].mean())
            row[f"Dice {r}"] = f"{gain:+.2f} (p = {fmt_p(p[(a, b, r)])})"
        rows.append(row)
    out = pd.DataFrame(rows)
    print(out.to_string(index=False), "\n")
    return out


# ─── reliability ────────────────────────────────────────────────────────────
def worst10(x):
    """Mean of the lowest round(10% of n) values."""
    x = np.sort(np.asarray(x, float))
    return x[: max(1, int(round(0.1 * x.size)))].mean()


def reliability(M):
    rows = {}
    for tag in TAGS:
        df = M[tag]
        tc = df["TC_dice"]
        et = df.loc[df["ET_vol_ref_ml"] > 0, "ET_dice"]          # patients with an ET
        n_tc, n_et = int((tc < FAIL).sum()), int((et < FAIL).sum())
        rows[P.MODELS[tag]] = {
            "TC failures, n (%)": f"{n_tc} ({100 * n_tc / len(tc):.1f})",
            "ET failures, n (%)": f"{n_et} ({100 * n_et / len(et):.1f})",
            "Worst-10% mean Dice, TC": f"{worst10(tc):.3f}",
            "Worst-10% mean Dice, ET": f"{worst10(et):.3f}",
            "Median Dice, TC": f"{tc.median():.3f}",
            "Patients with ET": len(et),
        }
    out = pd.DataFrame(rows)
    print(out.to_string(), "\n")
    return out.reset_index().rename(columns={"index": "Measure"})


# ─── missing sequences ──────────────────────────────────────────────────────
def missing_sequence(M):
    rows = []
    for drop in [None] + P.DROPS:
        row = {"Input": "All sequences" if drop is None else f"Without {P.DROP_LABEL[drop]}"}
        for tag in TAGS:
            df = M[tag] if drop is None else load_metrics(f"{tag}_drop_{drop}")
            for r in REG:
                row[f"{P.MODELS[tag]} {r}"] = "-" if df is None else f"{df[f'{r}_dice'].mean():.3f}"
        rows.append(row)
    out = pd.DataFrame(rows)
    print(out.to_string(index=False), "\n")
    return out


# ─── volume agreement ───────────────────────────────────────────────────────
def ccc_ci(x, y, n_boot=N_BOOT, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, (n_boot, x.size))
    vals = [C.lins_ccc(x[i], y[i]) for i in idx]
    return np.percentile(vals, [2.5, 97.5])


def volume_agreement(M):
    rows = []
    for tag in TAGS:
        df = M[tag]
        for r in REG:
            ref = df[f"{r}_vol_ref_ml"].to_numpy(float)
            pred = df[f"{r}_vol_pred_ml"].to_numpy(float)
            diff = pred - ref
            lo, hi = ccc_ci(ref, pred)
            has = ref > 0
            rel = 100 * np.abs(diff[has]) / ref[has]
            rows.append({"Network": P.MODELS[tag], "Region": r,
                         "Bias (ml)": f"{diff.mean():+.2f}",
                         "LoA (± ml)": f"{1.96 * diff.std(ddof=1):.1f}",
                         "CCC [95% CI]": f"{C.lins_ccc(ref, pred):.3f} [{lo:.3f}, {hi:.3f}]",
                         "Median error (%)": f"{np.median(rel):.1f}"})

    def abs_err_col(M, r):
        for tag in TAGS:
            M[tag][f"{r}_abs_vol_err"] = (M[tag][f"{r}_vol_pred_ml"] - M[tag][f"{r}_vol_ref_ml"]).abs()
        return f"{r}_abs_vol_err"
    p = p_family(M, abs_err_col)
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    print("absolute volume error, Holm-adjusted p:")
    for (a, b, r), v in p.items():
        print(f"  {P.MODELS[a]:>8} vs {P.MODELS[b]:<8} {r}: {fmt_p(v)}")
    print()
    return out


def main():
    M = {tag: load_metrics(tag) for tag in TAGS}
    missing = [t for t, m in M.items() if m is None]
    if missing:
        raise SystemExit(f"run step3 first, missing metrics for: {missing}")
    for name, fn in [("accuracy", accuracy), ("reliability", reliability),
                     ("missing_sequence", missing_sequence), ("volume_agreement", volume_agreement)]:
        print(f"── {name} " + "─" * 50)
        fn(M).to_csv(os.path.join(P.TABLE_DIR, f"{name}.csv"), index=False)
    print(f"tables written to {P.TABLE_DIR}")


if __name__ == "__main__":
    main()
