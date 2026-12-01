r"""
plot_training_curve.py  --  nnU-Net training curve

Reads an nnU-Net training log and draws two panels:
  left : train loss (solid) / val loss (dashed)  (nnU-Net's loss is negative by its own convention)
  right: validation pseudo-Dice per label (NCR / ED / ET)
All epochs in the log are shown; nothing is smoothed.

LOG_PATH can be:
  * a training_log_*.txt file written by nnU-Net, e.g.
      $nnUNet_results/Dataset001_BraTS2023GLI/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres/fold_0/training_log_<date>.txt
  * the fold folder (all training_log_*.txt inside are read; if an epoch appears twice the newer file wins)
  * a notebook (.ipynb) that printed the training output
"""
import os, re, json, glob
import numpy as np
import matplotlib.pyplot as plt

# ------------------------------ EDIT ONLY THIS ------------------------------
LOG_PATH = os.path.join(os.environ.get("nnUNet_results", "path/to/nnUNet_results"), "Dataset001_BraTS2023GLI",
                        "nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres", "fold_0")
OUT_DIR = "."                    # where the figure is saved
# -----------------------------------------------------------------------------

# a line like "2026-08-31 17:33:43.307936: Epoch 12 " (nnU-Net's own file has a trailing space; Windows may add \r)
EPOCH_LINE = re.compile(r"^[ \t]*(?:\d{4}-\d{1,2}-\d{1,2} [\d:.]+:[ \t]*)?Epoch[ \t]+(\d+)[ \t\r]*$", re.M)


def read_text(path):
    if path.lower().endswith(".ipynb"):
        nb = json.load(open(path, encoding="utf-8"))
        best, best_n = "", -1
        for c in nb["cells"]:
            t = ""
            for o in c.get("outputs", []):
                if o.get("output_type") == "stream":
                    s = o["text"]; t += "".join(s) if isinstance(s, list) else s
            n = len(EPOCH_LINE.findall(t))
            if n > best_n:
                best, best_n = t, n
        return best
    return open(path, encoding="utf-8", errors="replace").read()


def parse(text):
    rows = {}
    marks = list(EPOCH_LINE.finditer(text))
    for k, m in enumerate(marks):
        block = text[m.end(): marks[k + 1].start() if k + 1 < len(marks) else len(text)]
        try:
            lr = float(re.search(r"Current learning rate:\s*([-\d.eE+]+)", block).group(1))
            tr = float(re.search(r"train_loss\s+(-?[\d.eE+-]+)", block).group(1))
            va = float(re.search(r"val_loss\s+(-?[\d.eE+-]+)", block).group(1))
            pd_txt = re.search(r"Pseudo dice\s*\[(.*?)\]\s*$", block, re.M).group(1)
            pd = [float(x) for x in re.findall(r"nan|-?\d+\.\d+(?:e-?\d+)?|-?\d+", re.sub(r"np\.float\d+\(", "(", pd_txt))]
            sec = float(re.search(r"Epoch time:\s*([\d.]+)", block).group(1))
        except (AttributeError, ValueError):
            continue                                   # incomplete block -> skipped, never guessed
        if len(pd) >= 3:
            rows[int(m.group(1)) + 1] = dict(epoch=int(m.group(1)) + 1, lr=lr, train=tr, val=va, pd=pd[:3], sec=sec)
    return rows


# ---- collect the log text (one file, a folder of logs, or the notebook)
if os.path.isdir(LOG_PATH):
    files = sorted(glob.glob(os.path.join(LOG_PATH, "training_log_*.txt")), key=os.path.getmtime)
else:
    files = [LOG_PATH]
if not files or not all(os.path.exists(f) for f in files):
    raise SystemExit(f"Log not found: {LOG_PATH}\nFix LOG_PATH at the top of the script.")
data = {}
for f in files:
    text = read_text(f)
    got = parse(text)
    print(f"{os.path.basename(f)}: {os.path.getsize(f)/1024:.0f} KB, {len(got)} epochs parsed")
    if not got:
        hits = [l for l in text.splitlines() if "Epoch" in l][:6]
        print("  Lines containing 'Epoch' in this file (first 6):")
        for l in hits:
            print("   ", repr(l))
        print("  If these look different from  '2026-08-31 17:33:43: Epoch 0'  send me these lines.")
    data.update(got)                                   # later file wins
if not data:
    raise SystemExit("No epochs could be read from the log(s) above. Check LOG_PATH points to the fold_0 training log "
                     "(not debug.json / progress.png) or to the notebook.")

rows = [data[e] for e in sorted(data)]
ep = np.array([r["epoch"] for r in rows])
tr = np.array([r["train"] for r in rows]); va = np.array([r["val"] for r in rows])
pdv = np.array([r["pd"] for r in rows])                # columns: label 1 NCR, 2 ED, 3 ET

fig, axes = plt.subplots(1, 2, figsize=(18, 6.4))
ax = axes[0]
ax.plot(ep, tr, color="steelblue", lw=2, label="Train")
ax.plot(ep, va, color="coral", lw=2, ls="--", label="Val")
ax.set_title("Loss curves", fontsize=13)
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss (Dice + CE; nnU-Net sign convention, lower = better)")
ax.grid(alpha=0.3); ax.legend(frameon=True)
ax = axes[1]
for j, (nm, c) in enumerate((("NCR", "#2a788e"), ("ED", "#22a884"), ("ET", "#d4a900"))):
    ax.plot(ep, pdv[:, j], color=c, lw=2, label=nm)
ax.set_title("Validation pseudo-Dice (per label) \u2014 NCR / ED / ET", fontsize=13)
ax.set_xlabel("Epoch"); ax.set_ylabel("Pseudo-Dice"); ax.set_ylim(0, 1.0)
ax.grid(alpha=0.3); ax.legend(frameon=True, loc="lower right")
fig.suptitle("nnU-Net v2 (3d_fullres, fold 0) Training \u2014 BraTS 2023 GLI", fontsize=15, fontweight="bold")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT_DIR, f"fig_training_nnunet.{ext}"), dpi=300, bbox_inches="tight")
print(f"{len(rows)} epochs plotted ({ep[0]}-{ep[-1]}), total time {sum(r['sec'] for r in rows)/3600:.2f} h, "
      f"LR {rows[0]['lr']} -> {rows[-1]['lr']}")
print("Saved:", os.path.abspath(os.path.join(OUT_DIR, "fig_training_nnunet.png")))
plt.show()
