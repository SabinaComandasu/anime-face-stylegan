"""Builds the figures of the paper from the CSV logs and the saved result grids."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
RUNS = ["dcgan", "stylegan", "stylegan_small", "stylegan_perc"]
LABEL = {"dcgan": "DCGAN", "stylegan": "StyleGAN", "stylegan_small": "StyleGAN-S", "stylegan_perc": "StyleGAN+P"}
COL = {"dcgan": "#7f7f7f", "stylegan": "#1f77b4", "stylegan_small": "#2ca02c", "stylegan_perc": "#d62728"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.edgecolor": "black", "axes.labelcolor": "black", "text.color": "black",
    "xtick.color": "black", "ytick.color": "black", "legend.frameon": False, "savefig.dpi": 300,
})

# ---- truncation curves
t = pd.read_csv(ROOT / "results" / "truncation.csv")
fig, ax = plt.subplots(1, 3, figsize=(6.6, 1.9))
for m in ["dcgan", "stylegan"]:
    d = t[t.Model == m].sort_values("psi")
    ax[0].plot(d.psi, d.FID, "o-", ms=2.8, color=COL[m], label=LABEL[m])
    ax[1].plot(d.psi, d.Precision, "o-", ms=2.8, color=COL[m], label=LABEL[m])
    ax[2].plot(d.psi, d.Recall, "o-", ms=2.8, color=COL[m], label=LABEL[m])
ax[0].set_yscale("log"); ax[0].set_ylabel("FID (log scale)")
ax[1].set_ylabel("Precision"); ax[2].set_ylabel("Recall")
for a, l in zip(ax, "abc"):
    a.set_xlabel(r"Truncation $\psi$"); a.set_title(f"({l})", loc="left")
ax[0].legend(loc="upper right")
fig.tight_layout(w_pad=1.2); fig.savefig(OUT / "fig_truncation.png"); plt.close(fig)

# ---- per-epoch training losses
fig, ax = plt.subplots(1, 3, figsize=(6.6, 1.9))
for m in RUNS:
    l = pd.read_csv(ROOT / "runs" / m / "losses.csv")
    l = l[l.epoch >= 0]
    e = l.groupby("epoch")[["d_loss", "g_loss", "d_x", "d_g_z"]].mean()
    x = e.index + 1
    ax[0].plot(x, e.d_loss, color=COL[m], label=LABEL[m])
    ax[1].plot(x, e.g_loss, color=COL[m], label=LABEL[m])
    ax[2].plot(x, e.d_x - e.d_g_z, color=COL[m], label=LABEL[m])
ax[0].set_ylabel(r"$\mathcal{L}_D$ (epoch mean)"); ax[1].set_ylabel(r"$\mathcal{L}_G^{\mathrm{adv}}$ (epoch mean)")
ax[2].set_ylabel(r"$\bar D(x) - \bar D(G(z))$")
for a, l in zip(ax, "abc"):
    a.set_xlabel("Epoch"); a.set_title(f"({l})", loc="left"); a.set_xlim(1, 30)
ax[1].legend(loc="upper right", ncol=1)
fig.tight_layout(w_pad=1.2); fig.savefig(OUT / "fig_losses.png"); plt.close(fig)

# ---- image grids: strip the plot titles and split side-by-side panels
def content_rows(a, thr=0.6):
    nonwhite = (a < 235).any(axis=2)
    return np.where(nonwhite.mean(axis=1) > thr)[0]

def panels(path, thr=0.6):
    a = np.asarray(Image.open(path).convert("RGB"))
    rows = content_rows(a, thr); a = a[rows.min(): rows.max() + 1]
    nonwhite_col = (a < 235).any(axis=2).mean(axis=0) > 0.05
    cols = np.where(nonwhite_col)[0]
    out, start = [], cols[0]
    for a0, a1 in zip(cols[:-1], cols[1:]):
        if a1 - a0 > 25:  # a wide white gap separates two panels
            out.append(a[:, start:a0 + 1]); start = a1
    out.append(a[:, start:cols[-1] + 1])
    return out

for name in ["samples_comparison", "progress_stylegan"]:
    for i, p in enumerate(panels(ROOT / "results" / f"{name}.png")):
        Image.fromarray(p).save(OUT / f"{name}_{i}.png")
for name in ["truncation_grid", "style_mixing", "real_samples"]:
    a = np.asarray(Image.open(ROOT / "results" / f"{name}.png").convert("RGB"))
    r = content_rows(a, 0.6); a = a[r.min(): r.max() + 1]
    c = np.where((a < 235).any(axis=2).mean(axis=0) > 0.05)[0]; a = a[:, c.min(): c.max() + 1]
    Image.fromarray(a).save(OUT / f"{name}.png")
print("ok")
