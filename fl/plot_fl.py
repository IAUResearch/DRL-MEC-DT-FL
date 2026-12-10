"""
Compare federated-learning runs.   python plot_fl.py --runs "results/*.h5" --out fl_compare.png

Runs that differ only in the seed are averaged (mean and std). Panels: global test accuracy, share of the
selected clients that finished on time, clients aggregated per round, cumulative client energy.
It also prints, for every setting, the final accuracy and the number of rounds needed to reach --target.
"""
import argparse
import glob
import os
import re
from collections import defaultdict

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--out", default="fl_compare.png")
ap.add_argument("--target", type=float, default=0.5, help="accuracy target for the rounds-to-target table")
ap.add_argument("--smooth", type=int, default=5, help="moving-average window for the on-time panels")
a = ap.parse_args()

groups = defaultdict(list)
for f in sorted({f for pat in a.runs for f in glob.glob(pat)}):
    with h5py.File(f, "r") as h:
        groups[re.sub(r"_seed\d+\.h5$", "", os.path.basename(f))].append({k: np.array(h[k]) for k in h.keys()})

panels = [("glob_acc", "Global test accuracy"), ("glob_bacc", "Balanced accuracy (mean recall per class)"),
          ("mec_on_time", "Selected clients on time"),
          ("mec_aggregated", "Clients aggregated per round"), ("mec_energy", "Cumulative client energy [J]")]
fig, axs = plt.subplots(1, 5, figsize=(22, 3.9), dpi=150)
print(f"{'setting':70s} seeds  final acc (mean ± std)   final balanced acc   rounds to {a.target:.2f}")
for name, runs in groups.items():
    acc = np.array([r["glob_acc"][:min(len(x["glob_acc"]) for x in runs)] for r in runs])
    hit = [int(np.argmax(x >= a.target)) if np.any(x >= a.target) else None for x in acc]
    hits = [h for h in hit if h is not None]
    bacc = [r["glob_bacc"][-1] for r in runs if "glob_bacc" in r and len(r["glob_bacc"])]
    bacc_txt = f"{np.mean(bacc):.4f} ± {np.std(bacc):.4f}" if bacc else "      -       "
    print(f"{name:70s} {len(runs):3d}    {acc[:, -1].mean():.4f} ± {acc[:, -1].std():.4f}   {bacc_txt}   "
          + (f"{np.mean(hits):.1f} ({len(hits)}/{len(runs)} runs)" if hits else "not reached"))
    for ax, (k, title) in zip(axs, panels):
        arrs = [r[k] for r in runs if k in r and len(r[k])]
        if not arrs:
            continue
        L = min(len(x) for x in arrs)
        Y = np.array([x[:L] for x in arrs], dtype=float)
        if k == "mec_energy":
            Y = np.cumsum(Y, axis=1)
        elif k != "glob_acc" and a.smooth > 1 and L >= a.smooth:
            ker = np.ones(a.smooth) / a.smooth
            Y = np.array([np.convolve(y, ker, mode="valid") for y in Y])
        mu, sd = Y.mean(0), Y.std(0)
        x = np.arange(len(mu))
        line, = ax.plot(x, mu, lw=1.8, label=name)
        ax.fill_between(x, mu - sd, mu + sd, color=line.get_color(), alpha=0.15, lw=0)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Communication round")
        ax.grid(alpha=0.3)
axs[0].legend(fontsize=6, frameon=False)
fig.tight_layout()
fig.savefig(a.out)
print("saved", a.out)
