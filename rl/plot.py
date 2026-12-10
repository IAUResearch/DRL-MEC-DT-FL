"""
Figures and tables from the JSON files written by experiments.py.

    python plot.py --results results                  # every suite found in results/
    python plot.py --results results --suite main

For every suite it writes into results/<suite>/figures/:
    curves.png          noise-free evaluation reward vs. training episode (mean and std over seeds)
    final.png           held-out final reward of every learned variant and every rule-based baseline
    summary.csv / .md   mean, std, number of seeds, success rate, offloading share, latency, energy
    significance.md     Welch t-test between the first variant of the suite and each other variant
"""
import argparse
import glob
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#1f4e79", "#c77d12", "#2e7d32", "#b42318", "#6a4c93", "#00838f", "#8d6e63", "#546e7a"]
METRICS = ("reward", "success", "offload", "on_time", "quality_ok", "T", "E", "Q")


def load(suite_dir):
    runs = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(suite_dir, "*_seed*.json"))):
        r = json.load(open(f))
        runs[r["tag"]].append(r)
    base = os.path.join(suite_dir, "baselines.json")
    return runs, (json.load(open(base)) if os.path.exists(base) else {})


def welch(a, b):
    """Two-sided Welch t-test; returns (t, p). Uses scipy when available, otherwise a normal approximation."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan")
    try:
        from scipy import stats
        t, p = stats.ttest_ind(a, b, equal_var=False)
        return float(t), float(p)
    except Exception:
        se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        t = (a.mean() - b.mean()) / max(se, 1e-12)
        return float(t), float(math.erfc(abs(t) / math.sqrt(2)))


def plot_suite(suite_dir):
    runs, base = load(suite_dir)
    if not runs:
        return
    out = os.path.join(suite_dir, "figures")
    os.makedirs(out, exist_ok=True)
    tags = list(runs)

    # ---- learning curves (noise-free evaluation)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    for i, tag in enumerate(tags):
        L = min(len(r["curve"]["eval_reward"]) for r in runs[tag])
        ep = runs[tag][0]["curve"]["episode"][:L]
        Y = np.array([r["curve"]["eval_reward"][:L] for r in runs[tag]])
        mu, sd = Y.mean(0), Y.std(0)
        ax.plot(ep, mu, color=COLORS[i % len(COLORS)], lw=2, label=f"{tag} (n={len(Y)})")
        ax.fill_between(ep, mu - sd, mu + sd, color=COLORS[i % len(COLORS)], alpha=0.15, lw=0)
    b0 = base.get(tags[0], {})
    for name, ls in (("Greedy", "--"), ("Local", ":")):
        if name in b0:
            ax.axhline(b0[name]["reward"], color="#555", ls=ls, lw=1, label=f"{name} (rule-based)")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Average reward per device (noise-free evaluation)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "curves.png"))
    plt.close(fig)

    # ---- final held-out performance
    rows = []
    for tag in tags:
        row = {"variant": tag, "n": len(runs[tag])}
        for m in METRICS:
            v = np.array([r["final"][m] for r in runs[tag]])
            row[m], row[m + "_std"] = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
        rows.append(row)
    for name, v in b0.items():
        row = {"variant": f"{name} (rule-based)", "n": 1}
        for m in METRICS:
            row[m], row[m + "_std"] = v[m], 0.0
        rows.append(row)
    fig, ax = plt.subplots(figsize=(max(6.5, 0.8 * len(rows) + 2), 4.0), dpi=160)
    x = np.arange(len(rows))
    cols = [COLORS[i % len(COLORS)] if i < len(tags) else "#9aa5b1" for i in range(len(rows))]
    ax.bar(x, [r["reward"] for r in rows], yerr=[r["reward_std"] for r in rows], color=cols, capsize=3)
    ax.axhline(0, color="#333", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([r["variant"].replace(" (rule-based)", "\n(rule)") for r in rows], fontsize=7.5, rotation=30, ha="right")
    ax.set_ylabel("Average reward per device (held-out)")
    lo = min(r["reward"] for r in rows)
    ax.set_ylim(max(lo * 1.1, -1.0) if lo < 0 else 0, None)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "final.png"))
    plt.close(fig)

    # ---- tables
    head = ["variant", "n", "reward", "reward_std", "success", "offload", "on_time", "quality_ok", "T", "E", "Q"]
    with open(os.path.join(out, "summary.csv"), "w") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(str(r[h]) if h in ("variant", "n") else f"{r[h]:.4f}" for h in head) + "\n")
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("| variant | seeds | reward (mean ± std) | success | offloaded | on time | quality ok | latency [s] | energy [J] |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['variant']} | {r['n']} | {r['reward']:+.3f} ± {r['reward_std']:.3f} | {r['success']:.2f} | "
                    f"{r['offload']:.2f} | {r['on_time']:.2f} | {r['quality_ok']:.2f} | {r['T']:.2f} | {r['E']:.3f} |\n")
    with open(os.path.join(out, "significance.md"), "w") as f:
        ref = tags[0]
        a = [r["final"]["reward"] for r in runs[ref]]
        f.write(f"Welch t-test on the held-out final reward, reference = {ref} (n={len(a)})\n\n")
        f.write("| compared with | n | difference of means | t | p |\n|---|---|---|---|---|\n")
        for tag in tags[1:]:
            b = [r["final"]["reward"] for r in runs[tag]]
            t, p = welch(a, b)
            f.write(f"| {tag} | {len(b)} | {np.mean(a) - np.mean(b):+.3f} | {t:.2f} | {p:.4f} |\n")
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--suite", default=None)
    a = ap.parse_args()
    dirs = [os.path.join(a.results, a.suite)] if a.suite else sorted(d for d in glob.glob(os.path.join(a.results, "*")) if os.path.isdir(d))
    for d in dirs:
        plot_suite(d)
