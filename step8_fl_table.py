# =============================================================================
# STEP 8 - paper table for the federated-learning results        (F5, after step 5)
# For every setting: final accuracy (mean of the last 5 rounds), area under the accuracy curve,
# balanced accuracy, clients aggregated per round, total client energy, rounds and energy to the target.
# Then each setting is compared with the proposed one (FedProx + MATD3-DT + reliable) with a paired
# t-test over the seeds. Writes fl/results/fl_table_<data set>.csv
# =============================================================================

DATASETS = {"mnist": 0.85, "emnist": 0.55, "severstal20": 0.40}      # folder -> target accuracy
PROPOSED = ("FedProx", "MATD3-DT", "reliable")

# =============================================================================
import os, re, glob, csv
from collections import defaultdict
import numpy as np
import h5py
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
PAT = re.compile(r".*?_(FedAvg|FedProx|FedSGD)_.*?_e\d+_(.*?)-seed0_twin-ckpt_(\w+)_seed(\d+)\.h5")
COLS = ["acc_last5", "acc_auc", "bacc_last5", "aggregated", "energy_J", "rounds_to_target", "energy_to_target_J"]


def one_run(path, target):
    with h5py.File(path, "r") as h:
        acc = np.array(h["glob_acc"])
        bacc = np.array(h["glob_bacc"]) if "glob_bacc" in h and len(h["glob_bacc"]) else None
        E = np.cumsum(np.array(h["mec_energy"]))
        agg = float(np.mean(h["mec_aggregated"]))
    i = next((k for k, a in enumerate(acc) if a >= target), None)
    return {"acc_last5": acc[-6:-1].mean(), "acc_auc": acc.mean(),
            "bacc_last5": np.nan if bacc is None else bacc[-6:-1].mean(),
            "aggregated": agg, "energy_J": E[-1],
            "rounds_to_target": np.nan if i is None else i,
            "energy_to_target_J": np.nan if not i else E[i - 1]}


for folder, target in DATASETS.items():
    files = glob.glob(os.path.join(ROOT, "fl", "results", folder, "*.h5"))
    if not files:
        continue
    G = defaultdict(dict)
    for f in files:
        m = PAT.match(os.path.basename(f))
        if m:
            alg, ctl, sel, seed = m.groups()
            G[(alg, ctl, sel)][int(seed)] = one_run(f, target)
    print(f"\n================ {folder}   (target accuracy {target})")
    print(f"{'algorithm':8s} {'controller':15s} {'selection':9s} n  " + "  ".join(f"{c:>18s}" for c in COLS))
    rows = []
    base = G.get(PROPOSED, {})
    for key in sorted(G):
        runs = G[key]
        cells, row = [], list(key) + [len(runs)]
        for c in COLS:
            v = np.array([runs[s][c] for s in sorted(runs)], float)
            txt = f"{np.nanmean(v):.4f}±{np.nanstd(v):.4f}" if np.any(~np.isnan(v)) else "-"
            common = [s for s in runs if s in base]
            if key != PROPOSED and len(common) >= 3:
                d = np.array([base[s][c] - runs[s][c] for s in common], float)
                d = d[~np.isnan(d)]
                if len(d) >= 3 and np.std(d) > 0:
                    p = stats.ttest_1samp(d, 0).pvalue
                    txt += "*" if p < 0.05 else " "
            cells.append(txt)
            row += [np.nanmean(v) if np.any(~np.isnan(v)) else "", np.nanstd(v) if np.any(~np.isnan(v)) else ""]
        print(f"{key[0]:8s} {key[1]:15s} {key[2]:9s} {len(runs)}  " + "  ".join(f"{t:>18s}" for t in cells))
        rows.append(row)
    print("* = differs from the proposed setting", PROPOSED, "(paired t-test over seeds, p < 0.05)")
    out = os.path.join(ROOT, "fl", "results", f"fl_table_{folder}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["algorithm", "controller", "selection", "seeds"] + [f"{c}_{s}" for c in COLS for s in ("mean", "std")])
        w.writerows(rows)
    print("saved", out)
print("\nSTEP 8 OK")
