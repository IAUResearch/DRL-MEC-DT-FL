import argparse
import copy
import glob
import math
import os
import sys

import numpy as np

SCALE_M = 100.0     # metres per normalised unit
AREA_M = 4000.0     # side of the square area used by the synthetic generators
TWO_PI = 2.0 * math.pi


# =====================================================================================
# 1. Synthetic mobility models   (all return clean positions, shape (n, T, 2), in metres)
# =====================================================================================
def gen_random_walk(rng, n, T, dt):
    """Pedestrian random walk with correlated heading and slowly varying speed."""
    out = np.zeros((n, T, 2))
    out[:, 0] = rng.uniform(0, AREA_M, (n, 2))
    heading = rng.uniform(0, TWO_PI, n)
    speed = np.clip(rng.normal(1.4, 0.3, n), 0.5, 2.5)
    for t in range(1, T):
        heading = heading + rng.normal(0, 0.5, n)
        speed = np.clip(speed + rng.normal(0, 0.15, n), 0.3, 2.5)
        out[:, t] = out[:, t - 1] + dt * speed[:, None] * np.stack([np.cos(heading), np.sin(heading)], 1)
    return out


def gen_manhattan(rng, n, T, dt, block=100.0):
    """Manhattan grid: vehicles stay on streets; at crossings go straight 50% / left 25% / right 25%."""
    dirs = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
    out = np.zeros((n, T, 2))
    for i in range(n):
        pos = (rng.integers(0, int(AREA_M / block), 2) * block).astype(float)
        k = int(rng.integers(0, 4))
        s = rng.uniform(5, 12)
        for t in range(T):
            out[i, t] = pos
            s = float(np.clip(0.8 * s + 0.2 * rng.uniform(4, 13) + rng.normal(0, 0.5), 2, 14))
            budget = s * dt
            while budget > 1e-9:
                d = dirs[k]
                a = 0 if d[0] != 0 else 1
                c = pos[a]
                if d[a] > 0:
                    nxt = (math.floor(c / block + 1e-9) + 1) * block
                else:
                    nxt = (math.ceil(c / block - 1e-9) - 1) * block
                dist = abs(nxt - c)
                if budget < dist:
                    pos = pos + d * budget
                    budget = 0.0
                else:
                    pos = pos.copy()
                    pos[a] = nxt
                    budget -= dist
                    r = rng.random()
                    if r >= 0.75:
                        k = (k - 1) % 4
                    elif r >= 0.5:
                        k = (k + 1) % 4
    return out


def gen_levy_walk(rng, n, T, dt, alpha=1.6, lmin=50.0, lmax=2500.0):
    """Levy walk: heavy-tailed (Pareto) flight lengths in random directions, heavy-tailed pauses."""
    out = np.zeros((n, T, 2))
    for i in range(n):
        pos = rng.uniform(0, AREA_M, 2)
        rem, pause, ang, v = 0.0, 0, 0.0, 5.0
        for t in range(T):
            out[i, t] = pos
            if pause > 0:
                pause -= 1
                continue
            if rem <= 0:
                rem = min(lmax, lmin * (1.0 - rng.random()) ** (-1.0 / alpha))
                ang = rng.uniform(0, TWO_PI)
                v = rng.uniform(2, 12)
            step = min(rem, v * dt)
            pos = pos + step * np.array([math.cos(ang), math.sin(ang)])
            rem -= step
            if rem <= 1e-9:
                pause = int(min(8, rng.pareto(1.5)))
    return out


GENERATORS = {
    "random_walk": gen_random_walk,
    "manhattan": gen_manhattan,
    "levy_walk": gen_levy_walk,
}


# =====================================================================================
# 2. GeoLife loader  (Data/<user>/Trajectory/*.plt)
# =====================================================================================
def read_plt(path):
    """Return lat, lon (degrees) and time (seconds) from one GeoLife .plt file (6 header lines)."""
    lat, lon, days = [], [], []
    with open(path, "r", errors="ignore") as f:
        for i, line in enumerate(f):
            if i < 6:
                continue
            p = line.strip().split(",")
            if len(p) < 5:
                continue
            try:
                lat.append(float(p[0]))
                lon.append(float(p[1]))
                days.append(float(p[4]))          # days since 1899-12-30
            except ValueError:
                continue
    return np.array(lat), np.array(lon), np.array(days) * 86400.0


def latlon_to_xy(lat, lon, lat0=39.9, lon0=116.4):
    """Equirectangular projection to local metres around Beijing (where GeoLife was collected)."""
    r = 6371000.0
    x = r * np.radians(lon - lon0) * math.cos(math.radians(lat0))
    y = r * np.radians(lat - lat0)
    return np.stack([x, y], 1)


def load_geolife(root, dt, T, rng, max_files=3000, max_windows=4000, per_file_cap=20,
                 max_gap=30.0, min_path=50.0, max_speed=50.0):
    """
    Cut GeoLife trajectories into windows of T samples spaced dt seconds apart.
    - trajectories are split where the recording gap exceeds max_gap seconds, then resampled to dt
    - windows whose path is shorter than min_path metres (device not moving) or contain speeds above
      max_speed m/s (GPS jumps, aeroplanes) are dropped
    Returns windows (n, T, 2) in metres and the source-file id of each window (for leak-free splits).
    """
    files = sorted(glob.glob(os.path.join(root, "**", "*.plt"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no .plt files found below {root}")
    files = [files[i] for i in rng.permutation(len(files))[:max_files]]
    wins, groups = [], []
    for fid, path in enumerate(files):
        lat, lon, ts = read_plt(path)
        if len(ts) < 2:
            continue
        ts, keep = np.unique(ts, return_index=True)
        xy = latlon_to_xy(lat[keep], lon[keep])
        cuts = np.where(np.diff(ts) > max_gap)[0] + 1
        taken = 0
        for seg_t, seg_xy in zip(np.split(ts, cuts), np.split(xy, cuts)):
            if len(seg_t) < 2 or seg_t[-1] - seg_t[0] < T * dt:
                continue
            grid = np.arange(seg_t[0], seg_t[-1], dt)
            res = np.stack([np.interp(grid, seg_t, seg_xy[:, 0]), np.interp(grid, seg_t, seg_xy[:, 1])], 1)
            for s in range(0, len(res) - T + 1, max(1, T // 2)):
                w = res[s:s + T]
                steps = np.linalg.norm(np.diff(w, axis=0), axis=1)
                if steps.sum() < min_path or steps.max() / dt > max_speed:
                    continue
                wins.append(w)
                groups.append(fid)
                taken += 1
                if taken >= per_file_cap:
                    break
            if taken >= per_file_cap:
                break
        if len(wins) >= max_windows:
            break
    if not wins:
        raise RuntimeError("no usable GeoLife windows (try lowering --geolife_min_path / --T)")
    return np.stack(wins), np.array(groups)


# =====================================================================================
# 3. Dataset container
# =====================================================================================
def random_split(n, rng, groups=None, frac=(0.7, 0.1, 0.2)):
    if groups is None:
        perm = rng.permutation(n)
        a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
        return {"train": perm[:a], "val": perm[a:b], "test": perm[b:]}
    ug = rng.permutation(np.unique(groups))
    a, b = int(frac[0] * len(ug)), int((frac[0] + frac[1]) * len(ug))
    pick = lambda g: np.where(np.isin(groups, g))[0]
    return {"train": pick(ug[:a]), "val": pick(ug[a:b]), "test": pick(ug[b:])}


class Dataset:
    def __init__(self, name, obs_abs, tgt_abs, sigma_m, split):
        self.name, self.sigma_m, self.split = name, sigma_m, split
        self.obs_abs, self.tgt_abs = obs_abs, tgt_abs
        self.origin = obs_abs[:, 0].copy()                                   # per-window reference point
        self.obs_n = (obs_abs - self.origin[:, None, :]) / SCALE_M           # normalised measurements
        self.tgt_n = (tgt_abs - self.origin[:, None, :]) / SCALE_M           # normalised targets
        self.T = obs_abs.shape[1]


def dataset_from_clean(name, clean, sigma_m, rng):
    obs = clean + rng.normal(0.0, sigma_m, clean.shape)
    return Dataset(name, obs, clean, sigma_m, random_split(len(clean), rng))


# =====================================================================================
# 4. Classic Kalman filter
# =====================================================================================
def cv_matrices(dt):
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
    return F, H


def cv_process_noise(q, dt):
    """White-noise-acceleration process covariance for the constant-velocity model."""
    a, b, c = dt ** 3 / 3, dt ** 2 / 2, dt
    return q * np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]])


def kalman_filter(Y, F, H, Q, R, P0):
    """Batched classic Kalman filter (identical covariance recursion for all windows)."""
    N, T, _ = Y.shape
    x = np.zeros((N, 4))
    x[:, :2] = Y[:, 0]
    P = P0.copy()
    out = np.zeros((N, T, 4))
    eye = np.eye(4)
    for t in range(T):
        x = x @ F.T
        P = F @ P @ F.T + Q
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
        x = x + (Y[:, t] - x @ H.T) @ K.T
        P = (eye - K @ H) @ P
        out[:, t] = x
    return out


def pred_mse_np(X, tgt, horizons, dt, warmup):
    T, tot = X.shape[1], 0.0
    for h in horizons:
        pred = X[:, warmup:T - h, :2] + h * dt * X[:, warmup:T - h, 2:]
        tot += np.mean((pred - tgt[:, warmup + h:T]) ** 2)
    return tot / len(horizons)


def tune_kalman(ds, args):
    """Pick the process-noise level q of the classic KF on the training windows."""
    F, H = cv_matrices(args.dt)
    R = np.eye(2) * (ds.sigma_m / SCALE_M) ** 2
    P0 = np.diag([R[0, 0], R[0, 0], 0.1 ** 2, 0.1 ** 2])
    tr = ds.split["train"]
    Y, G = ds.obs_n[tr], ds.tgt_n[tr]
    best = (np.inf, None)
    for q in np.logspace(-7, 0, 36):
        err = pred_mse_np(kalman_filter(Y, F, H, cv_process_noise(q, args.dt), R, P0), G,
                          args.horizons, args.dt, args.warmup)
        if err < best[0]:
            best = (err, q)
    q = best[1]
    return lambda Yn: kalman_filter(Yn, F, H, cv_process_noise(q, args.dt), R, P0), q


def baseline_last_pos(Y):
    """Predict that the device stays at its last measured position."""
    X = np.zeros(Y.shape[:2] + (4,))
    X[..., :2] = Y
    return X


def baseline_cv_raw(Y, dt):
    """Constant velocity from the raw measurements (central difference), no filtering."""
    X = baseline_last_pos(Y)
    X[:, 2:, 2:] = (Y[:, 2:] - Y[:, :-2]) / (2 * dt)
    return X


def evaluate_states(X, ds, idx, args):
    """X: (n, T, 4) normalised state estimates of the windows idx -> error metrics per horizon."""
    T, t0, res = ds.T, args.warmup, {}
    origin = ds.origin[idx][:, None, :]
    for h in args.horizons:
        pred = origin + (X[:, t0:T - h, :2] + h * args.dt * X[:, t0:T - h, 2:]) * SCALE_M
        true = ds.tgt_abs[idx][:, t0 + h:T]
        err = np.linalg.norm(pred - true, axis=-1)
        cp, ct = np.floor(pred / args.cell).astype(int), np.floor(true / args.cell).astype(int)
        res[h] = {"rmse_m": float(np.sqrt(np.mean(err ** 2))), "mae_m": float(np.mean(err)),
                  "cell_acc": float(100 * np.mean(np.all(cp == ct, axis=-1))),
                  "within1_acc": float(100 * np.mean(np.max(np.abs(cp - ct), axis=-1) <= 1))}
    return res


TABLE_ROWS = []


def run_dataset(ds, args):
    te = ds.split["test"]
    print(f"\n=== {ds.name} | windows train/val/test = {len(ds.split['train'])}/{len(ds.split['val'])}/"
          f"{len(te)} | T={ds.T} steps x {args.dt:g}s | cell {args.cell:g} m | obs noise {ds.sigma_m:g} m ===")
    kf, q = tune_kalman(ds, args)
    print(f"    [Kalman] tuned process-noise q = {q:.2e}")
    states = {"Last-pos": baseline_last_pos(ds.obs_n[te]), "CV-raw": baseline_cv_raw(ds.obs_n[te], args.dt),
              "Kalman": kf(ds.obs_n[te])}
    res = {m: evaluate_states(X, ds, te, args) for m, X in states.items()}
    print(f"    {'horizon':>10s} {'method':>9s} {'RMSE [m]':>9s} {'MAE [m]':>8s} {'cell acc %':>11s} {'+-1 cell %':>11s}")
    for h in args.horizons:
        for m in states:
            r = res[m][h]
            print(f"    {h:3d} ({h * args.dt:3g} s) {m:>9s} {r['rmse_m']:9.1f} {r['mae_m']:8.1f} "
                  f"{r['cell_acc']:11.1f} {r['within1_acc']:11.1f}")
            TABLE_ROWS.append([ds.name, h, h * args.dt, m, r["rmse_m"], r["mae_m"], r["cell_acc"], r["within1_acc"]])
    return {"states": states["Kalman"], "te": te}


# =====================================================================================
# 5. Plot: example trajectories on the MEC cell grid
# =====================================================================================
COLOR_KF = "#3b78c4"


def pred_errors(X, ds, idx, args, h):
    """Position error [m] of the h-step-ahead prediction -> (n_windows, T - warmup - h)."""
    T, t0 = ds.T, args.warmup
    pred = ds.origin[idx][:, None, :] + (X[:, t0:T - h, :2] + h * args.dt * X[:, t0:T - h, 2:]) * SCALE_M
    return np.linalg.norm(pred - ds.tgt_abs[idx][:, t0 + h:T], axis=-1)


def make_plot(datasets, all_ex, args, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    os.makedirs(outdir, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25})
    hmax = max(args.horizons)

    def grid(n, ncols=4, w=3.6, h=3.0):
        nrows = math.ceil(n / ncols)
        fig, axes = plt.subplots(nrows, min(n, ncols), figsize=(w * min(n, ncols), h * nrows),
                                 constrained_layout=True)
        axes = np.atleast_1d(axes).ravel()
        for ax in axes[n:]:
            ax.axis("off")
        return fig, axes[:n]

    c, t0 = args.cell, args.warmup
    fig, axes = grid(len(datasets), w=3.9, h=3.9)
    for ax, d in zip(axes, datasets):
        ex, te = all_ex[d.name], all_ex[d.name]["te"]
        err = pred_errors(ex["states"], d, te, args, hmax)
        wi = int(np.argsort(err.mean(1))[len(err) // 2])             # the window with the median error
        i = te[wi]
        path, obs = d.tgt_abs[i], d.obs_abs[i]
        ts = np.arange(t0, d.T - hmax, max(1, (d.T - t0 - hmax) // 6))
        pred = d.origin[i] + (ex["states"][wi][ts, :2] + hmax * args.dt * ex["states"][wi][ts, 2:]) * SCALE_M
        actual = path[ts + hmax]
        pts = np.vstack([path, obs, pred])
        lo, hi = pts.min(0) - 0.5 * c, pts.max(0) + 0.5 * c
        for cx, cy in np.unique(np.floor(path[t0:] / c).astype(int), axis=0):      # cells actually visited
            ax.add_patch(Rectangle((cx * c, cy * c), c, c, fc="#cfe3f7", ec="none", alpha=0.7, zorder=0))
        ax.set_xticks(np.arange(np.floor(lo[0] / c) * c, hi[0] + c, c))
        ax.set_yticks(np.arange(np.floor(lo[1] / c) * c, hi[1] + c, c))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.tick_params(length=0)
        ax.grid(True, color="#9a9a9a", lw=0.5, alpha=0.8)
        ax.plot(path[:, 0], path[:, 1], color="k", lw=1.2, zorder=3)
        ax.scatter(obs[:, 0], obs[:, 1], s=5, color="#aaaaaa", zorder=2)
        for p, a in zip(pred, actual):
            ax.plot([p[0], a[0]], [p[1], a[1]], color=COLOR_KF, lw=0.8, alpha=0.8, zorder=4)
        ax.scatter(actual[:, 0], actual[:, 1], s=16, marker="s", color="k", zorder=5)
        ax.scatter(pred[:, 0], pred[:, 1], s=26, marker="x", color=COLOR_KF, zorder=6)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{d.name}  (Kalman err {err[wi].mean():.0f} m)")
    handles = [Line2D([0], [0], color="k", lw=1.2, label="true path"),
               Line2D([0], [0], marker="o", ls="", color="#aaaaaa", ms=4, label="noisy position measurements"),
               Line2D([0], [0], marker="s", ls="", color="k", ms=5, label=f"true position {hmax * args.dt:g} s later"),
               Line2D([0], [0], marker="x", ls="", color=COLOR_KF, ms=6, label="Kalman prediction"),
               Patch(fc="#cfe3f7", label="MEC cells the device visits")]
    fig.suptitle(f"One typical test trajectory per pattern (median error), grid = MEC cells of {c:g} m; "
                 f"each prediction is made {hmax * args.dt:g} s ahead")
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07), frameon=False)
    path_out = os.path.join(outdir, "5_example_trajectories.png")
    fig.savefig(path_out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path_out


# =====================================================================================
# 6. Main
# =====================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patterns", nargs="+", default=["all"],
                    help="any of: " + ", ".join(GENERATORS) + ", geolife, all")
    ap.add_argument("--geolife_dir", default=None, help="folder containing the GeoLife .plt files")
    ap.add_argument("--n_traj", type=int, default=400, help="synthetic trajectories per pattern")
    ap.add_argument("--T", type=int, default=40, help="window length in time steps")
    ap.add_argument("--dt", type=float, default=5.0, help="sampling period [s]")
    ap.add_argument("--cell", type=float, default=200.0, help="MEC cell side length [m]")
    ap.add_argument("--obs_noise", type=float, default=10.0, help="synthetic position noise std [m]")
    ap.add_argument("--geolife_noise", type=float, default=5.0, help="assumed GPS noise std for the KF [m]")
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 6], help="prediction horizons [steps]")
    ap.add_argument("--warmup", type=int, default=8, help="steps ignored while the filter converges")
    ap.add_argument("--geolife_max_files", type=int, default=3000)
    ap.add_argument("--geolife_max_windows", type=int, default=4000)
    ap.add_argument("--geolife_min_path", type=float, default=50.0, help="drop windows moving less than this [m]")
    ap.add_argument("--geolife_max_speed", type=float, default=50.0, help="drop windows faster than this [m/s]")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot_dir", default="plots", help="folder for the figure")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    want = list(args.patterns)
    if "all" in want:
        want = list(GENERATORS) + (["geolife"] if args.geolife_dir else [])
    for w in want:
        if w not in GENERATORS and w != "geolife":
            sys.exit(f"unknown pattern '{w}'")

    # ----- build datasets
    datasets = []
    for name in want:
        if name in GENERATORS:
            print(f"[data] generating {name} ...", flush=True)
            clean = GENERATORS[name](rng, args.n_traj, args.T, args.dt)
            datasets.append(dataset_from_clean(name, clean, args.obs_noise, rng))
        elif name == "geolife":
            if not args.geolife_dir:
                print("[warn] 'geolife' requested but --geolife_dir not given - skipping")
                continue
            print(f"[data] loading GeoLife from {args.geolife_dir} ...", flush=True)
            wins, groups = load_geolife(args.geolife_dir, args.dt, args.T, rng, args.geolife_max_files,
                                        args.geolife_max_windows, min_path=args.geolife_min_path,
                                        max_speed=args.geolife_max_speed)
            print(f"[data] GeoLife: {len(wins)} windows from {len(np.unique(groups))} trajectories")
            datasets.append(Dataset("geolife", wins, wins, args.geolife_noise,
                                    random_split(len(wins), rng, groups)))

    # ----- run Kalman filter and plot
    all_ex = {ds.name: run_dataset(ds, args) for ds in datasets}
    os.makedirs(args.plot_dir, exist_ok=True)
    table = os.path.join(args.plot_dir, "kalman_table.csv")
    with open(table, "w") as f:
        f.write("pattern,horizon_steps,horizon_s,method,rmse_m,mae_m,cell_acc_pct,within1_cell_acc_pct\n")
        for row in TABLE_ROWS:
            f.write(",".join(str(round(v, 2)) if isinstance(v, float) else str(v) for v in row) + "\n")
    print(f"table saved: {table}")
    try:
        print(f"figure saved: {make_plot(datasets, all_ex, args, args.plot_dir)}")
    except ImportError:
        print("[warn] matplotlib not installed - skipping plot (pip install matplotlib)")


if __name__ == "__main__":
    main()
