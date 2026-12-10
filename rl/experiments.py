"""
Run the experiment suites of the paper. Every run is saved as one JSON file (+ the actor checkpoint),
finished runs are skipped, so the script can be stopped and restarted at any time.

    python experiments.py --suite main --seeds 5 --workers 4
    python experiments.py --suite all  --seeds 5 --workers 4
    python experiments.py --suite main --quick            # 2 seeds x 60 episodes, only to test the pipeline

suites
  main       MATD3 / MADDPG, each with and without the digital twin            (learning curves, main table)
  ablation   contribution of each component of the proposed method
  speed      device speed: slow / medium / fast, twin on vs off
  telemetry  measurement noise and telemetry loss, twin on vs off
  agents     number of devices (and channels)
  deadline   tight / default / loose deadlines
  size       small / default / large tasks
  weights    three settings of the utility weights (mu1, mu2, mu3)
  horizon    discount factor 0 (myopic) / 0.5 / 0.9 (battery makes the periods depend on each other)
  battery    energy harvesting rate (scarce / default / ample energy)
Rule-based baselines (Random, LocalMax, Local, OffloadAll, Greedy, GreedyEA, Oracle) are evaluated for every configuration
on the same held-out scenarios and stored in baselines.json of the suite.
"""
import argparse
import json
import os
import sys
import time
from dataclasses import replace
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def J(tag, algo="matd3", mode="hybrid", **env):
    return {"tag": tag, "algo": algo, "mode": mode, "env": env}


def suites():
    s = {}
    s["main"] = [J("MATD3-DT", "matd3", twin="on"), J("MATD3-noDT", "matd3", twin="off"),
                 J("MADDPG-DT", "maddpg", twin="on"), J("MADDPG-noDT", "maddpg", twin="off")]
    s["ablation"] = [J("full", twin="on"),
                     J("no-uncertainty", twin="mean"),
                     J("no-twin", twin="off"),
                     J("no-context", twin="on", context=False),
                     J("quantized-action", mode="quantized", twin="on"),
                     J("team-reward-only", twin="on", team_weight=1.0),
                     J("no-plan-prior", twin="on", prior=False),
                     J("no-shield", twin="on", shield=False)]
    s["horizon"] = [J(f"gamma{g}", twin="on", gamma=g) for g in (0.0, 0.5, 0.9)]
    s["battery"] = [J(f"harvest{h[1]}_{a.upper()}", a, twin="on", harvest=h)
                    for h in ((0.0, 0.6), (0.0, 0.8), (0.0, 1.2)) for a in ("matd3", "maddpg")]
    s["speed"] = [J(f"{name}_{'DT' if tw == 'on' else 'noDT'}", twin=tw, speed=sp)
                  for name, sp in (("slow", (1.0, 5.0)), ("medium", (3.0, 15.0)), ("fast", (10.0, 25.0)))
                  for tw in ("on", "off")]
    s["telemetry"] = [J(f"{name}_{'DT' if tw == 'on' else 'noDT'}", twin=tw, sigma_m=sm, drop=dr)
                      for name, sm, dr in (("good", 5.0, 0.0), ("default", 10.0, 0.2), ("poor", 20.0, 0.4))
                      for tw in ("on", "off")]
    s["agents"] = [J(f"N{n}_{a.upper()}", a, twin="on", n_agents=n, n_channels=k)
                   for n, k in ((4, 3), (6, 4), (8, 6)) for a in ("matd3", "maddpg")]
    s["deadline"] = [J(f"{name}_{a.upper()}", a, twin="on", deadline=d)
                     for name, d in (("tight", (0.5, 1.0)), ("default", (0.7, 1.3)), ("loose", (1.0, 1.6)))
                     for a in ("matd3", "maddpg")]
    s["size"] = [J(f"{name}_{a.upper()}", a, twin="on", size=z)
                 for name, z in (("small", (2.0, 8.0)), ("default", (4.0, 12.0)), ("large", (8.0, 16.0)))
                 for a in ("matd3", "maddpg")]
    s["weights"] = [J(f"mu{'-'.join(str(x) for x in mu)}_{a.upper()}", a, twin="on", mu=mu)
                    for mu in ((0.1, 0.6, 0.3), (0.3, 0.6, 0.1), (0.6, 0.3, 0.1)) for a in ("matd3", "maddpg")]
    return s


def _cfg(env_kw):
    from env import EnvConfig
    return replace(EnvConfig(), **{k: (tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in env_kw.items()})


STALE_HOURS = 3          # a ".running" marker older than this belongs to a stopped run
AGENT_KEYS = ("gamma", "actor_lr", "critic_lr", "hidden", "batch_size")


def _run(job):
    import torch
    torch.set_num_threads(1)
    from train import train_run
    env = {k: v for k, v in job["env"].items() if k not in AGENT_KEYS}
    hp = {k: v for k, v in job["env"].items() if k in AGENT_KEYS}
    out = os.path.join(job["out"], f"{job['tag']}_seed{job['seed']}.json")
    if os.path.exists(out):
        return f"skip   {out}"
    # a ".running" marker lets several consoles / computers share one results folder:
    # each run is trained by exactly one of them. A marker older than STALE_HOURS (a run that was
    # stopped) is ignored, so stopped runs are picked up again later.
    lock = out + ".running"
    if os.path.exists(lock) and time.time() - os.path.getmtime(lock) < STALE_HOURS * 3600:
        return f"busy   {out}   (being trained in another console)"
    try:
        if os.path.exists(lock):
            os.remove(lock)
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except OSError:
        return f"busy   {out}   (being trained in another console)"
    try:
        _, res = train_run(job["algo"], _cfg(env), job["seed"], job["episodes"], eval_every=job["eval_every"],
                           out=job["out"], tag=job["tag"], verbose=False, action_mode=job["mode"], **hp)
    finally:
        if os.path.exists(lock):
            os.remove(lock)
    return f"done   {out}   reward {res['final']['reward']:+.3f}   success {res['final']['success']:.2f}   {res['seconds']:.0f}s"


def run_baselines(jobs, out, episodes=50):
    from baselines import BASELINES, evaluate_policy
    from env import MecEnv
    from train import EVAL_SEED
    path = os.path.join(out, "baselines.json")

    def load():
        try:
            with open(path) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    res = load()
    for j in jobs:
        if j["tag"] in res:
            continue
        cfg = _cfg({k: v for k, v in j["env"].items() if k not in AGENT_KEYS})
        value = {name: evaluate_policy(MecEnv(cfg, seed=EVAL_SEED + 1), pol, episodes)
                 for name, pol in BASELINES.items()}
        res = load()                       # another console may have added entries meanwhile
        res[j["tag"]] = value
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(res, f, indent=1)
        os.replace(tmp, path)              # atomic: readers never see a half-written file
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", default="main", help="one of: " + ", ".join(suites()) + ", all")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="2 seeds x 60 episodes: only checks that everything runs")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.episodes, a.eval_every = 2, 60, 10
    S = suites()
    names = list(S) if a.suite == "all" else a.suite.split(",")
    for name in names:
        out = os.path.join(a.out, name)
        os.makedirs(out, exist_ok=True)
        jobs = [dict(j, seed=s, out=out, episodes=a.episodes, eval_every=a.eval_every)
                for s in range(a.seeds) for j in S[name]]
        print(f"=== suite {name}: {len(jobs)} runs -> {out}", flush=True)
        run_baselines(S[name], out)
        if a.workers <= 1:                      # one run after the other (safe inside Spyder / IPython)
            for job in jobs:
                print(_run(job), flush=True)
        else:
            with Pool(a.workers) as pool:
                for msg in pool.imap_unordered(_run, jobs):
                    print(msg, flush=True)
    print("finished. Now run:  python plot.py --results", a.out)
