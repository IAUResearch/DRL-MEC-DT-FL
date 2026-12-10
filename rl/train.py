"""
Train one multi-agent controller and evaluate it WITHOUT exploration noise.

    python train.py --algo matd3 --twin on --seed 0 --episodes 300 --out results/main

Every `--eval_every` episodes the current policy is run noise-free on a fixed set of evaluation
episodes (the same scenarios for every algorithm, seed and configuration), and that value is what
the learning curves show. The training reward (with exploration noise) is stored separately.
"""
import argparse
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agents import MultiAgentDDPG                      # noqa: E402
from baselines import evaluate_policy                  # noqa: E402
from env import EnvConfig, MecEnv, PLAN_OBS            # noqa: E402

EVAL_SEED = 10_000        # evaluation scenarios are identical for everything that is compared


def evaluate(agent, cfg, episodes, seed=EVAL_SEED):
    return evaluate_policy(MecEnv(cfg, seed=seed), agent, episodes)


def train_run(algo="matd3", cfg=None, seed=0, episodes=300, eval_every=10, eval_episodes=10,
              final_episodes=50, out=None, tag=None, verbose=True, action_mode="hybrid", **hp):
    cfg = cfg or EnvConfig()
    env = MecEnv(cfg, seed=seed)
    total_steps = episodes * cfg.episode_len
    agent = MultiAgentDDPG(env.n_agents, env.obs_dim, cfg.n_channels, algo=algo, action_mode=action_mode,
                           seed=seed, expl_decay_steps=int(0.6 * total_steps),
                           plan_bias=cfg.prior_bias if (cfg.prior and cfg.discrete_rule == "bias") else 0.0,
                           plan_index=PLAN_OBS, **hp)
    curve = {"episode": [], "eval_reward": [], "eval_success": [], "train_reward": []}
    t0, recent = time.time(), []
    for ep in range(1, episodes + 1):
        obs, done, ep_rew = env.reset(), False, 0.0
        while not done:
            act = agent.explore(obs)
            obs2, rew, done, info = env.step(act)
            agent.store(obs, act, rew, obs2, terminal=False)      # episode end = time limit -> keep bootstrapping
            agent.update()
            obs, ep_rew = obs2, ep_rew + float(np.mean(info["reward"]))
        recent.append(ep_rew / cfg.episode_len)
        if ep % eval_every == 0 or ep == episodes:
            ev = evaluate(agent, cfg, eval_episodes)
            curve["episode"].append(ep)
            curve["eval_reward"].append(ev["reward"])
            curve["eval_success"].append(ev["success"])
            curve["train_reward"].append(float(np.mean(recent)))
            recent = []
            if verbose:
                print(f"[{algo} twin={cfg.twin} seed={seed}] ep {ep:4d}  eval {ev['reward']:+.3f}  "
                      f"success {ev['success']:.2f}  train {curve['train_reward'][-1]:+.3f}  "
                      f"noise {agent.noise_std():.2f}  {time.time() - t0:5.0f}s", flush=True)
    final = evaluate(agent, cfg, final_episodes, seed=EVAL_SEED + 1)        # held-out evaluation scenarios
    result = {"algo": algo, "action_mode": action_mode, "twin": cfg.twin, "seed": seed, "episodes": episodes, "tag": tag,
              "config": cfg.to_dict(), "hyperparameters": agent.hp, "curve": curve, "final": final,
              "seconds": time.time() - t0}
    if out:
        os.makedirs(out, exist_ok=True)
        name = tag or f"{algo}_twin-{cfg.twin}"
        with open(os.path.join(out, f"{name}_seed{seed}.json"), "w") as f:
            json.dump(result, f, indent=1)
        ck = agent.state()
        ck.update({"config": cfg.to_dict(), "final": final, "seed": seed})
        torch.save(ck, os.path.join(out, f"{name}_seed{seed}.pt"))
    return agent, result


def add_env_args(ap):
    ap.add_argument("--twin", default="on", choices=["on", "mean", "off"])
    ap.add_argument("--agents", type=int, default=None)
    ap.add_argument("--channels", type=int, default=None)
    ap.add_argument("--speed", type=float, nargs=2, default=None, help="min max mean speed [m/s]")
    ap.add_argument("--sigma_m", type=float, default=None, help="position measurement noise [m]")
    ap.add_argument("--drop", type=float, default=None, help="telemetry loss probability")
    ap.add_argument("--mu", type=float, nargs=3, default=None, help="weights of time, energy, quality")
    ap.add_argument("--deadline", type=float, nargs=2, default=None)
    ap.add_argument("--size", type=float, nargs=2, default=None)
    ap.add_argument("--no_context", action="store_true")


def cfg_from_args(a):
    cfg = EnvConfig(twin=a.twin)
    upd = {}
    if a.agents:
        upd["n_agents"] = a.agents
    if a.channels:
        upd["n_channels"] = a.channels
    for k in ("speed", "mu", "deadline", "size"):
        if getattr(a, k) is not None:
            upd[k] = tuple(getattr(a, k))
    for k in ("sigma_m", "drop"):
        if getattr(a, k) is not None:
            upd[k] = getattr(a, k)
    if a.no_context:
        upd["context"] = False
    return replace(cfg, **upd)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", default="matd3", choices=["matd3", "maddpg"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--eval_episodes", type=int, default=10)
    ap.add_argument("--out", default="results/single")
    ap.add_argument("--tag", default=None)
    add_env_args(ap)
    a = ap.parse_args()
    _, res = train_run(a.algo, cfg_from_args(a), a.seed, a.episodes, a.eval_every, a.eval_episodes,
                       out=a.out, tag=a.tag)
    print("final (held-out, noise-free):", json.dumps(res["final"], indent=1))
