"""
Rule-based baselines. Every policy is a function  policy(env) -> dict of physical decisions.
They read the same information the learning agents get: the current tasks (env.task) and the
server's channel estimate (env.info), so their quality also depends on the digital twin.
"""
import copy

import numpy as np

from env import channel_gain, gain_db


def _local_plan(env):
    """Local part of the twin's reference plan (least-energy local execution)."""
    plan = env.reference_plan(g_db=np.full(env.n_agents, -400.0))      # no channel -> everybody local
    return plan["beta"], plan["f"]


def random_policy(env):
    return env.to_physical(env.rng.uniform(-1.0, 1.0, (env.n_agents, 5)))


def local_max_policy(env):
    """Reference of the utility function: all data, maximum CPU frequency, no offloading (utility = 0)."""
    n, c = env.n_agents, env.cfg
    return ({"offload": np.zeros(n), "channel": np.zeros(n), "f": np.full(n, c.f_max),
                       "beta": np.ones(n), "p": np.full(n, c.p_min)})


def local_policy(env):
    n, c = env.n_agents, env.cfg
    beta, f = _local_plan(env)
    return ({"offload": np.zeros(n), "channel": np.zeros(n), "f": f, "beta": beta,
                       "p": np.full(n, c.p_min)})


def offload_all_policy(env):
    n, c = env.n_agents, env.cfg
    beta, f = _local_plan(env)
    return ({"offload": np.ones(n), "channel": np.arange(n) % c.n_channels, "f": f, "beta": beta,
                       "p": np.full(n, c.p_max)})


def greedy_policy(env):
    """Greedy on the server's channel estimate = the twin's reference plan without any learning."""
    return env.reference_plan()


def greedy_ea_policy(env, margin=0.9):
    """Energy-aware greedy: the twin's plan, but every offloading device transmits with the SMALLEST power
    that still meets margin * deadline on the forecast channel (instead of p_max)."""
    c, k, plan = env.cfg, env.task, env.reference_plan()
    g = 10.0 ** (np.where(env.info["d_pred"] <= c.coverage, env.info["g_pred"], -400.0) / 10.0)
    noise = c.noise_psd * c.bandwidth
    p = plan["p"].astype(float).copy()
    for i in np.flatnonzero(plan["offload"] > 0):
        t_left = margin * k["delta"][i] - plan["beta"][i] * k["c"][i] / c.f_edge
        if t_left <= 0 or g[i] <= 0:
            continue
        r_need = plan["beta"][i] * k["s"][i] / t_left
        p[i] = np.clip((2.0 ** (r_need / c.bandwidth) - 1.0) * noise / g[i], c.p_min, c.p_max)
    plan["p"] = p
    return plan


def oracle_policy(env):
    """Upper-bound reference only: the same plan computed with the TRUE channel at execution time."""
    mob = copy.deepcopy(env.mob)          # same random stream -> identical to the real next move
    mob.step()
    d = np.linalg.norm(mob.pos - env.bs, axis=1)
    g = np.where(channel_gain(d, env.cfg) > 0, gain_db(d, env.cfg), -400.0)
    return env.reference_plan(g_db=g)


BASELINES = {"Random": random_policy, "LocalMax": local_max_policy, "Local": local_policy,
             "OffloadAll": offload_all_policy, "Greedy": greedy_policy, "GreedyEA": greedy_ea_policy,
             "Oracle": oracle_policy}


def evaluate_policy(env, policy, episodes=20):
    """Mean team reward per step and per-device metrics of a policy on `env`."""
    keys = ("reward", "utility", "T", "E", "Q", "on_time", "quality_ok", "success", "offload")
    acc = {k: [] for k in keys}
    for _ in range(episodes):
        obs, done = env.reset(), False
        while not done:
            obs, _, done, info = env.step(policy(env) if callable(policy) else policy.act(obs))
            for k in keys:
                v = np.asarray(info[k], dtype=float)
                acc[k].append(np.minimum(v, 10.0) if k == "T" else v)     # failed uploads have T = inf-like
    return {k: float(np.mean(v)) for k, v in acc.items()}
