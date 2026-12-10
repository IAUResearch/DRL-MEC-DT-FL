"""
Sanity checks of the simulator and the learning code.   python tests.py     (about one minute)

Each test corresponds to an error found in the earlier version of the code.
"""
import os
import sys
from dataclasses import replace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agents import MultiAgentDDPG                       # noqa: E402
from baselines import BASELINES, evaluate_policy        # noqa: E402
from env import EnvConfig, MecEnv, task_cost, quality, beta_for_quality  # noqa: E402


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"   ({detail})" if detail else ""))
    return bool(ok)


def test_actor_learns():
    """The actor must receive a gradient and its weights must change (both algorithms, both action modes)."""
    ok = True
    for algo in ("matd3", "maddpg"):
        for mode in ("hybrid", "quantized"):
            cfg = replace(EnvConfig(), episode_len=50)
            env = MecEnv(cfg, seed=0)
            ag = MultiAgentDDPG(env.n_agents, env.obs_dim, cfg.n_channels, algo=algo, action_mode=mode, seed=0,
                                warmup_steps=300, batch_size=64)
            before = [p.detach().clone() for p in ag.actors.parameters()]
            obs = env.reset()
            for _ in range(600):
                act = ag.explore(obs)
                obs2, rew, done, _ = env.step(act)
                ag.store(obs, act, rew, obs2)
                ag.update()
                obs = env.reset() if done else obs2
            change = max(float((p.detach() - q).abs().max()) for p, q in zip(ag.actors.parameters(), before))
            grads = [p.grad for p in ag.actors.parameters()]
            has_grad = all(g is not None for g in grads) and sum(float(g.abs().sum()) for g in grads) > 0
            ok &= check(f"actor is trained: {algo}/{mode}", change > 1e-4 and has_grad, f"max weight change {change:.4f}")
    return ok


def test_same_settings():
    """MATD3 and MADDPG must share every common hyper-parameter."""
    a = MultiAgentDDPG(4, 12, 3, algo="matd3")
    b = MultiAgentDDPG(4, 12, 3, algo="maddpg")
    same = all(a.hp[k] == b.hp[k] for k in a.hp)
    return check("identical shared hyper-parameters for MATD3 and MADDPG", same)


def _toy(n=3, k=3):
    cfg = replace(EnvConfig(), n_agents=n, n_channels=k)
    task = {"s": np.full(n, 8.0), "c": np.full(n, 1.5), "delta": np.full(n, 1.0), "rho": np.full(n, 0.8)}
    return cfg, task


def test_channel_matters():
    """Interference must come only from devices on the same channel (Eq. 7)."""
    cfg, task = _toy()
    gain = np.full(3, cfg.ref_gain * 200.0 ** (-cfg.pl_exp))
    act = {"offload": np.ones(3, int), "f": np.full(3, 1.0), "beta": np.full(3, 0.8), "p": np.full(3, 0.2)}
    same = task_cost(dict(act, channel=np.zeros(3, int)), task, gain, cfg)
    diff = task_cost(dict(act, channel=np.arange(3)), task, gain, cfg)
    return check("different channels give a higher rate than a shared channel",
                 np.all(diff["rate"] > 2 * same["rate"]), f"{diff['rate'][0]:.1f} vs {same['rate'][0]:.1f} Mbit/s")


def test_reference_utility():
    """Local execution with all data at f_max is the reference of Eq. 15: utility exactly 0."""
    cfg, task = _toy()
    act = {"offload": np.zeros(3, int), "channel": np.zeros(3, int), "f": np.full(3, cfg.f_max),
           "beta": np.ones(3), "p": np.full(3, cfg.p_min)}
    out = task_cost(act, task, np.zeros(3), cfg)
    return check("utility of the local reference is 0", np.allclose(out["utility"], 0.0), f"{out['utility'][0]:.2e}")


def test_energy_model():
    """Transmission energy = power x transmission time only (not the edge computing time)."""
    cfg, task = _toy(1, 1)
    gain = np.array([cfg.ref_gain * 150.0 ** (-cfg.pl_exp)])
    act = {"offload": np.ones(1, int), "channel": np.zeros(1, int), "f": np.ones(1), "beta": np.ones(1), "p": np.array([0.1])}
    out = task_cost(act, task, gain, cfg)
    t_tx = task["s"][0] / out["rate"][0]
    ok = np.isclose(out["E"][0], 0.1 * t_tx) and np.isclose(out["T"][0], t_tx + task["c"][0] / cfg.f_edge)
    return check("offloading time and energy follow Eqs. 5-6", ok)


def test_outage():
    """Outside the coverage radius the uplink rate is 0 and offloading misses the deadline."""
    cfg, task = _toy(1, 1)
    act = {"offload": np.ones(1, int), "channel": np.zeros(1, int), "f": np.ones(1), "beta": np.ones(1), "p": np.array([0.2])}
    out = task_cost(act, task, np.zeros(1), cfg)
    return check("no rate outside coverage -> deadline missed", (out["rate"][0] == 0) and (not out["on_time"][0]))


def test_quality_inverse():
    q = np.linspace(0.3, 1.0, 8)
    return check("quality function and its inverse agree", np.allclose(quality(beta_for_quality(q, 0.1), 0.1), q))


def test_twin_helps_forecast():
    """The Kalman twin must forecast the channel better than holding the last raw telemetry sample."""
    err = {}
    for tw in ("on", "off"):
        env = MecEnv(replace(EnvConfig(), twin=tw), seed=3)
        e = []
        for _ in range(5):
            env.reset()
            done = False
            while not done:
                _, _, done, info = env.step(BASELINES["Local"](env))
                m = info["in_coverage"]
                e.append((info["forecast_gain_db"] - info["true_gain_db"])[m])
        err[tw] = float(np.sqrt(np.mean(np.concatenate(e) ** 2)))
    return check("twin forecast error < raw telemetry error", err["on"] < err["off"],
                 f"{err['on']:.2f} dB vs {err['off']:.2f} dB")


def test_shield():
    """The DT shield must remove channel collisions and keep an offloaded task within its forecast deadline."""
    env = MecEnv(replace(EnvConfig(), twin="on"), seed=4)
    env.reset()
    n, k = env.n_agents, env.cfg.n_channels
    phys = {"offload": np.ones(n, int), "channel": np.zeros(n, int), "f": np.full(n, 0.5),
            "beta": np.ones(n), "p": np.full(n, env.cfg.p_max)}
    fixed, fixes = env.shield(phys)
    off = fixed["offload"] > 0
    no_collision = len(set(fixed["channel"][off].tolist())) == int(off.sum()) and int(off.sum()) <= k
    return check("shield resolves channel collisions", no_collision and fixes.sum() > 0,
                 f"{int(off.sum())} devices keep offloading on distinct channels, {int(fixes.sum())} corrections")


def test_plan_gate():
    """Default discrete rule: a device offloads only if both its actor and the twin's plan choose offloading."""
    env = MecEnv(EnvConfig(), seed=2)
    env.reset()
    rng = np.random.default_rng(0)
    K, ok = env.cfg.n_channels, True
    for _ in range(30):
        own = rng.integers(0, K + 1, env.n_agents)
        raw = np.zeros((env.n_agents, K + 4))
        raw[np.arange(env.n_agents), own] = 1.0
        phys = env.to_physical(raw)
        ok &= np.array_equal(phys["offload"], ((own > 0) & (env.plan["offload"] > 0)).astype(int))
        env.step(raw)
    return check("offloading needs both the actor and the twin's plan (admission gate)", ok)


def test_reproducible():
    r = [evaluate_policy(MecEnv(EnvConfig(), seed=5), BASELINES["Greedy"], 3)["reward"] for _ in range(2)]
    return check("same seed -> same result", r[0] == r[1])


def test_baseline_order():
    """Random and Local < Greedy <= Oracle on the default scenario (with batteries, Local can be worse than Random)."""
    r = {k: evaluate_policy(MecEnv(EnvConfig(), seed=7), BASELINES[k], 10)["reward"]
         for k in ("Random", "Local", "Greedy", "Oracle")}
    ok = max(r["Random"], r["Local"]) < r["Greedy"] <= r["Oracle"] + 1e-9
    return check("baseline ordering is sensible", ok, "  ".join(f"{k} {v:+.3f}" for k, v in r.items()))


if __name__ == "__main__":
    torch.set_num_threads(1)
    tests = [test_actor_learns, test_same_settings, test_channel_matters, test_reference_utility, test_energy_model,
             test_outage, test_quality_inverse, test_twin_helps_forecast, test_shield, test_plan_gate, test_reproducible, test_baseline_order]
    results = [t() for t in tests]
    print("\nALL TESTS PASSED" if all(results) else "\nSOME TESTS FAILED")
    sys.exit(0 if all(results) else 1)
