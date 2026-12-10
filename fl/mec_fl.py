"""
Federated learning on the mobile-edge network of rl/env.py.

The FL clients are the devices of several MEC cells (one cell = the number of agents the controller was
trained with). One FL round is one control period:

  1. every device observes its local-training task and the server's channel information,
  2. the controller (trained MATD3 actors, or a rule) decides offloading / channel / CPU / data fraction,
  3. the server PREDICTS, for every client, the probability of finishing before the deadline
     (from the digital twin's forecast and its uncertainty),
  4. the server selects the participants of the round,
  5. the devices move, the round is executed over the true channel. A selected client contributes to the
     aggregation only if (a) its training task met the deadline and (b) its model update reached the
     server: a client that trained locally must upload `model_mbit` Mbit within `upload_budget` seconds
     (a client whose training was offloaded needs no upload, the edge server already holds the result).
     Every other selected client is a straggler and is left out of the aggregation.

Selection rules (--select):
  random    uniform random clients                                    (standard FedAvg / FedProx)
  predict   clients with the highest predicted on-time probability    (needs the prediction of step 3)
  reliable  predicted on-time probability x participation fairness    (proposed)
  oracle    clients that really finish on time                        (upper bound, not realisable)
With --twin off the prediction of step 3 uses the last raw telemetry sample and has no uncertainty.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rl"))
from agents import ActorPolicy                                    # noqa: E402
from baselines import BASELINES                                    # noqa: E402
from env import EnvConfig, MecEnv, channel_gain, task_cost         # noqa: E402


class FLMecWorld:
    def __init__(self, n_clients, controller="matd3", ckpt=None, twin=None, seed=0, samples=64, fairness=0.5,
                 model_mbit=6.0, upload_budget=1.0, env_overrides=None):
        self.n_clients, self.samples, self.fairness = n_clients, samples, fairness
        self.model_mbit, self.upload_budget = model_mbit, upload_budget
        self.rng = np.random.default_rng(seed + 77)
        cfg_kw = {}
        if controller == "matd3":
            if not ckpt:
                raise ValueError("--controller matd3 needs --mec_ckpt (a .pt file written by rl/train.py)")
            self.policy = ActorPolicy(ckpt)
            cfg_kw = dict(self.policy.ck["config"])
            for k, v in cfg_kw.items():
                if isinstance(v, list):
                    cfg_kw[k] = tuple(v)
        else:
            self.policy = BASELINES[{"greedy": "Greedy", "local": "Local", "random": "Random"}[controller]]
        if twin is not None:
            cfg_kw["twin"] = twin
        cfg_kw.update(env_overrides or {})
        cfg_kw["episode_len"] = 10 ** 9                  # FL is one long episode, the devices keep moving
        self.cfg = EnvConfig(**cfg_kw)
        self.group = self.cfg.n_agents
        self.n_cells = int(np.ceil(n_clients / self.group))
        self.envs = [MecEnv(self.cfg, seed=seed * 1000 + g) for g in range(self.n_cells)]
        self.obs = [e.reset() for e in self.envs]
        self.count = np.zeros(n_clients)                 # how often each client was aggregated

    def describe(self):
        name = "trained actors" if isinstance(self.policy, ActorPolicy) else self.policy.__name__
        return f"{self.n_clients} clients in {self.n_cells} cells of {self.group}, twin={self.cfg.twin}, controller={name}"

    # ---- delivery of the model update
    def _delivered(self, out, gain, cfg):
        """on time AND (training offloaded OR the model upload fits into the upload budget)."""
        rate = cfg.bandwidth * np.log2(1.0 + cfg.p_max * gain / (cfg.noise_psd * cfg.bandwidth))
        t_up = self.model_mbit / np.maximum(rate, 1e-9)
        ok = out["on_time"] & ((out["offload"] > 0) | (t_up <= self.upload_budget))
        e_up = np.where(out["offload"] > 0, 0.0, cfg.p_max * np.minimum(t_up, self.upload_budget))
        return ok, e_up

    # ---- step 3: probability that the update is delivered, from the twin's forecast distribution
    def _p_delivered(self, env, phys):
        cfg, info, n = env.cfg, env.info, env.n_agents
        d = info["d_pred"][None, :] + info["d_std"][None, :] * self.rng.normal(size=(self.samples, n))
        ok = np.zeros(n)
        for m in range(self.samples):
            gain = channel_gain(np.maximum(d[m], 1.0), cfg)
            ok += self._delivered(task_cost(phys, env.task, gain, cfg, env.battery if cfg.battery else None),
                                  gain, cfg)[0]
        return ok / self.samples

    def round(self, k, select="reliable"):
        """Runs one control period in every cell. Returns the chosen client indices and per-client results."""
        p_hat, phys_all = [], []
        for env, obs in zip(self.envs, self.obs):
            act = self.policy.act(obs) if isinstance(self.policy, ActorPolicy) else self.policy(env)
            phys = act if isinstance(act, dict) else env.to_physical(act)
            if not isinstance(act, dict) and env.cfg.shield:            # learned controller: DT action shield
                phys, _ = env.shield(phys)
            phys_all.append(phys)
            p_hat.append(self._p_delivered(env, phys))
        res = {key: [] for key in ("on_time", "T", "E", "beta", "offload", "delta")}
        for g, (env, phys) in enumerate(zip(self.envs, phys_all)):
            delta = env.task["delta"].copy()
            self.obs[g], _, _, info = env.step(phys)
            gain = channel_gain(np.linalg.norm(env.mob.pos - env.bs, axis=1), env.cfg)      # channel during the round
            ok, e_up = self._delivered(info, gain, env.cfg)
            for key, v in (("on_time", ok), ("T", np.minimum(info["T"], 10.0)), ("E", info["E"] + e_up),
                           ("beta", phys["beta"]), ("offload", info["offload"]), ("delta", delta)):
                res[key].append(np.asarray(v, dtype=float))
        n = self.n_clients
        res = {key: np.concatenate(v)[:n] for key, v in res.items()}
        p_hat = np.concatenate(p_hat)[:n]
        k = min(k, n)
        tie = self.rng.random(n) * 1e-6                   # random tie-breaking
        if select == "random":
            idx = self.rng.choice(n, k, replace=False)
        elif select == "predict":
            idx = np.argsort(-(p_hat + tie))[:k]
        elif select == "reliable":
            score = p_hat * (1.0 + self.count) ** (-self.fairness)
            idx = np.argsort(-(score + tie))[:k]
        elif select == "oracle":
            idx = np.argsort(-(res["on_time"] + tie))[:k]
        else:
            raise ValueError(select)
        ok = res["on_time"][idx] > 0
        self.count[idx[ok]] += 1
        res.update({"idx": idx, "ok": ok, "p_hat": p_hat})
        return res
