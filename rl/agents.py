"""
MATD3 and MADDPG with centralised training and decentralised execution (CTDE).

Both algorithms are the SAME class with different switches, so every shared setting (networks,
learning rates, batch size, replay buffer, exploration schedule, soft-update rate) is identical:

    MADDPG : one centralised critic per agent, actor updated at every step, no target smoothing
    MATD3  : twin centralised critics per agent (clipped double-Q), delayed actor/target updates,
             target-policy smoothing

Hybrid action (default, `action_mode="hybrid"`): the offloading decision and the channel are ONE
categorical choice with K+1 options (local, channel 1..K). The actor outputs K+1 logits plus three
continuous values (tanh). The critic receives a one-hot vector; the actor is trained through a
straight-through Gumbel-Softmax sample, so the discrete choice gets a proper gradient.
`action_mode="quantized"` is the older scheme (threshold / rounding of a tanh output) and is kept
only as an ablation.

Checks that the earlier code failed and that tests.py now verifies:
  * the actor loss is back-propagated through the CURRENT policy action  a_i = pi_i(o_i),
  * the replay buffer stores the raw policy action in [-1, 1] (the environment maps it to physical units),
  * target actions are computed at training time from the target actors,
  * the end of an episode is a time limit, so the critic keeps bootstrapping from the real next state.
"""
import copy

import numpy as np
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, inp, out, hidden=128, out_act=None):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, out))
        self.out_act = out_act

    def forward(self, x):
        y = self.net(x)
        return self.out_act(y) if self.out_act is not None else y


class ReplayBuffer:
    def __init__(self, capacity, n_agents, obs_dim, act_dim):
        self.cap, self.ptr, self.size = capacity, 0, 0
        self.obs = np.zeros((capacity, n_agents, obs_dim), np.float32)
        self.act = np.zeros((capacity, n_agents, act_dim), np.float32)
        self.rew = np.zeros((capacity, n_agents), np.float32)
        self.obs2 = np.zeros((capacity, n_agents, obs_dim), np.float32)
        self.term = np.zeros((capacity, 1), np.float32)

    def push(self, obs, act, rew, obs2, terminal):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.obs2[i], self.term[i] = obs, act, rew, obs2, float(terminal)
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch, rng):
        idx = rng.integers(0, self.size, batch)
        return tuple(torch.as_tensor(x[idx]) for x in (self.obs, self.act, self.rew, self.obs2, self.term))


DEFAULTS = dict(hidden=128, actor_lr=5e-4, critic_lr=1e-3, gamma=0.5, tau=0.01, batch_size=256,
                buffer_size=200_000, warmup_steps=2_000, expl_start=0.4, expl_end=0.05,
                policy_noise=0.2, noise_clip=0.5, policy_delay=2, gumbel_tau=0.5, logit_reg=1e-3,
                zero_init=True)
N_CONT = 3       # continuous outputs: local time budget, quality target, transmit power


def plan_bonus(obs, n_disc, plan_bias, plan_index):
    """Logit bonus for the discrete choice of the twin's reference plan, read from the observation
    (obs[..., plan_index] = plan offload flag in {-1, 1}, obs[..., plan_index + 1] = plan channel scaled to [-1, 1]).
    A zero actor output therefore selects exactly the plan; the actor learns when to deviate from it."""
    k = n_disc - 1
    off = obs[..., plan_index] > 0
    ch = torch.clamp(torch.round((obs[..., plan_index + 1] + 1.0) / 2.0 * k - 0.5), 0, k - 1).long()
    choice = torch.where(off, ch + 1, torch.zeros_like(ch))
    return plan_bias * nn.functional.one_hot(choice, n_disc).float()


class MultiAgentDDPG:
    def __init__(self, n_agents, obs_dim, n_channels, algo="matd3", action_mode="hybrid", seed=0,
                 expl_decay_steps=20_000, plan_bias=0.0, plan_index=13, **kw):
        assert algo in ("matd3", "maddpg") and action_mode in ("hybrid", "quantized")
        hp = dict(DEFAULTS)
        hp.update(kw)
        self.hp, self.algo, self.action_mode = hp, algo, action_mode
        self.n_disc = n_channels + 1 if action_mode == "hybrid" else 0
        act_dim = self.n_disc + N_CONT if action_mode == "hybrid" else 2 + N_CONT
        self.n, self.obs_dim, self.act_dim, self.n_channels = n_agents, obs_dim, act_dim, n_channels
        self.plan_bias = plan_bias if action_mode == "hybrid" else 0.0      # residual around the twin's plan
        self.plan_index = plan_index
        self.twin_critics = algo == "matd3"
        self.policy_delay = hp["policy_delay"] if algo == "matd3" else 1
        self.policy_noise = hp["policy_noise"] if algo == "matd3" else 0.0
        self.expl_decay_steps = expl_decay_steps
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

        n_q = 2 if self.twin_critics else 1
        joint = n_agents * (obs_dim + act_dim)
        self.actors = nn.ModuleList([MLP(obs_dim, act_dim, hp["hidden"]) for _ in range(n_agents)])
        if hp["zero_init"]:                    # every actor starts with output 0 = "follow the twin's plan"
            for actor in self.actors:
                nn.init.zeros_(actor.net[-1].weight)
                nn.init.zeros_(actor.net[-1].bias)
        self.critics = nn.ModuleList([nn.ModuleList([MLP(joint, 1, hp["hidden"]) for _ in range(n_q)])
                                      for _ in range(n_agents)])
        self.actors_t, self.critics_t = copy.deepcopy(self.actors), copy.deepcopy(self.critics)
        for p in list(self.actors_t.parameters()) + list(self.critics_t.parameters()):
            p.requires_grad_(False)
        self.actor_opt = [torch.optim.Adam(a.parameters(), lr=hp["actor_lr"]) for a in self.actors]
        self.critic_opt = [torch.optim.Adam(c.parameters(), lr=hp["critic_lr"]) for c in self.critics]
        self.buffer = ReplayBuffer(hp["buffer_size"], n_agents, obs_dim, act_dim)
        self.steps, self.updates = 0, 0
        self.last = {}

    # ------------------------------------------------------------------ acting
    def _policy(self, net, obs, mode="greedy"):
        """Network output -> action vector.
        hybrid   : [one-hot over (local, ch 1..K)] + tanh(3 continuous)
        quantized: tanh(5)
        mode: "greedy" (arg-max one-hot) or "gumbel" (straight-through sample, differentiable)."""
        y = net(obs)
        if self.action_mode == "quantized":
            return torch.tanh(y), None
        logits, cont = y[:, :self.n_disc], torch.tanh(y[:, self.n_disc:])
        if self.plan_bias:
            logits = logits + plan_bonus(obs, self.n_disc, self.plan_bias, self.plan_index)
        if mode == "gumbel":
            disc = nn.functional.gumbel_softmax(logits, tau=self.hp["gumbel_tau"], hard=True)
        else:
            disc = nn.functional.one_hot(logits.argmax(dim=1), self.n_disc).float()
        return torch.cat([disc, cont], dim=1), logits

    @torch.no_grad()
    def act(self, obs):
        """Deterministic (noise-free) decentralised action: every actor sees only its own observation."""
        o = torch.as_tensor(np.asarray(obs, dtype=np.float32))
        return np.stack([self._policy(self.actors[i], o[i:i + 1])[0][0].numpy() for i in range(self.n)])

    def noise_std(self):
        hp = self.hp
        frac = min(1.0, max(0.0, (self.steps - hp["warmup_steps"]) / max(1, self.expl_decay_steps)))
        return hp["expl_start"] + frac * (hp["expl_end"] - hp["expl_start"])

    def _random_action(self):
        a = self.rng.uniform(-1.0, 1.0, (self.n, self.act_dim))
        if self.action_mode == "hybrid":
            a[:, :self.n_disc] = np.eye(self.n_disc)[self.rng.integers(0, self.n_disc, self.n)]
        return a

    def explore(self, obs):
        """Training action: uniform random during warm-up; afterwards the policy with Gaussian noise on the
        continuous outputs and (hybrid) a random discrete choice with probability noise_std()."""
        if self.steps < self.hp["warmup_steps"]:
            return self._random_action()
        a, std = self.act(obs), self.noise_std()
        c0 = self.n_disc if self.action_mode == "hybrid" else 0
        a[:, c0:] = np.clip(a[:, c0:] + self.rng.normal(0.0, std, a[:, c0:].shape), -1.0, 1.0)
        if self.action_mode == "hybrid":
            swap = self.rng.random(self.n) < std
            a[swap, :self.n_disc] = np.eye(self.n_disc)[self.rng.integers(0, self.n_disc, int(swap.sum()))]
        return a

    def store(self, obs, raw_action, reward, next_obs, terminal=False):
        self.buffer.push(obs, raw_action, reward, next_obs, terminal)
        self.steps += 1

    # ------------------------------------------------------------------ learning
    def _joint(self, obs, act):
        return torch.cat([obs.reshape(obs.shape[0], -1), act.reshape(act.shape[0], -1)], dim=1)

    def update(self):
        hp = self.hp
        if self.buffer.size < max(hp["batch_size"], hp["warmup_steps"]):
            return
        obs, act, rew, obs2, term = self.buffer.sample(hp["batch_size"], self.rng)
        self.updates += 1

        with torch.no_grad():                         # target joint action from the TARGET actors
            act2 = torch.stack([self._policy(self.actors_t[j], obs2[:, j])[0] for j in range(self.n)], dim=1)
            if self.policy_noise > 0:                 # target-policy smoothing on the continuous outputs
                c0 = self.n_disc
                eps = (torch.randn_like(act2[..., c0:]) * self.policy_noise).clamp(-hp["noise_clip"], hp["noise_clip"])
                act2 = torch.cat([act2[..., :c0], (act2[..., c0:] + eps).clamp(-1.0, 1.0)], dim=-1)
            x2 = self._joint(obs2, act2)
        x = self._joint(obs, act)

        closs = 0.0
        for i in range(self.n):
            with torch.no_grad():
                q2 = torch.min(torch.stack([q(x2) for q in self.critics_t[i]]), dim=0).values
                y = rew[:, i:i + 1] + hp["gamma"] * (1.0 - term) * q2
            loss = sum(nn.functional.mse_loss(q(x), y) for q in self.critics[i])
            self.critic_opt[i].zero_grad()
            loss.backward()
            self.critic_opt[i].step()
            closs += loss.item()
        self.last["critic_loss"] = closs / self.n

        if self.updates % self.policy_delay == 0:
            aloss = 0.0
            for i in range(self.n):
                joint_act = act.clone()
                pi, logits = self._policy(self.actors[i], obs[:, i], mode="gumbel")
                joint_act[:, i] = pi                                # agent i: its CURRENT policy
                loss = -self.critics[i][0](self._joint(obs, joint_act)).mean()
                if logits is not None:
                    loss = loss + hp["logit_reg"] * (logits ** 2).mean()
                self.actor_opt[i].zero_grad()
                loss.backward()
                self.actor_opt[i].step()
                aloss += loss.item()
            self.last["actor_loss"] = aloss / self.n
            with torch.no_grad():
                for net, tgt in ((self.actors, self.actors_t), (self.critics, self.critics_t)):
                    for p, pt in zip(net.parameters(), tgt.parameters()):
                        pt.mul_(1.0 - hp["tau"]).add_(hp["tau"] * p)

    # ------------------------------------------------------------------ checkpoints
    def state(self):
        return {"algo": self.algo, "action_mode": self.action_mode, "n_agents": self.n, "obs_dim": self.obs_dim,
                "act_dim": self.act_dim, "n_channels": self.n_channels, "hidden": self.hp["hidden"],
                "plan_bias": self.plan_bias, "plan_index": self.plan_index,
                "actors": [a.state_dict() for a in self.actors]}


class ActorPolicy:
    """Decentralised execution of trained actors loaded from a checkpoint (used by evaluation and by FL)."""

    def __init__(self, ckpt):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False) if isinstance(ckpt, str) else ckpt
        self.ck = ck
        self.n_disc = ck["n_channels"] + 1 if ck["action_mode"] == "hybrid" else 0
        self.plan_bias, self.plan_index = ck.get("plan_bias", 0.0), ck.get("plan_index", 13)
        self.actors = []
        for sd in ck["actors"]:
            a = MLP(ck["obs_dim"], ck["act_dim"], ck["hidden"])
            a.load_state_dict(sd)
            a.eval()
            self.actors.append(a)

    @torch.no_grad()
    def act(self, obs):
        o = torch.as_tensor(np.asarray(obs, dtype=np.float32))
        out = []
        for i, actor in enumerate(self.actors):
            y = actor(o[i:i + 1])[0]
            if self.n_disc:
                logits = y[:self.n_disc]
                if self.plan_bias:
                    logits = logits + plan_bonus(o[i], self.n_disc, self.plan_bias, self.plan_index)
                y = torch.cat([nn.functional.one_hot(logits.argmax(), self.n_disc).float(),
                               torch.tanh(y[self.n_disc:])])
            else:
                y = torch.tanh(y)
            out.append(y.numpy())
        return np.stack(out)
