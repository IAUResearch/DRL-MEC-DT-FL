"""
MEC environment with device mobility, a distance-based channel, per-channel interference, batteries with
energy harvesting and a Kalman-filter digital twin (DT) on the edge server.

The DT's probabilistic channel forecast is used in three places (the proposed design):
  1. observation of every agent: forecast gain, its uncertainty and the outage probability,
  2. the reference plan (reference_plan) around which the agents learn residual actions, and the action
     shield (shield) that checks every proposal on a pessimistic forecast before it is executed,
  3. federated-learning participant selection (../fl/mec_fl.py).

Everything the paper states as an equation is implemented here in one place, so the paper and the
code can be checked against each other line by line (see Guide-v3.pdf, section C).

Units:  distance m | time s | data Mbit | CPU cycles Gcycle | CPU frequency GHz (= Gcycle/s)
        power W | energy J | bandwidth MHz (so that rate = W * log2(1 + SINR) is in Mbit/s)
"""
import math
from dataclasses import dataclass, asdict, replace

import numpy as np


# =====================================================================================================
# configuration
# =====================================================================================================
@dataclass
class EnvConfig:
    # ---- network
    n_agents: int = 4            # devices in the cell (one agent per device)
    n_channels: int = 3          # orthogonal uplink channels K
    area: float = 800.0          # devices move in an area x area square, base station (BS) in the centre
    coverage: float = 500.0      # coverage radius R_b of the BS; outside it the uplink rate is 0
    bandwidth: float = 3.0       # W per channel [MHz]
    ref_gain: float = 1e-3       # channel power gain at 1 m (sigma_0), i.e. -30 dB
    pl_exp: float = 3.8          # path-loss exponent alpha
    noise_psd: float = 4e-15     # noise power per MHz [W/MHz]  (-174 dBm/Hz)
    # ---- devices / edge server
    f_min: float = 0.2           # local CPU frequency range [GHz]
    f_max: float = 1.0
    f_edge: float = 10.0         # edge CPU frequency given to one offloaded task [GHz]
    kappa: float = 1.0           # energy coefficient: E = kappa * cycles * f^2   [J / (Gcycle * GHz^2)]
    p_min: float = 0.01          # transmit power range [W]
    p_max: float = 0.2
    # ---- tasks (a new task per device in every control period)
    size: tuple = (4.0, 12.0)        # s_n   [Mbit]
    cycles: tuple = (1.0, 2.5)       # c_n   [Gcycle]
    deadline: tuple = (0.7, 1.3)     # delta_n [s]
    rho: tuple = (0.65, 0.95)        # quality threshold rho_n
    beta_min: float = 0.2            # smallest data fraction
    theta: float = 0.1               # curvature of the quality function Q(beta)
    # ---- utility (Eq. 15) and penalties
    mu: tuple = (0.1, 0.6, 0.3)      # weights of time, energy, quality (sum = 1)
    lam_T: float = 2.0               # penalty weight for missing the deadline
    lam_Q: float = 6.0               # penalty weight for missing the quality threshold
    slack: float = 0.2               # the deadline penalty is full once the overrun reaches slack * delta
    q_span: float = 0.25             # range of the quality action around its anchor (plan or threshold)
    anchored: bool = True            # constraint-anchored actions (False: absolute quality target, ablation)
    shield: bool = True              # DT action shield on the edge server (proposed); False = ablation
    shield_conf: float = 0.0         # pessimism of the shield: distance d_pred + shield_conf * d_std (1.0 hurt in tests)
    shield_margin: float = 1.0       # an offloaded task must fit into shield_margin * deadline on that forecast
    prior: bool = True               # residual learning around the twin's reference plan (proposed); False = ablation
    prior_bias: float = 1.0          # logit bonus of the plan's choice (only for discrete_rule = "bias")
    discrete_rule: str = "gate"      # how the actor's and the plan's discrete choices are combined (see to_physical)
    team_weight: float = 0.0         # learning signal of agent n = (1-w) * own reward + w * team mean
    # ---- battery with energy harvesting (couples the control periods in time)
    battery: bool = True             # False: unlimited energy (every period is an independent problem)
    b_max: float = 2.0               # battery capacity [J]
    harvest: tuple = (0.0, 0.8)      # energy harvested per control period, uniform [J]
    # ---- mobility (Gauss-Markov), control period
    dt: float = 5.0                  # control period: telemetry -> decision -> execution [s]
    speed: tuple = (3.0, 15.0)       # mean speed of a device [m/s]
    gm_alpha: float = 0.8            # memory of the Gauss-Markov velocity process
    sigma_v: float = 3.0             # velocity randomness [m/s]
    # ---- telemetry and digital twin
    twin: str = "on"                 # "on": forecast + uncertainty | "mean": forecast only | "off": last raw sample
    sigma_m: float = 10.0            # position measurement noise [m]
    drop: float = 0.2                # probability that a telemetry sample is lost
    kf_q: float = None               # Kalman process noise; None = calibrated automatically
    context: bool = True             # DT broadcasts rank / mean forecast gain of the other devices
    # ---- episode
    episode_len: int = 100

    def to_dict(self):
        return asdict(self)


OBS_DIM = 15     # see MecEnv._observe
PLAN_OBS = 13    # observation index of the plan's offload flag (the plan's channel follows at PLAN_OBS + 1)
TAU_MIN = 0.2    # smallest share of the deadline a device may plan for local computing


# =====================================================================================================
# physical model (Eqs. 1-15 of the paper)
# =====================================================================================================
def quality(beta, theta):
    """Q(beta) in [0, 1]: concave, Q(1) = 1 (diminishing return of using more data)."""
    return np.log1p(beta / theta) / math.log1p(1.0 / theta)


def beta_for_quality(q, theta):
    """Inverse of quality(): smallest data fraction that reaches quality q."""
    return theta * (np.exp(q * math.log1p(1.0 / theta)) - 1.0)


def channel_gain(dist, cfg):
    """Eq. 8: h = sigma_0 * d^(-alpha) inside the coverage radius, 0 outside."""
    d = np.maximum(dist, 1.0)
    return np.where(dist <= cfg.coverage, cfg.ref_gain * d ** (-cfg.pl_exp), 0.0)


def gain_db(dist, cfg):
    """Path gain in dB without the coverage cut (used for observations)."""
    return 10.0 * math.log10(cfg.ref_gain) - 10.0 * cfg.pl_exp * np.log10(np.maximum(dist, 1.0))


def rates(offload, channel, power, gain, cfg):
    """Eq. 7: uplink rate [Mbit/s] with interference only from devices on the SAME channel."""
    rx = offload * power * gain
    interf = np.zeros_like(rx)
    for k in range(cfg.n_channels):
        on_k = channel == k
        interf[on_k] = rx[on_k].sum() - rx[on_k]
    noise = cfg.noise_psd * cfg.bandwidth
    return cfg.bandwidth * np.log2(1.0 + rx / (noise + interf))


def task_cost(action, task, gain, cfg, battery=None):
    """
    Latency, energy, quality and utility of every device.

    action : dict with arrays offload {0,1}, channel {0..K-1}, f [GHz], beta, p [W]
    task   : dict with arrays s [Mbit], c [Gcycle], delta [s], rho
    gain   : true channel power gain during execution
    battery: energy available on each device [J] (None = unlimited). A device that needs more energy than it
             has runs out of battery: it spends what it has and the task fails (deadline missed).
    """
    x, beta = action["offload"].astype(float), action["beta"]
    s, c, delta, rho = task["s"], task["c"], task["delta"], task["rho"]

    # local execution (Eqs. 2-3):  T = beta*c/f ,  E = kappa*beta*c*f^2
    t_loc = beta * c / action["f"]
    e_loc = cfg.kappa * beta * c * action["f"] ** 2

    # offloading (Eqs. 5-7): T = beta*s/r + beta*c/f_e ,  E = p * (transmission time)
    r = rates(x, action["channel"], action["p"], gain, cfg)
    t_tx = beta * s / np.maximum(r, 1e-9)
    t_off = t_tx + beta * c / cfg.f_edge
    e_off = action["p"] * np.minimum(t_tx, delta)          # the device stops sending at its deadline

    T = np.where(x > 0, t_off, t_loc)                       # Eq. 11
    E = np.where(x > 0, e_off, e_loc)                       # Eq. 12
    Q = quality(beta, cfg.theta)                            # Eqs. 13-14
    empty = np.zeros_like(E, dtype=bool) if battery is None else E > battery + 1e-12
    if battery is not None:
        T = np.where(empty, 10.0 * delta, T)
        E = np.where(empty, battery, E)

    # reference = local execution with all data at the maximum frequency
    t_ref = c / cfg.f_max
    e_ref = cfg.kappa * c * cfg.f_max ** 2
    mu1, mu2, mu3 = cfg.mu
    util = (mu1 * np.clip((t_ref - T) / t_ref, -1.0, 1.0)
            + mu2 * np.clip((e_ref - E) / e_ref, -1.0, 1.0)
            - mu3 * (1.0 - Q))                              # Eq. 15
    pen_T = np.clip((T - delta) / (cfg.slack * delta), 0.0, 1.0)          # deadline constraint C3
    pen_Q = np.maximum((rho - Q) / rho, 0.0)                # quality constraint C4
    reward = util - cfg.lam_T * pen_T - cfg.lam_Q * pen_Q
    return {"T": T, "E": E, "Q": Q, "rate": r, "utility": util, "reward": reward,
            "on_time": T <= delta, "quality_ok": Q >= rho - 1e-9, "offload": x, "battery_empty": empty}


# =====================================================================================================
# mobility
# =====================================================================================================
class Mobility:
    """Gauss-Markov velocity around a per-device mean velocity; reflecting borders."""

    def __init__(self, cfg, rng):
        self.cfg, self.rng = cfg, rng
        self.reset()

    def reset(self):
        c, r, n = self.cfg, self.rng, self.cfg.n_agents
        self.pos = r.uniform(0.0, c.area, (n, 2))
        ang, spd = r.uniform(0, 2 * math.pi, n), r.uniform(*c.speed, n)
        self.vmean = np.stack([spd * np.cos(ang), spd * np.sin(ang)], 1)
        self.vel = self.vmean.copy()

    def step(self):
        c, a = self.cfg, self.cfg.gm_alpha
        self.vel = (a * self.vel + (1 - a) * self.vmean
                    + math.sqrt(1 - a * a) * c.sigma_v * self.rng.normal(size=self.vel.shape))
        self.pos = self.pos + c.dt * self.vel
        for k in range(2):
            lo, hi = self.pos[:, k] < 0, self.pos[:, k] > c.area
            self.pos[lo, k] *= -1
            self.pos[hi, k] = 2 * c.area - self.pos[hi, k]
            flip = lo | hi
            self.vel[flip, k] *= -1
            self.vmean[flip, k] *= -1


# =====================================================================================================
# digital twin: one constant-velocity Kalman filter per device
# =====================================================================================================
def cv_matrices(dt):
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    H = np.zeros((2, 4))
    H[0, 0] = H[1, 1] = 1.0
    return F, H


def cv_process_noise(q, dt):
    Q = np.zeros((4, 4))
    for a in range(2):
        Q[a, a], Q[a, a + 2], Q[a + 2, a], Q[a + 2, a + 2] = dt ** 3 / 3, dt ** 2 / 2, dt ** 2 / 2, dt
    return q * Q


class DigitalTwin:
    """state x = [px, py, vx, vy]; measurement z = noisy position (may be missing)."""

    def __init__(self, n, dt, q, sigma_m, v0_std=10.0):
        self.n = n
        self.F, self.H = cv_matrices(dt)
        self.Q = cv_process_noise(q, dt)
        self.R = np.eye(2) * sigma_m ** 2
        self.P0 = np.diag([sigma_m ** 2, sigma_m ** 2, v0_std ** 2, v0_std ** 2])
        self.x = np.zeros((n, 4))
        self.P = np.repeat(self.P0[None], n, 0)

    def reset(self, z0):
        self.x = np.zeros((self.n, 4))
        self.x[:, :2] = z0
        self.P = np.repeat(self.P0[None], self.n, 0)

    def update(self, z, valid):
        """Time update, then measurement update for every device whose telemetry arrived."""
        F, H, I4 = self.F, self.H, np.eye(4)
        for i in range(self.n):
            x = F @ self.x[i]
            P = F @ self.P[i] @ F.T + self.Q
            if valid[i]:
                S = H @ P @ H.T + self.R
                K = P @ H.T @ np.linalg.inv(S)
                x = x + K @ (z[i] - H @ x)
                P = (I4 - K @ H) @ P
            self.x[i], self.P[i] = x, P

    def forecast(self, steps=1):
        """Position mean and covariance `steps` control periods ahead."""
        x, P = self.x.copy(), self.P.copy()
        for _ in range(steps):
            x = x @ self.F.T
            P = np.einsum("ij,njk,lk->nil", self.F, P, self.F) + self.Q
        return x[:, :2], P[:, :2, :2]


_Q_CACHE = {}


def calibrate_q(cfg, n_traj=300, T=60, seed=12345):
    """Pick the process-noise level that minimises the one-step position forecast error on simulated
    trajectories of the SAME mobility model (done once per configuration and cached)."""
    key = (cfg.dt, cfg.speed, cfg.gm_alpha, cfg.sigma_v, cfg.sigma_m, cfg.drop, cfg.area)
    if key in _Q_CACHE:
        return _Q_CACHE[key]
    rng = np.random.default_rng(seed)
    mob = Mobility(replace(cfg, n_agents=n_traj), rng)
    truth = np.zeros((T, n_traj, 2))
    for t in range(T):
        truth[t] = mob.pos
        mob.step()
    z = truth + rng.normal(0, cfg.sigma_m, truth.shape)
    valid = rng.random((T, n_traj)) >= cfg.drop
    valid[0] = True
    best = (np.inf, None)
    for q in np.logspace(-2, 2, 17):
        tw = DigitalTwin(n_traj, cfg.dt, q, cfg.sigma_m)
        tw.reset(z[0])
        err = []
        for t in range(1, T - 1):
            tw.update(z[t], valid[t])
            if t >= 5:
                pred, _ = tw.forecast(1)
                err.append(np.sum((pred - truth[t + 1]) ** 2, axis=1))
        mse = float(np.mean(err))
        if mse < best[0]:
            best = (mse, float(q))
    _Q_CACHE[key] = best[1]
    return best[1]


def _norm_cdf(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


# =====================================================================================================
# environment
# =====================================================================================================
class MecEnv:
    """
    One control period (cfg.dt seconds):
      1. telemetry (noisy position, sometimes lost) reaches the edge server; the DT is updated,
      2. every device observes its new task and the channel information the server can provide,
      3. all devices act simultaneously,
      4. the devices move; the tasks are executed over the channel that holds AT EXECUTION TIME
         (one control period after the telemetry) -> acting on stale information is costly.
    """

    def __init__(self, cfg=None, seed=0):
        self.cfg = cfg or EnvConfig()
        assert self.cfg.twin in ("on", "mean", "off")
        self.rng = np.random.default_rng(seed)
        self.n_agents = self.cfg.n_agents
        self.obs_dim = OBS_DIM
        self.bs = np.array([self.cfg.area / 2.0, self.cfg.area / 2.0])
        self.mob = Mobility(self.cfg, self.rng)
        q = self.cfg.kf_q if self.cfg.kf_q is not None else calibrate_q(self.cfg)
        self.kf_q = q
        self.twin = DigitalTwin(self.n_agents, self.cfg.dt, q, self.cfg.sigma_m)
        self.t = 0

    # ------------------------------------------------------------------ helpers
    def _dist(self, pos):
        return np.linalg.norm(pos - self.bs, axis=-1)

    def _new_tasks(self):
        c, r, n = self.cfg, self.rng, self.n_agents
        self.task = {"s": r.uniform(*c.size, n), "c": r.uniform(*c.cycles, n),
                     "delta": r.uniform(*c.deadline, n), "rho": r.uniform(*c.rho, n)}

    def _telemetry(self, first=False):
        c = self.cfg
        z = self.mob.pos + self.rng.normal(0, c.sigma_m, self.mob.pos.shape)
        valid = self.rng.random(self.n_agents) >= c.drop
        if first:
            valid[:] = True
            self.twin.reset(z)
            self.hold = z.copy()
        else:
            self.twin.update(z, valid)
            self.hold = np.where(valid[:, None], z, self.hold)      # raw pipeline: keep the last sample

    def channel_info(self):
        """What the edge server knows about the channel each device will see at execution time."""
        c = self.cfg
        if c.twin == "off":                      # no twin: last raw position, no forecast, no uncertainty
            d_now = d_pred = self._dist(self.hold)
            sd = np.zeros(self.n_agents)
        else:
            d_now = self._dist(self.twin.x[:, :2])
            pos, P = self.twin.forecast(1)
            diff = pos - self.bs
            d_pred = np.maximum(np.linalg.norm(diff, axis=1), 1.0)
            u = diff / d_pred[:, None]                                # radial direction
            sd = np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", u, P, u), 0.0))
            if c.twin == "mean":
                sd = np.zeros(self.n_agents)
        g_now, g_pred = gain_db(d_now, c), gain_db(d_pred, c)
        g_std = (10.0 * c.pl_exp / math.log(10.0)) * sd / np.maximum(d_pred, 1.0)     # dB, delta method
        p_out = np.where(sd > 0, _norm_cdf((d_pred - c.coverage) / np.maximum(sd, 1e-6)),
                         (d_pred > c.coverage).astype(float))
        return {"g_now": g_now, "g_pred": g_pred, "g_std": g_std, "p_out": p_out, "d_pred": d_pred, "d_std": sd}

    def reference_plan(self, g_db=None, margin=0.9):
        """
        Model-based reference plan computed by the edge server from the twin's channel forecast
        (or from `g_db`, e.g. the true gain for the Oracle baseline):
          * every device gets a local plan: the smallest data fraction that meets its quality threshold and
            the slowest CPU frequency that meets its deadline (least energy);
          * the K devices with the best forecast channel get one channel each and offload, with the largest
            data fraction the forecast rate can deliver within margin * deadline (at least the fraction needed
            for the quality threshold), at maximum power; otherwise they stay local.
        This is also the "Greedy" baseline.
        """
        c, k, n = self.cfg, self.task, self.n_agents
        if g_db is None:
            g_db = np.where(self.info["d_pred"] <= c.coverage, self.info["g_pred"], -400.0)
        b_need = np.clip(beta_for_quality(k["rho"], c.theta) + 1e-3, c.beta_min, 1.0)
        beta = np.minimum(b_need, np.maximum(k["delta"] * c.f_max / k["c"], c.beta_min))   # keep the deadline
        f = np.clip(beta * k["c"] / k["delta"] * 1.02, c.f_min, c.f_max)
        offload, channel = np.zeros(n, int), np.zeros(n, int)
        noise = c.noise_psd * c.bandwidth
        for ch, i in enumerate(np.argsort(-g_db)[:c.n_channels]):
            rate = c.bandwidth * np.log2(1.0 + c.p_max * 10.0 ** (g_db[i] / 10.0) / noise)
            b_max = margin * k["delta"][i] / (k["s"][i] / max(rate, 1e-9) + k["c"][i] / c.f_edge)
            if b_max >= b_need[i]:
                offload[i], channel[i], beta[i] = 1, ch, min(b_max, 1.0)
        return {"offload": offload, "channel": channel, "f": f, "beta": beta, "p": np.full(n, c.p_max)}

    def _observe(self):
        c, k = self.cfg, self.task
        info = self.info = self.channel_info()
        n = self.n_agents
        self.plan = self.reference_plan()
        g = (info["g_pred"] + 100.0) / 30.0
        if c.context and n > 1:
            order = np.argsort(np.argsort(-info["g_pred"]))            # 0 = best forecast channel
            rank = order / (n - 1)
            others = (g.sum() - g) / (n - 1)
        else:
            rank, others = np.zeros(n), np.zeros(n)
        # workload features: time needed for ALL the data, relative to the deadline
        noise = c.noise_psd * c.bandwidth
        solo_rate = c.bandwidth * np.log2(1.0 + c.p_max * 10.0 ** (info["g_pred"] / 10.0) / noise)
        load_off = (k["s"] / np.maximum(solo_rate, 1e-9) + k["c"] / c.f_edge) / k["delta"]   # forecast channel
        load_loc = (k["c"] / c.f_max) / k["delta"]
        obs = np.stack([
            (k["s"] - c.size[0]) / (c.size[1] - c.size[0]) * 2 - 1,
            (k["c"] - c.cycles[0]) / (c.cycles[1] - c.cycles[0]) * 2 - 1,
            (k["delta"] - c.deadline[0]) / (c.deadline[1] - c.deadline[0]) * 2 - 1,
            (k["rho"] - c.rho[0]) / (c.rho[1] - c.rho[0]) * 2 - 1,
            (info["g_now"] + 100.0) / 30.0,
            g,
            info["g_std"] / 10.0,
            info["p_out"] * 2 - 1,
            rank * 2 - 1,
            others,
            np.minimum(load_off, 4.0) - 1.0,
            np.minimum(load_loc, 4.0) - 1.0,
            self.battery / c.b_max * 2.0 - 1.0 if c.battery else np.zeros(n),
            self.plan["offload"] * 2.0 - 1.0 if c.prior else np.zeros(n),
            (self.plan["channel"] + 0.5) / c.n_channels * 2 - 1 if c.prior else np.zeros(n),
        ], axis=1)
        return obs.astype(np.float32)

    # ------------------------------------------------------------------ action mapping
    def to_physical(self, raw):
        """
        actor output  ->  physical decision variables (xi, k, f, beta, p).

        hybrid   (N x (K+4)): one-hot over (local, channel 1..K), then 3 values in [-1, 1]
        quantized (N x 5)   : offload if a0 > 0, channel by rounding a1, then 3 values in [-1, 1]

        With cfg.prior = True (proposed) the twin's reference plan (self.plan, see reference_plan) is used:
          * discrete choice, cfg.discrete_rule = "gate" (default): a device offloads only if BOTH its actor and
            the plan choose offloading (the plan acts as a forecast-based admission gate; the channel is the
            plan's). "gate_min" (lower of the two channel indices) gives identical results, because the channels
            are symmetric and the shield removes collisions. "bias" (logit bonus for the plan inside the actor)
            was tested and is clearly worse;
          * continuous outputs are residuals around the plan: quality target q_plan + q_span * a, CPU frequency
            f_plan * 2^a (scaled with the data fraction) and transmit power p_plan * 4^a.
        With cfg.prior = False the outputs are interpreted as follows:

        The continuous outputs are expressed relative to the task, which makes the mapping easy to learn:
          * local time budget tau in [TAU_MIN, 1]     ->  f = clip(beta * c / (tau * delta), f_min, f_max)
          * quality target, anchored at the task's threshold (cfg.anchored = True, proposed):
                q = clip(rho + q_span * a, Q(beta_min), 1)        ->  beta = Q^-1(q)
            so the neutral output a = 0 meets the quality constraint exactly; with cfg.anchored = False
            the target is absolute, q in [Q(beta_min), 1] (ablation)
          * transmit power                            ->  p in [p_min, p_max]
        """
        c, k = self.cfg, self.task
        a = np.asarray(raw, dtype=np.float64)
        n, K = self.n_agents, c.n_channels
        q_min = quality(c.beta_min, c.theta)
        x = np.clip(a[:, -3:], -1.0, 1.0)                              # continuous outputs: time, quality, power
        if c.prior:
            pl = self.plan
            plan_choice = np.where(pl["offload"] > 0, pl["channel"] + 1, 0)
            if a.shape[1] == K + 4:                                   # hybrid
                own = a[:, :K + 1].argmax(axis=1)                     # the actor's choice: 0 = local, k+1 = channel k
                if c.discrete_rule == "gate_min":    # offload only if actor AND plan offload; lower channel index
                    choice = np.minimum(own, plan_choice)
                elif c.discrete_rule == "gate":      # offload only if actor AND plan offload; the plan's channel
                    choice = np.where((own > 0) & (plan_choice > 0), plan_choice, 0)
                else:                                # "bias": the actor added a logit bonus for the plan itself
                    choice = own
            else:                                                     # quantized: dead zone keeps the plan
                off = np.where(np.abs(a[:, 0]) < 0.5, pl["offload"], (a[:, 0] > 0).astype(int))
                ch = np.where(np.abs(a[:, 1]) < 0.5, pl["channel"],
                              np.minimum(((np.clip(a[:, 1], -1, 1) + 1) / 2 * K).astype(int), K - 1))
                choice = np.where(off > 0, ch + 1, 0)
            offload, channel = (choice > 0).astype(int), np.maximum(choice - 1, 0)
            # residuals around the plan (a = 0 reproduces the plan)
            q = np.clip(quality(pl["beta"], c.theta) + c.q_span * x[:, 1], q_min, 1.0)
            beta = np.clip(beta_for_quality(q, c.theta), c.beta_min, 1.0)
            f = np.clip(pl["f"] * (beta / pl["beta"]) * 2.0 ** x[:, 0], c.f_min, c.f_max)   # same time budget
            p = np.clip(pl["p"] * 4.0 ** x[:, 2], c.p_min, c.p_max)
            return {"offload": offload, "channel": channel, "f": f, "beta": beta, "p": p}

        if a.shape[1] == K + 4:                                       # hybrid
            choice = a[:, :K + 1].argmax(axis=1)
            offload, channel = (choice > 0).astype(int), np.maximum(choice - 1, 0)
        else:                                                         # quantized
            offload = (a[:, 0] > 0).astype(int)
            channel = np.minimum(((np.clip(a[:, 1], -1, 1) + 1) / 2 * K).astype(int), K - 1)
        u = (x + 1.0) / 2.0
        if c.anchored:
            q = np.clip(k["rho"] + c.q_span * x[:, 1], q_min, 1.0)
        else:
            q = q_min + u[:, 1] * (1.0 - q_min)
        beta = np.clip(beta_for_quality(q, c.theta), c.beta_min, 1.0)
        tau = TAU_MIN + u[:, 0] * (1.0 - TAU_MIN)
        return {"offload": offload, "channel": channel,
                "f": np.clip(beta * k["c"] / (tau * k["delta"]), c.f_min, c.f_max),
                "beta": beta, "p": c.p_min + u[:, 2] * (c.p_max - c.p_min)}

    # ------------------------------------------------------------------ digital-twin action shield
    def shield(self, phys):
        """
        Runs on the edge server, where the twin lives, BEFORE the proposed actions are executed.
        The twin evaluates every proposal on its channel forecast (distance d_pred + shield_conf * d_std;
        default shield_conf = 0, i.e. the forecast mean; with twin "off": the last raw position)
        and corrects only what it predicts to fail:
          1. two devices propose the same channel -> the one with the better forecast keeps it,
             the other gets a free channel if there is one, otherwise computes locally;
          2. an offloaded task predicted to miss its deadline -> the data fraction is reduced to the largest
             one that fits (never below the quality threshold); if that is impossible -> local execution;
          3. a local task predicted to miss its deadline -> the CPU frequency is raised (up to f_max).
        Returns the corrected decisions and the number of corrections per device.
        """
        c, k, info = self.cfg, self.task, self.info
        n = self.n_agents
        a = {key: np.array(v, dtype=float) for key, v in phys.items()}
        fixes = np.zeros(n)
        d = np.maximum(info["d_pred"] + c.shield_conf * info["d_std"], 1.0)
        g = channel_gain(d, c)
        b_need = np.clip(beta_for_quality(k["rho"], c.theta), c.beta_min, 1.0)

        def local_plan(i):
            a["offload"][i] = 0
            a["beta"][i] = max(a["beta"][i], b_need[i]) if a["beta"][i] < b_need[i] else a["beta"][i]

        # 1. channel conflicts
        off = np.flatnonzero(a["offload"] > 0)
        taken = set()
        for i in off[np.argsort(-g[off])]:
            ch = int(a["channel"][i])
            if ch in taken:
                free = [x for x in range(c.n_channels) if x not in taken]
                fixes[i] += 1
                if free:
                    a["channel"][i] = free[0]
                else:
                    local_plan(i)
                    continue
            taken.add(int(a["channel"][i]))
        # 2. offloaded tasks on the pessimistic forecast (each device now has its own channel)
        noise = c.noise_psd * c.bandwidth
        for i in np.flatnonzero(a["offload"] > 0):
            rate = c.bandwidth * np.log2(1.0 + a["p"][i] * g[i] / noise)
            per_unit = k["s"][i] / max(rate, 1e-9) + k["c"][i] / c.f_edge          # time per unit of beta
            if a["beta"][i] * per_unit > c.shield_margin * k["delta"][i]:
                fixes[i] += 1
                b_fit = c.shield_margin * k["delta"][i] / per_unit
                if b_fit >= b_need[i]:
                    a["beta"][i] = min(a["beta"][i], b_fit)
                else:
                    local_plan(i)
        # 3. local tasks
        for i in np.flatnonzero(a["offload"] == 0):
            f_req = a["beta"][i] * k["c"][i] / k["delta"][i]
            if a["f"][i] < f_req:
                fixes[i] += 1
                a["f"][i] = min(c.f_max, 1.02 * f_req)
        a["offload"], a["channel"] = a["offload"].astype(int), a["channel"].astype(int)
        return a, fixes

    # ------------------------------------------------------------------ gym-like API
    def reset(self):
        self.t = 0
        self.mob.reset()
        self.battery = self.rng.uniform(0.5, 1.0, self.n_agents) * self.cfg.b_max
        self._telemetry(first=True)
        self._new_tasks()
        return self._observe()

    def step(self, action):
        """action: raw actor outputs (N x 5 array) or a dict of physical decisions (rule-based baselines).
        returns obs (N, OBS_DIM), learning signal per agent (N,), done, info (info['reward'] = per-device reward)"""
        phys = action if isinstance(action, dict) else self.to_physical(action)
        phys = {k: np.asarray(v) for k, v in phys.items()}
        fixes = np.zeros(self.n_agents)
        if self.cfg.shield and not isinstance(action, dict):      # learned policies only; rules are not changed
            phys, fixes = self.shield(phys)
        self.mob.step()                                              # devices move before execution
        gain = channel_gain(self._dist(self.mob.pos), self.cfg)       # true channel during execution
        out = task_cost(phys, self.task, gain, self.cfg, self.battery if self.cfg.battery else None)
        if self.cfg.battery:
            out["battery_before"] = self.battery.copy()
            self.battery = np.clip(self.battery - out["E"] + self.rng.uniform(*self.cfg.harvest, self.n_agents),
                                   0.0, self.cfg.b_max)
        out["true_gain_db"] = gain_db(self._dist(self.mob.pos), self.cfg)
        out["forecast_gain_db"] = self.info["g_pred"]
        out["in_coverage"] = gain > 0
        out["success"] = out["on_time"] & out["quality_ok"]
        out["action"] = phys
        out["shield_fixes"] = fixes
        w = self.cfg.team_weight                                     # the reported metric is always the team mean
        reward = ((1.0 - w) * out["reward"] + w * np.mean(out["reward"])).astype(np.float32)
        self.t += 1
        done = self.t >= self.cfg.episode_len                         # time limit, NOT a terminal state
        self._telemetry()
        self._new_tasks()
        return self._observe(), reward, done, out
