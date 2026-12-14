"""DQN on MinAtar with five interchangeable value losses.

    mse          scalar Q head, squared error (the "regression" baseline)
    mse_softmax  categorical head, but trained with squared error on its mean
                 (paper Fig. 11: is the softmax alone enough? -> no)
    hl_gauss     categorical head, cross-entropy to a Gaussian-smoothed target
    two_hot      categorical head, cross-entropy to a two-hot target
    c51          categorical head, cross-entropy to the projected
                 distributional Bellman target (Bellemare et al., 2017)
    huber        scalar Q head, Huber loss (delta = 1), as in the original DQN

The whole training loop is JIT-compiled and vmapped over seeds, so several
seeds train in parallel on one GPU.

Linear-probe mode (paper Fig. 16): if `probe_source` is set, the torso is
loaded from a trained agent and frozen; only a fresh linear head is trained.
"""
import dataclasses
import json
import os
import pickle
import time
from dataclasses import dataclass
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization, struct

from .buffer import Buffer, buffer_add, buffer_init, buffer_sample
from .envs import MinAtarEnv
from .losses import (c51_project, cross_entropy, expected_value, hl_gauss_probs,
                     make_support, two_hot_probs)
from .networks import QNetwork

LOSSES = ("mse", "mse_softmax", "hl_gauss", "two_hot", "c51", "huber")

# Optimiser settings from the paper (Sec. 5 / App. B): the cross-entropy
# methods use Adam lr 2.5e-4, eps 3.125e-4; DQN+Adam (MSE) uses lr 6.25e-5,
# eps 1.5e-4.
PAPER_OPT = {
    "mse": (6.25e-5, 1.5e-4),
    "huber": (6.25e-5, 1.5e-4),  # Dopamine's DQN+Adam
    "mse_softmax": (2.5e-4, 3.125e-4),
    "hl_gauss": (2.5e-4, 3.125e-4),
    "two_hot": (2.5e-4, 3.125e-4),
    "c51": (2.5e-4, 3.125e-4),
}


@dataclass(frozen=True)
class Config:
    game: str = "breakout"
    loss: str = "hl_gauss"
    total_frames: int = 3_000_000
    num_envs: int = 4                 # 1 gradient update per 4 frames, as in Atari DQN
    buffer_size: int = 100_000
    batch_size: int = 32
    gamma: float = 0.99
    lr: Optional[float] = None        # None -> paper value for this loss
    adam_eps: Optional[float] = None
    learning_starts: int = 20_000     # frames before the first update
    target_update_every: int = 1_000  # in gradient updates (= 4000 frames)
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay_frames: int = 250_000
    num_bins: int = 51
    v_min: float = -10.0
    v_max: float = 100.0
    sigma_ratio: float = 0.75         # sigma / bin width
    sigma_abs: Optional[float] = None  # if set: sigma in value units (overrides sigma_ratio)
    sticky_prob: float = 0.25
    reward_noise: float = 0.0         # scale of the noise added to training rewards
    noise_type: str = "gaussian"      # "gaussian": N(0, s^2); "uniform": U(0, s) as in the paper's Fig. 14
    bootstrap_truncation: bool = False  # True: a time-limit end does not stop bootstrapping
    width_mult: int = 1               # network width multiplier (scaling experiment)
    depth: int = 1                    # number of hidden Dense layers
    save_params: bool = False         # save final weights (needed by the probe)
    probe_source: Optional[str] = None  # path to a .params.pkl -> linear probe mode
    log_every_frames: int = 50_000

    def optimiser(self):
        lr, eps = PAPER_OPT[self.loss]
        return (self.lr if self.lr is not None else lr,
                self.adam_eps if self.adam_eps is not None else eps)


@struct.dataclass
class Runner:
    params: Any
    target_params: Any
    opt_state: Any
    buffer: Buffer
    env_state: Any
    obs: jnp.ndarray
    obs0: jnp.ndarray       # a fixed start state, used to log the predicted distribution
    ep_return: jnp.ndarray
    step: jnp.ndarray
    updates: jnp.ndarray
    rng: jnp.ndarray


def _select(pred, a, b):
    return jax.tree_util.tree_map(lambda x, y: jnp.where(pred, x, y), a, b)


def make_train(cfg: Config):
    assert cfg.loss in LOSSES, cfg.loss
    assert cfg.log_every_frames % cfg.num_envs == 0
    env = MinAtarEnv(cfg.game, cfg.sticky_prob)
    A, E, B = env.num_actions, cfg.num_envs, cfg.batch_size
    categorical = cfg.loss not in ("mse", "huber")
    K = cfg.num_bins
    net = QNetwork(A, K if categorical else 0, cfg.width_mult, cfg.depth)
    edges, centers, width = make_support(cfg.v_min, cfg.v_max, K)
    sigma = cfg.sigma_abs if cfg.sigma_abs is not None else cfg.sigma_ratio * width
    lr, adam_eps = cfg.optimiser()
    tx = optax.adam(lr, eps=adam_eps)
    steps_per_chunk = cfg.log_every_frames // E
    num_chunks = cfg.total_frames // cfg.log_every_frames
    probe = cfg.probe_source is not None

    def q_values(params, obs):
        out = net.apply(params, obs)
        return expected_value(out, centers) if categorical else out

    def loss_fn(params, target_params, batch):
        obs, a, r, next_obs, done = batch
        disc = cfg.gamma * (1.0 - done)
        out_a = net.apply(params, obs)[jnp.arange(B), a]          # (B,) or (B, K)
        next_out = net.apply(target_params, next_obs)              # (B, A) or (B, A, K)

        if cfg.loss == "c51":
            next_probs = jax.nn.softmax(next_out, axis=-1)
            a_star = jnp.argmax(jnp.sum(next_probs * centers, axis=-1), axis=-1)
            target = c51_project(next_probs[jnp.arange(B), a_star], r, disc, centers, width)
            loss = cross_entropy(out_a, jax.lax.stop_gradient(target))
            q_pred = expected_value(out_a, centers)
        else:
            next_q = expected_value(next_out, centers) if categorical else next_out
            y = jax.lax.stop_gradient(r + disc * jnp.max(next_q, axis=-1))
            if cfg.loss == "mse":
                q_pred = out_a
                loss = (q_pred - y) ** 2
            elif cfg.loss == "huber":
                q_pred = out_a
                loss = optax.huber_loss(q_pred, y, delta=1.0)
            elif cfg.loss == "mse_softmax":
                q_pred = expected_value(out_a, centers)
                loss = (q_pred - y) ** 2
            elif cfg.loss == "hl_gauss":
                loss = cross_entropy(out_a, hl_gauss_probs(y, edges, sigma))
                q_pred = expected_value(out_a, centers)
            else:  # two_hot
                loss = cross_entropy(out_a, two_hot_probs(y, centers, width))
                q_pred = expected_value(out_a, centers)
        return jnp.mean(loss), jnp.mean(q_pred)

    def init(rng, torso_params=None):
        rng, k_env, k_net, k_obs0 = jax.random.split(rng, 4)
        obs, env_state = jax.vmap(env.reset)(jax.random.split(k_env, E))
        obs0, _ = env.reset(k_obs0)
        params = net.init(k_net, obs)
        if torso_params is not None:  # linear probe: load the trained torso
            params = {"params": {**params["params"], "torso": torso_params}}
        return Runner(
            params=params, target_params=params, opt_state=tx.init(params),
            buffer=buffer_init(cfg.buffer_size, env.obs_shape),
            env_state=env_state, obs=obs, obs0=obs0[None].astype(jnp.uint8),
            ep_return=jnp.zeros((E,), jnp.float32),
            step=jnp.int32(0), updates=jnp.int32(0), rng=rng)

    def step_fn(rs: Runner, _):
        rng, k_explore, k_rand, k_env, k_sample, k_noise = jax.random.split(rs.rng, 6)

        # 1. act epsilon-greedily in E parallel environments
        frames = rs.step * E
        frac = jnp.clip(frames / cfg.eps_decay_frames, 0.0, 1.0)
        eps = cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)
        greedy = jnp.argmax(q_values(rs.params, rs.obs), axis=-1)
        random_a = jax.random.randint(k_rand, (E,), 0, A)
        action = jnp.where(jax.random.uniform(k_explore, (E,)) < eps, random_a, greedy)
        next_obs, env_state, reward, done, terminated, obs_true = jax.vmap(env.step)(
            jax.random.split(k_env, E), rs.env_state, action)
        reward = reward.astype(jnp.float32)
        done = done.astype(jnp.float32)
        terminated = terminated.astype(jnp.float32)

        # 2. store; the agent may see noisy rewards, logging uses the true ones
        if cfg.noise_type == "uniform":
            noise = jax.random.uniform(k_noise, (E,))
        else:
            noise = jax.random.normal(k_noise, (E,))
        train_reward = reward + cfg.reward_noise * noise
        if cfg.bootstrap_truncation:  # bootstrap from the true last state of a truncated episode
            buffer = buffer_add(rs.buffer, rs.obs, action, train_reward, obs_true, terminated)
        else:
            buffer = buffer_add(rs.buffer, rs.obs, action, train_reward, next_obs, done)
        ep_return = rs.ep_return + reward
        finished_sum = jnp.sum(ep_return * done)
        finished_cnt = jnp.sum(done)
        ep_return = ep_return * (1.0 - done)

        # 3. one gradient step (skipped until learning_starts)
        learn = (rs.step + 1) * E >= cfg.learning_starts
        batch = buffer_sample(buffer, k_sample, B)
        (loss, q_mean), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            rs.params, rs.target_params, batch)
        if probe:  # frozen torso: zero its gradients (Adam then never moves it)
            g = grads["params"]
            grads = {"params": {**g, "torso": jax.tree_util.tree_map(jnp.zeros_like, g["torso"])}}
        grad_norm = optax.global_norm(grads)
        upd, new_opt = tx.update(grads, rs.opt_state, rs.params)
        params = _select(learn, optax.apply_updates(rs.params, upd), rs.params)
        opt_state = _select(learn, new_opt, rs.opt_state)
        updates = rs.updates + learn.astype(jnp.int32)
        sync = learn & (updates % cfg.target_update_every == 0)
        target_params = _select(sync, params, rs.target_params)

        new_rs = Runner(params, target_params, opt_state, buffer, env_state, next_obs, rs.obs0,
                        ep_return, rs.step + 1, updates, rng)
        metrics = dict(ret_sum=finished_sum, ret_cnt=finished_cnt, trunc_cnt=jnp.sum(done * (1.0 - terminated)),
                       loss=loss * learn,
                       q=q_mean * learn, gnorm=grad_norm * learn, learn=learn.astype(jnp.float32))
        return new_rs, metrics

    def diagnostics(rs: Runner):
        """Extra measurements at the end of each chunk (cheap, no gradient)."""
        rng, k = jax.random.split(rs.rng)
        obs = buffer_sample(rs.buffer, k, 256)[0]
        feats = net.apply(rs.params, obs, method=QNetwork.features)
        dead = jnp.mean(jnp.all(feats <= 0.0, axis=0))  # units that never fire on the batch
        out0 = net.apply(rs.params, rs.obs0)
        if categorical:
            probs = jax.nn.softmax(out0[0], axis=-1)                 # (A, K)
            a0 = jnp.argmax(jnp.sum(probs * centers, axis=-1))
            hist = probs[a0]                                        # predicted value distribution
            v0 = jnp.sum(hist * centers)
        else:
            hist = jnp.zeros((K,))
            v0 = jnp.max(out0[0])
        return rs.replace(rng=rng), dict(dead=dead, hist=hist, v0=v0)

    def chunk(rs: Runner):
        rs, m = jax.lax.scan(step_fn, rs, None, length=steps_per_chunk)
        n_learn = jnp.maximum(m["learn"].sum(), 1.0)
        cnt = m["ret_cnt"].sum()
        rs, diag = diagnostics(rs)
        out = dict(
            ret=jnp.where(cnt > 0, m["ret_sum"].sum() / jnp.maximum(cnt, 1.0), jnp.nan),
            episodes=cnt,
            truncated=m["trunc_cnt"].sum(),
            loss=m["loss"].sum() / n_learn,
            q=m["q"].sum() / n_learn,
            gnorm=m["gnorm"].sum() / n_learn,
            **diag,
        )
        return rs, out

    return init, chunk, num_chunks


LOG_KEYS = ("ret", "episodes", "truncated", "loss", "q", "gnorm", "dead", "hist", "v0")


def run_experiment(cfg: Config, seeds, out_path=None, verbose=True):
    """Train len(seeds) independent agents in parallel; return/save the curves."""
    init, chunk, num_chunks = make_train(cfg)
    keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds, dtype=jnp.uint32))
    if cfg.probe_source is not None:
        with open(cfg.probe_source, "rb") as f:
            src = pickle.load(f)
        torso = jax.tree_util.tree_map(lambda x: jnp.asarray(x)[: len(seeds)], src["params"]["torso"])
        runners = jax.jit(jax.vmap(init))(keys, torso)
    else:
        runners = jax.jit(jax.vmap(init))(keys)
    chunk_v = jax.jit(jax.vmap(chunk), donate_argnums=0)

    logs = {k: [] for k in LOG_KEYS}
    t0 = time.time()
    for i in range(num_chunks):
        runners, m = chunk_v(runners)
        m = jax.device_get(m)
        for k in logs:
            logs[k].append(np.asarray(m[k]))
        if verbose:
            frames = (i + 1) * cfg.log_every_frames
            tag = cfg.loss + (" probe" if cfg.probe_source else "")
            print(f"[{cfg.game}/{tag}] {frames/1e6:5.2f}M frames | "
                  f"return {np.nanmean(m['ret']):7.2f} | loss {np.mean(m['loss']):.4f} | "
                  f"Q {np.mean(m['q']):6.2f} | dead {np.mean(m['dead']):.2f} | "
                  f"{time.time()-t0:6.0f}s", flush=True)

    result = {k: np.stack(v, axis=1) for k, v in logs.items()}  # (seeds, chunks[, K])
    result["frames"] = np.arange(1, num_chunks + 1) * cfg.log_every_frames
    result["seeds"] = np.asarray(seeds)
    result["wall_clock_s"] = np.asarray(time.time() - t0)
    result["config"] = np.asarray(json.dumps(dataclasses.asdict(cfg)))
    if out_path is not None:
        np.savez(out_path, **result)
        if cfg.save_params:
            state = serialization.to_state_dict(jax.device_get(runners.params))
            with open(params_path(out_path), "wb") as f:
                pickle.dump(state, f)
    return result


def params_path(npz_path):
    return os.path.splitext(npz_path)[0] + ".params.pkl"
