"""MinAtar environments from gymnax, with our own sticky-action wrapper.

Sticky actions (Machado et al., 2018): with probability p the environment
ignores the agent's new action and repeats the previous one. This is the
source of stochasticity the paper's Figure 15 switches on and off.

`step` returns (obs, state, reward, done, terminated, next_obs_true):
  done          the episode ended (game over or time limit): reset happened
  terminated    the episode ended by the game rules (not by a time limit)
  next_obs_true the observation reached by this step, before any reset
                (only differs from obs when done; needed to bootstrap
                through a time-limit truncation)
"""
from typing import Any

import gymnax
import jax
import jax.numpy as jnp
from flax import struct

GAMES = {
    "breakout": "Breakout-MinAtar",
    "asterix": "Asterix-MinAtar",
    "freeway": "Freeway-MinAtar",
    "space_invaders": "SpaceInvaders-MinAtar",
}


@struct.dataclass
class StickyState:
    env_state: Any
    prev_action: jnp.ndarray


def _step_no_reset(env, key, state, action, params):
    """One step without auto-reset -> (obs, state, reward, done, terminated).

    gymnax >= 1.0: `step_env` returns (obs, state, reward, terminated, info) and the
    time limit is applied only in `Environment.step` via `is_truncated`, so we apply
    it here too. Older gymnax: `step_env` already includes the time limit in `done`
    and cannot tell the two apart, so terminated = done.
    """
    out = env.step_env(key, state, action, params)
    if len(out) == 6:  # (obs, state, reward, terminated, truncated, info)
        obs, state, reward, terminated, truncated, _ = out
        return obs, state, reward, jnp.logical_or(terminated, truncated), terminated
    obs, state, reward, terminated, _ = out
    if hasattr(env, "is_truncated"):  # gymnax >= 1.0
        truncated = env.is_truncated(state, params)
        return obs, state, reward, jnp.logical_or(terminated, truncated), terminated
    return obs, state, reward, terminated, terminated  # older gymnax


class MinAtarEnv:
    def __init__(self, game: str, sticky_prob: float):
        self.env, params = gymnax.make(GAMES[game])
        # Make the base game deterministic in its action handling so that
        # sticky actions come only from our wrapper.
        if hasattr(params, "sticky_action_prob"):
            params = params.replace(sticky_action_prob=0.0)
        self.params = params
        self.sticky_prob = sticky_prob
        self.num_actions = self.env.num_actions
        self.obs_shape = tuple(self.env.observation_space(params).shape)

    def reset(self, key):
        obs, state = self.env.reset(key, self.params)
        return obs, StickyState(state, jnp.int32(0))

    def step(self, key, state, action):
        """One step with auto-reset; see the module docstring for the outputs."""
        k_sticky, k_env, k_reset = jax.random.split(key, 3)
        repeat = jax.random.uniform(k_sticky) < self.sticky_prob
        action = jnp.where(repeat, state.prev_action, action).astype(jnp.int32)
        # step without reset, so that the true next observation is available
        obs_st, env_st, reward, done, terminated = _step_no_reset(
            self.env, k_env, state.env_state, action, self.params)
        obs_re, env_re = self.env.reset_env(k_reset, self.params)
        env_state = jax.tree_util.tree_map(lambda r, s: jnp.where(done, r, s), env_re, env_st)
        obs = jnp.where(done, obs_re, obs_st)
        prev = jnp.where(done, 0, action).astype(jnp.int32)
        return obs, StickyState(env_state, prev), reward, done, terminated, obs_st
