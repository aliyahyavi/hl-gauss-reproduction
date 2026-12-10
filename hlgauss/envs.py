"""MinAtar environments from gymnax, with our own sticky-action wrapper.

Sticky actions (Machado et al., 2018): with probability p the environment
ignores the agent's new action and repeats the previous one. This is the
source of stochasticity the paper's Figure 15 switches on and off.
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
        """Returns (obs, state, reward, done). Auto-resets when done."""
        k_sticky, k_env = jax.random.split(key)
        repeat = jax.random.uniform(k_sticky) < self.sticky_prob
        action = jnp.where(repeat, state.prev_action, action).astype(jnp.int32)
        out = self.env.step(k_env, state.env_state, action, self.params)
        if len(out) == 6:  # newer gymnax: (obs, state, reward, terminated, truncated, info)
            obs, env_state, reward, terminated, truncated, _ = out
            done = jnp.logical_or(terminated, truncated)
        else:              # older gymnax: (obs, state, reward, done, info)
            obs, env_state, reward, done, _ = out
        prev = jnp.where(done, 0, action).astype(jnp.int32)
        return obs, StickyState(env_state, prev), reward, done
