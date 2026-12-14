"""Check the environment wrapper against gymnax's own `step` (needs jax + gymnax).

  python tests/test_env.py

With random actions, every game must end its episodes no later than the time limit,
and Freeway (whose episodes have a fixed length) must end them at the same step as
gymnax's own `step`. This catches a wrapper that drops the time limit.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from hlgauss.envs import GAMES, MinAtarEnv  # noqa: E402


def episode_lengths(game, steps):
    env = MinAtarEnv(game, sticky_prob=0.25)
    limit = int(env.params.max_steps_in_episode)
    obs, state = env.reset(jax.random.PRNGKey(0))

    def body(carry, key):
        state, t = carry
        k_a, k_s = jax.random.split(key)
        a = jax.random.randint(k_a, (), 0, env.num_actions)
        _, state, _, done, _, _ = env.step(k_s, state, a)
        return (state, jnp.where(done, 0, t + 1)), (done, t + 1)

    _, (dones, lengths) = jax.lax.scan(body, (state, jnp.int32(0)), jax.random.split(jax.random.PRNGKey(1), steps))
    ended = lengths[dones]
    return limit, ended


def native_freeway_length(steps):
    """Episode length of Freeway with gymnax's own step (auto-reset, time limit included)."""
    env = MinAtarEnv("freeway", sticky_prob=0.0)
    obs, st = env.env.reset(jax.random.PRNGKey(0), env.params)

    def body(carry, key):
        st, t = carry
        k_a, k_s = jax.random.split(key)
        a = jax.random.randint(k_a, (), 0, env.num_actions)
        out = env.env.step(k_s, st, a, env.params)
        st = out[1]
        done = jnp.logical_or(out[3], out[4]) if len(out) == 6 else out[3]
        return (st, jnp.where(done, 0, t + 1)), (done, t + 1)

    _, (dones, lengths) = jax.lax.scan(body, (st, jnp.int32(0)), jax.random.split(jax.random.PRNGKey(2), steps))
    return lengths[dones]


if __name__ == "__main__":
    for game in GAMES:
        limit, ended = episode_lengths(game, steps=int(2.5 * 10_000))
        assert len(ended) > 0, f"{game}: no episode ended"
        assert int(ended.max()) <= limit, f"{game}: episode of {int(ended.max())} steps > limit {limit}"
        if game == "freeway":
            native = native_freeway_length(int(2.5 * 10_000))
            assert len(native) > 0 and int(ended.max()) == int(native.max()), \
                f"freeway: wrapper episodes last {int(ended.max())} steps, gymnax's own step {int(native.max())}"
        print(f"ok {game}: {len(ended)} episodes, longest {int(ended.max())} steps, limit {limit}")
