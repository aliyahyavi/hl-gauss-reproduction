"""A uniform circular replay buffer stored as fixed-size JAX arrays."""
import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class Buffer:
    obs: jnp.ndarray       # (N, *obs_shape) uint8
    actions: jnp.ndarray   # (N,) int32
    rewards: jnp.ndarray   # (N,) float32
    next_obs: jnp.ndarray  # (N, *obs_shape) uint8
    dones: jnp.ndarray     # (N,) float32
    ptr: jnp.ndarray       # () int32, next write position
    size: jnp.ndarray      # () int32, number of valid entries


def buffer_init(capacity, obs_shape):
    return Buffer(
        obs=jnp.zeros((capacity, *obs_shape), jnp.uint8),
        actions=jnp.zeros((capacity,), jnp.int32),
        rewards=jnp.zeros((capacity,), jnp.float32),
        next_obs=jnp.zeros((capacity, *obs_shape), jnp.uint8),
        dones=jnp.zeros((capacity,), jnp.float32),
        ptr=jnp.int32(0),
        size=jnp.int32(0),
    )


def buffer_add(buf, obs, actions, rewards, next_obs, dones):
    """Add a batch of E transitions (one per parallel environment)."""
    capacity = buf.actions.shape[0]
    n = actions.shape[0]
    idx = (buf.ptr + jnp.arange(n)) % capacity
    return buf.replace(
        obs=buf.obs.at[idx].set(obs.astype(jnp.uint8)),
        actions=buf.actions.at[idx].set(actions.astype(jnp.int32)),
        rewards=buf.rewards.at[idx].set(rewards.astype(jnp.float32)),
        next_obs=buf.next_obs.at[idx].set(next_obs.astype(jnp.uint8)),
        dones=buf.dones.at[idx].set(dones.astype(jnp.float32)),
        ptr=(buf.ptr + n) % capacity,
        size=jnp.minimum(buf.size + n, capacity),
    )


def buffer_sample(buf, key, batch_size):
    idx = jax.random.randint(key, (batch_size,), 0, jnp.maximum(buf.size, 1))
    return (buf.obs[idx], buf.actions[idx], buf.rewards[idx], buf.next_obs[idx], buf.dones[idx])
