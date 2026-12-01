"""Value representations and losses: regression vs classification.

All categorical methods share one support: `num_bins` bins of equal width
covering [v_min, v_max]. The bin *centers* are the values a categorical
network can put probability on; the bin *edges* are used by HL-Gauss to
integrate a Gaussian over each bin.
"""
import jax
import jax.numpy as jnp


def make_support(v_min, v_max, num_bins):
    """Return (edges, centers, bin_width) of a uniform histogram support."""
    edges = jnp.linspace(v_min, v_max, num_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    width = (v_max - v_min) / num_bins
    return edges, centers, width


def expected_value(logits, centers):
    """Scalar value of a categorical prediction: E[Z] = sum_i p_i * c_i."""
    return jnp.sum(jax.nn.softmax(logits, axis=-1) * centers, axis=-1)


def cross_entropy(logits, target_probs):
    """-sum_i q_i log p_i, per row."""
    return -jnp.sum(target_probs * jax.nn.log_softmax(logits, axis=-1), axis=-1)


def hl_gauss_probs(y, edges, sigma):
    """HL-Gauss target: the probability mass a N(y, sigma^2) puts in each bin.

    p_i = [Phi((e_{i+1} - y)/sigma) - Phi((e_i - y)/sigma)] / Z
    where Z is the mass inside [v_min, v_max] (so the target sums to 1).
    Using erf instead of Phi: the factor 1/2 cancels in the ratio.
    y: (B,) scalar targets -> (B, num_bins) probabilities.
    """
    y = jnp.clip(y, edges[0], edges[-1])
    cdf = jax.scipy.special.erf((edges[None, :] - y[:, None]) / (jnp.sqrt(2.0) * sigma))
    mass = cdf[:, 1:] - cdf[:, :-1]
    z = cdf[:, -1:] - cdf[:, :1]
    return mass / z


def two_hot_probs(y, centers, width):
    """Two-Hot target: split mass between the two centers around y.

    Weight on center c_i is max(0, 1 - |y - c_i| / width), which is the
    linear interpolation weight; its mean is exactly y (inside the range).
    """
    y = jnp.clip(y, centers[0], centers[-1])
    return jnp.clip(1.0 - jnp.abs(y[:, None] - centers[None, :]) / width, 0.0, 1.0)


def c51_project(next_probs, rewards, discounts, centers, width):
    """C51 / categorical distributional target (Bellemare et al., 2017).

    Each atom c_j of the next-state distribution is moved to r + gamma * c_j,
    clipped to the support, and its probability is split between the two
    nearest atoms (same linear interpolation as Two-Hot).
    next_probs: (B, K), rewards/discounts: (B,) -> (B, K).
    """
    tz = rewards[:, None] + discounts[:, None] * centers[None, :]
    tz = jnp.clip(tz, centers[0], centers[-1])
    w = jnp.clip(1.0 - jnp.abs(tz[:, :, None] - centers[None, None, :]) / width, 0.0, 1.0)
    return jnp.einsum("bi,bij->bj", next_probs, w)
