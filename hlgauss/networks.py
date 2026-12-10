"""The MinAtar Q-network (Young & Tian, 2019), split into a torso and a head.

Default (width_mult=1, depth=1): Conv(16, 3x3) -> Dense(128) -> head, the
standard MinAtar DQN network. For the scaling experiment (paper Fig. 5/6)
`width_mult` multiplies the number of conv channels and hidden units and
`depth` adds hidden Dense layers.

The torso and head are separate submodules so that the linear-probe
experiment (paper Fig. 16) can freeze a trained torso and train a new head.
"""
import flax.linen as nn
import jax.numpy as jnp


class Torso(nn.Module):
    width_mult: int = 1
    depth: int = 1

    @nn.compact
    def __call__(self, x):
        x = x.astype(jnp.float32)
        x = nn.relu(nn.Conv(16 * self.width_mult, kernel_size=(3, 3), strides=1, padding="VALID")(x))
        x = x.reshape((x.shape[0], -1))
        for _ in range(self.depth):
            x = nn.relu(nn.Dense(128 * self.width_mult)(x))
        return x  # penultimate features


class QNetwork(nn.Module):
    num_actions: int
    num_bins: int = 0  # 0 -> one scalar per action (regression head)
    width_mult: int = 1
    depth: int = 1

    def setup(self):
        self.torso = Torso(self.width_mult, self.depth)
        out = self.num_actions * max(self.num_bins, 1)
        self.head = nn.Dense(out)

    def features(self, x):
        return self.torso(x)

    def __call__(self, x):
        out = self.head(self.torso(x))
        if self.num_bins == 0:
            return out  # (B, A)
        return out.reshape((x.shape[0], self.num_actions, self.num_bins))  # (B, A, K)
