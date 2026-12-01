"""The MinAtar Q-network (Young & Tian, 2019): one conv layer + one hidden layer."""
import flax.linen as nn
import jax.numpy as jnp


class QNetwork(nn.Module):
    num_actions: int
    num_bins: int = 0  # 0 -> one scalar per action (regression head)

    @nn.compact
    def __call__(self, x):
        x = x.astype(jnp.float32)
        x = nn.relu(nn.Conv(16, kernel_size=(3, 3), strides=1, padding="VALID")(x))
        x = x.reshape((x.shape[0], -1))
        x = nn.relu(nn.Dense(128)(x))
        if self.num_bins == 0:
            return nn.Dense(self.num_actions)(x)  # (B, A)
        logits = nn.Dense(self.num_actions * self.num_bins)(x)
        return logits.reshape((x.shape[0], self.num_actions, self.num_bins))  # (B, A, K)
