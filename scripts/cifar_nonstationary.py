"""Paper Fig. 17: regression vs classification under non-stationary targets.

Setup (paper Sec. 5.2.3 / App. B.4):
  input   CIFAR-10 training images (32x32x3)
  target  y_i = sin(1e5 * f_theta-(x_i)) + b, with f_theta- a *randomly
          initialised* network of the learner's conv architecture
  non-stationarity: b steps through 0, 8, 16, 24, 32; at every step new
          target weights theta- are drawn, and the learner trains 5000
          gradient steps on each (25k steps in total)
  learner same conv architecture, Adam lr 1e-3, batch 512
  losses  L2 regression, Two-Hot, HL-Gauss; support [-40, 40], 101 bins
  metric  MSE of the prediction during training

The paper uses 30 seeds; default here is 10 (all trained in parallel).

  python scripts/cifar_nonstationary.py --out results/cifar --seeds 10
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import flax.linen as nn  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

from hlgauss.losses import (cross_entropy, expected_value, hl_gauss_probs,  # noqa: E402
                            make_support, two_hot_probs)

BIASES = (0.0, 8.0, 16.0, 24.0, 32.0)


def load_cifar10():
    """Training images as uint8 (50000, 32, 32, 3). Needs internet once."""
    try:
        import tensorflow as tf  # available on Colab and Kaggle
        tf.config.set_visible_devices([], "GPU")  # keep TensorFlow off the GPU (JAX uses it)
        (x, _), _ = tf.keras.datasets.cifar10.load_data()
        return x.astype(np.uint8)
    except Exception as e:  # pragma: no cover
        print("keras download failed, trying torchvision:", e)
        import torchvision
        ds = torchvision.datasets.CIFAR10(root="/tmp/cifar", train=True, download=True)
        return np.asarray(ds.data, dtype=np.uint8)


class ConvNet(nn.Module):
    """The paper does not give the layers; we use a small 3-conv network."""
    out_dim: int

    @nn.compact
    def __call__(self, x):
        x = x.astype(jnp.float32) / 255.0
        x = nn.relu(nn.Conv(32, (3, 3))(x))
        x = nn.relu(nn.Conv(64, (3, 3), strides=2)(x))
        x = nn.relu(nn.Conv(64, (3, 3), strides=2)(x))
        x = x.reshape((x.shape[0], -1))
        x = nn.relu(nn.Dense(256)(x))
        return nn.Dense(self.out_dim)(x)


def make_targets(images, key, num_seeds, chunk=5000, offset=0):
    """y[s, phase, i] for every seed s, phase (bias b) and image i."""
    target_net = ConvNet(1)
    ys = np.zeros((num_seeds, len(BIASES), images.shape[0]), np.float32)
    apply = jax.jit(target_net.apply)
    for s in range(num_seeds):
        for p, b in enumerate(BIASES):
            k = jax.random.fold_in(jax.random.fold_in(key, s + offset), p)
            params = target_net.init(k, images[:1])
            out = np.concatenate([np.asarray(apply(params, images[i:i + chunk]))[:, 0]
                                  for i in range(0, images.shape[0], chunk)])
            ys[s, p] = np.sin(1e5 * out.astype(np.float64)).astype(np.float32) + b
    return ys


def train(loss_name, images, ys, steps_per_phase, batch, lr, key, bins=101, v=40.0, sigma_ratio=0.75, offset=0):
    num_seeds = ys.shape[0]
    edges, centers, width = make_support(-v, v, bins)
    sigma = sigma_ratio * width
    net = ConvNet(1 if loss_name == "l2" else bins)
    tx = optax.adam(lr)
    images = jnp.asarray(images)
    ys = jnp.asarray(ys)
    n = images.shape[0]

    def predict(params, x):
        out = net.apply(params, x)
        return out[:, 0] if loss_name == "l2" else expected_value(out, centers)

    def loss_fn(params, x, y):
        out = net.apply(params, x)
        if loss_name == "l2":
            return jnp.mean((out[:, 0] - y) ** 2)
        if loss_name == "hl_gauss":
            return jnp.mean(cross_entropy(out, hl_gauss_probs(y, edges, sigma)))
        return jnp.mean(cross_entropy(out, two_hot_probs(y, centers, width)))

    @jax.jit
    def run(keys, ys, images):
        # images are an argument (not a closure constant) to keep compilation fast
        def init(k, y_seed):
            params = net.init(k, images[:1])
            return (params, tx.init(params), k, y_seed)

        def step(carry, phase):
            params, opt, k, y_seed = carry
            k, kb = jax.random.split(k)
            idx = jax.random.randint(kb, (batch,), 0, n)
            x, y = images[idx], y_seed[phase, idx]
            grads = jax.grad(loss_fn)(params, x, y)
            upd, opt = tx.update(grads, opt, params)
            params = optax.apply_updates(params, upd)
            mse = jnp.mean((predict(params, x) - y) ** 2)  # batch MSE after the step
            return (params, opt, k, y_seed), mse

        phases = jnp.repeat(jnp.arange(len(BIASES)), steps_per_phase)
        carry = jax.vmap(init)(keys, ys)
        _, mse = jax.vmap(lambda c: jax.lax.scan(step, c, phases))(carry)
        return mse  # (seeds, total_steps)

    if offset == 0:  # the original runs (keeps their random streams)
        keys = jax.random.split(key, num_seeds)
    else:            # extra seeds: independent keys
        keys = jax.vmap(lambda i: jax.random.fold_in(key, i))(jnp.arange(offset, offset + num_seeds))
    return np.asarray(run(keys, ys, images))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/cifar")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--steps-per-phase", type=int, default=5000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--losses", nargs="+", default=["l2", "two_hot", "hl_gauss"])
    p.add_argument("--seed-offset", type=int, default=0, help="first seed index (to add seeds to a finished run)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    images = load_cifar10()
    print("CIFAR-10:", images.shape)
    key = jax.random.PRNGKey(0)
    t0 = time.time()
    ys = make_targets(images, jax.random.fold_in(key, 1), a.seeds, offset=a.seed_offset)
    print(f"targets ready ({time.time()-t0:.0f}s); per-phase mean:", ys.mean(axis=(0, 2)).round(2))
    for loss_name in a.losses:
        suffix = f"_s{a.seed_offset}" if a.seed_offset else ""
        path = os.path.join(a.out, f"cifar__{loss_name}{suffix}.npz")
        if os.path.exists(path):
            print("skip (exists)", path)
            continue
        t0 = time.time()
        mse = train(loss_name, images, ys, a.steps_per_phase, a.batch, a.lr, jax.random.fold_in(key, 2),
                    offset=a.seed_offset)
        np.savez(path, mse=mse, steps_per_phase=a.steps_per_phase, biases=np.asarray(BIASES),
                 wall_clock_s=np.asarray(time.time() - t0),
                 config=np.asarray(json.dumps(dict(loss=loss_name, **vars(a)))))
        last = [float(mse[:, (i + 1) * a.steps_per_phase - 500:(i + 1) * a.steps_per_phase].mean())
                for i in range(len(BIASES))]
        print(f"{loss_name:9s} final MSE per phase: {np.round(last, 3)} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
