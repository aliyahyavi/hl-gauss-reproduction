"""Sanity checks for the target constructions. Run: python tests/test_losses.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from hlgauss.losses import (c51_project, expected_value, hl_gauss_probs,  # noqa: E402
                            make_support, two_hot_probs)

edges, centers, width = make_support(-10.0, 100.0, 51)
y = jnp.array([-10.0, 0.0, 3.2, 47.77, 99.0, 150.0])  # last one is out of range


def test_hl_gauss():
    p = hl_gauss_probs(y, edges, 0.75 * width)
    assert np.allclose(p.sum(-1), 1.0, atol=1e-5)
    assert (p >= 0).all()
    mean = (p * centers).sum(-1)
    # inside the range (away from the edges) the mean matches the target closely
    assert np.allclose(mean[1:4], y[1:4], atol=0.05 * width), mean
    # ~6 bins carry almost all the mass for sigma/zeta = 0.75 (paper, Sec. 3)
    assert (np.sort(np.asarray(p[2]))[::-1][:6].sum()) > 0.98


def test_two_hot():
    p = two_hot_probs(y, centers, width)
    assert np.allclose(p.sum(-1), 1.0, atol=1e-5)
    assert ((p > 0).sum(-1) <= 2).all()
    inside = (y >= centers[0]) & (y <= centers[-1])
    assert np.allclose((p * centers).sum(-1)[inside], y[inside], atol=1e-4)


def test_c51():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(51), size=4)
    r = jnp.array([0.0, 1.0, 1.0, 5.0])
    d = jnp.array([0.99, 0.99, 0.0, 0.5])
    t = c51_project(jnp.asarray(probs), r, d, centers, width)
    assert np.allclose(t.sum(-1), 1.0, atol=1e-5)
    # projection preserves the mean when nothing is clipped at the support edges
    want = r + d * (probs * np.asarray(centers)).sum(-1)
    got = (t * centers).sum(-1)
    assert np.allclose(got, want, atol=1e-3), (got, want)


def test_expected_value():
    logits = jnp.zeros((2, 51))
    assert np.allclose(expected_value(logits, centers), centers.mean(), atol=1e-4)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
