"""Teaching figures for Section 2 of the report (no training involved).

  python scripts/method_figures.py --figures figures

m1_heads.png        regression head vs classification head
m2_targets.png      worked example: Two-Hot, HL-Gauss and C51 targets for y = 3.2
m3_gradients.png    gradient size vs prediction error: MSE grows, cross-entropy is bounded
m4_sigma.png        the sigma knob: target shape and read-out bias near the support edge
m5_start.png        a fresh softmax head predicts the middle of the support
m6_outlier.png      one outlier in a batch of 32: how much it turns the batch gradient (shared weights)
m7_toy_adam.png     toy run with Adam: estimating a noisy value with outliers, MSE vs HL-Gauss
"""
import argparse
import os
from math import erf, sqrt

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

RED, BLUE, GREEN, GREY = "#d62728", "#1f77b4", "#2ca02c", "#7f7f7f"


# ---- the same target constructions as hlgauss/losses.py, in plain numpy ----
def support(v_min, v_max, k):
    edges = np.linspace(v_min, v_max, k + 1)
    return edges, (edges[:-1] + edges[1:]) / 2, (v_max - v_min) / k


def hl_gauss(y, edges, sigma):
    y = np.clip(y, edges[0], edges[-1])
    cdf = np.array([erf((e - y) / (sqrt(2) * sigma)) for e in edges])
    return (cdf[1:] - cdf[:-1]) / (cdf[-1] - cdf[0])


def two_hot(y, centers, width):
    y = np.clip(y, centers[0], centers[-1])
    return np.clip(1 - np.abs(y - centers) / width, 0, 1)


def c51(next_probs, r, gamma, centers, width):
    tz = np.clip(r + gamma * centers, centers[0], centers[-1])
    w = np.clip(1 - np.abs(tz[:, None] - centers[None, :]) / width, 0, 1)
    return next_probs @ w


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


# --------------------------------------------------------------------------- m1
def box(ax, x, y, w, h, text, fc, fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec="k", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, lw=1.2))


def fig_heads(path):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.set_xlim(0, 10), ax.set_ylim(0, 5), ax.axis("off")
    for row, y0 in (("reg", 3.0), ("cls", 0.4)):
        box(ax, 0.1, y0, 1.3, 1.2, "state $s$\n(10x10 grid)", "#eeeeee")
        arrow(ax, 1.4, y0 + 0.6, 1.9, y0 + 0.6)
        box(ax, 1.9, y0, 1.6, 1.2, "shared\nnetwork\n(conv + dense)", "#e8e8f4")
        arrow(ax, 3.5, y0 + 0.6, 4.0, y0 + 0.6)
    # regression head
    box(ax, 4.0, 3.0, 1.5, 1.2, "1 number\nper action\n$Q(s,a)$", "#f2f2f2")
    arrow(ax, 5.5, 3.6, 6.1, 3.6)
    box(ax, 6.1, 3.0, 3.7, 1.2, r"loss $=(Q(s,a)-y)^2$" "\n" r"gradient $\propto (Q-y)$: grows with the error", "#fbe3e3", 9)
    ax.text(0.1, 4.45, "Regression (standard DQN)", fontsize=11, weight="bold")
    # classification head
    box(ax, 4.0, 0.4, 1.5, 1.2, "$K$ logits\nper action", "#f2f2f2")
    arrow(ax, 5.5, 1.0, 6.1, 1.0)
    ins = ax.inset_axes([6.15, 0.45, 1.4, 1.1], transform=ax.transData)
    p = softmax(-0.5 * ((np.arange(11) - 4.2) / 1.4) ** 2 * 3)
    ins.bar(np.arange(11), p, color=RED, width=0.8)
    ins.set_xticks([]), ins.set_yticks([])
    ins.set_title("softmax: $p_1..p_K$", fontsize=8, pad=2)
    arrow(ax, 7.6, 1.0, 8.0, 1.0)
    box(ax, 8.0, 0.4, 1.8, 1.2, r"$Q=\sum_i p_i\,c_i$" "\n(mean of the\nhistogram)", "#f2f2f2", 9)
    ax.text(0.1, 1.85, "Classification (HL-Gauss, Two-Hot, C51)", fontsize=11, weight="bold")
    ax.text(6.1, 0.05, r"loss $=-\sum_i q_i \log p_i$ (cross-entropy to a target histogram $q$)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- m2
def fig_targets(path):
    edges, centers, width = support(0.0, 10.0, 10)  # 10 bins of width 1: centers 0.5 ... 9.5
    y = 3.2
    th = two_hot(y, centers, width)
    hl = hl_gauss(y, edges, 0.75 * width)
    # C51: next-state distribution over the same atoms, reward 1, gamma 0.9
    nxt = np.zeros(10)
    nxt[[1, 2, 3]] = [0.3, 0.45, 0.25]  # mean 2.45, so r + gamma * mean = 3.2
    cd = c51(nxt, 1.0, 0.9, centers, width)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    for ax, p, title, c in [(axes[0], th, "Two-Hot", BLUE), (axes[1], hl, r"HL-Gauss ($\sigma=0.75$ bin)", RED),
                            (axes[2], cd, "C51 (projected next-state histogram)", GREEN)]:
        ax.bar(centers, p, width=0.85, color=c)
        for x, v in zip(centers, p):
            if v > 0.005:
                ax.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
        m = float((p * centers).sum())
        ax.axvline(m, color="k", ls="--", lw=1)
        ax.text(m + 0.15, 0.83, f"mean = {m:.2f}", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(centers, [f"{c:.1f}" for c in centers], fontsize=7)
        ax.set_xlabel("bin centre $c_i$")
    axes[0].axvline(y, color=GREY, lw=3, alpha=0.4)
    axes[1].axvline(y, color=GREY, lw=3, alpha=0.4)
    axes[0].set_ylabel("target probability $q_i$")
    axes[0].set_ylim(0, 0.95)
    axes[2].bar(centers, nxt, width=0.85, fill=False, edgecolor="k", ls="--", lw=1,
                label="next-state histogram\n(before $r + \\gamma\\,c$, $r=1, \\gamma=0.9$)")
    axes[2].legend(fontsize=7, loc="center right")
    fig.suptitle("The same scalar target $y = 3.2$ (grey line) turned into a histogram, 10 bins on [0, 10]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return th, hl, cd


# --------------------------------------------------------------------------- m3
def fig_gradients(path):
    edges, centers, width = support(-10, 30, 51)
    y = 0.0
    errs = np.linspace(-9, 29, 400)
    g_mse, g_ce = [], []
    for e in errs:
        # a network that confidently predicts value y + e: logits = log of an HL-Gauss histogram there
        p = hl_gauss(y + e, edges, 0.75 * width)
        q = hl_gauss(y, edges, 0.75 * width)
        g_mse.append(abs(2 * e))                       # d/dQ (Q - y)^2
        g_ce.append(np.linalg.norm(p - q))             # d/dlogits of cross-entropy = p - q
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(errs, g_mse, color=GREY, lw=2)
    ax[0].set_title("MSE: gradient on the output", fontsize=10)
    ax[0].set_xlabel("prediction error $Q - y$")
    ax[0].set_ylabel(r"$|\partial L / \partial Q| = 2|Q-y|$")
    ax[1].plot(errs, g_ce, color=RED, lw=2)
    ax[1].axhline(np.sqrt(2), color="k", ls=":", lw=1)
    ax[1].text(10, np.sqrt(2) - 0.12, r"upper bound $\sqrt{2}$", fontsize=8)
    ax[1].set_title("Cross-entropy (HL-Gauss): gradient on the logits", fontsize=10)
    ax[1].set_xlabel("prediction error $Q - y$")
    ax[1].set_ylabel(r"$\|\partial L / \partial z\| = \|p - q\|$")
    ax[1].set_ylim(0, 1.6)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- m4
def fig_sigma(path):
    edges, centers, width = support(-10, 30, 51)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for r, c in [(0.25, "#9ecae1"), (0.75, RED), (2.0, "#08519c")]:
        p = hl_gauss(5.0, edges, r * width)
        ax[0].plot(centers, p, marker="o", ms=3, color=c, label=fr"$\sigma/\zeta={r}$")
        ys = np.linspace(-10, 30, 401)
        bias = [float((hl_gauss(v, edges, r * width) * centers).sum()) - v for v in ys]
        ax[1].plot(ys, bias, color=c, label=fr"$\sigma/\zeta={r}$")
    ax[0].set_xlim(-1, 11)
    ax[0].set_title("Target for $y=5$ with three widths (bin width $\\zeta=0.78$)", fontsize=10)
    ax[0].set_xlabel("bin centre")
    ax[0].set_ylabel("target probability")
    ax[0].legend(fontsize=8)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_title("Read-out error of the target itself: mean$(q) - y$", fontsize=10)
    ax[1].set_xlabel("target $y$ (support $[-10, 30]$)")
    ax[1].set_ylabel("bias")
    ax[1].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- m5
def fig_start(path):
    ranges = [(-10, 10), (-10, 30), (-10, 100), (-10, 300)]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.axvspan(2, 13, color="#ffd92f", alpha=0.6, zorder=0)
    ax.text(160, 1.5, "yellow: learned Q on MinAtar\n(about 2 to 13)", fontsize=8, va="center")
    for i, (lo, hi) in enumerate(ranges):
        mid = (lo + hi) / 2
        ax.plot([lo, hi], [i, i], color="#9ecae1", lw=8, solid_capstyle="butt")
        ax.scatter([mid], [i], color=RED, s=45, zorder=3)
        ax.text(mid, i + 0.3, f"starts at {mid:g}", ha="center", fontsize=8, color=RED)
    ax.set_yticks(range(len(ranges)), [f"support [{lo}, {hi}]" for lo, hi in ranges], fontsize=8)
    ax.set_ylim(-0.6, 3.8)
    ax.set_xlabel("value")
    ax.set_title("A freshly initialised softmax head predicts the middle of its support", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)



# --------------------------------------------------------------------------- m6
def fig_outlier(path, seed=0):
    """A linear model on 16 shared features, batch of 32 targets around 5, one target moved by Delta.
    With Adam the step size is normalised, so what matters is the *direction* of the batch gradient."""
    rng = np.random.default_rng(seed)
    edges, centers, width = support(-10, 30, 51)
    sig = 0.75 * width
    d, B = 16, 32
    X = np.c_[rng.normal(size=(B, d - 1)), np.ones(B)]
    y = 5 + rng.normal(0, 1, B)
    w = np.zeros(d)
    w[-1] = 5.0                                     # regression model predicts about 5
    W = np.zeros((51, d))
    W[:, -1] = np.log(hl_gauss(5.0, edges, sig) + 1e-6)  # classification model: histogram at 5

    def g_mse(t):
        return (2 * (X @ w - t))[:, None] * X

    def g_hl(t):
        P = np.stack([softmax(W @ x) for x in X])
        Q = np.stack([hl_gauss(v, edges, sig) for v in t])
        return np.einsum("bk,bd->bkd", P - Q, X)

    def cos(a, b):
        a, b = a.ravel(), b.ravel()
        return a @ b / np.linalg.norm(a) / np.linalg.norm(b)

    deltas = np.linspace(0, 25, 51)
    clean = np.r_[5.0, y[1:]]
    res = {"mse": ([], []), "hl": ([], [])}
    for D in deltas:
        t = np.r_[5.0 + D, y[1:]]
        for k, g in (("mse", g_mse), ("hl", g_hl)):
            G, G0 = g(t), g(clean)
            res[k][0].append(cos(G.sum(0), G0.sum(0)))
            res[k][1].append(np.linalg.norm(G[0]) / np.linalg.norm(G.sum(0)))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    for k, c, lab in (("mse", GREY, "MSE"), ("hl", RED, "HL-Gauss")):
        ax[0].plot(deltas, res[k][0], color=c, lw=2, label=lab)
        ax[1].plot(deltas, res[k][1], color=c, lw=2, label=lab)
    ax[0].set_title("Direction: cosine(batch gradient with / without the outlier)", fontsize=9)
    ax[1].set_title("Share: |gradient of the outlier| / |batch gradient|", fontsize=9)
    for a in ax:
        a.set_xlabel(r"outlier distance $\Delta$ = (outlier target) $-$ 5")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    ax[0].set_ylim(-0.2, 1.05)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return {k: (res[k][0][list(deltas).index(10.0)], res[k][1][list(deltas).index(10.0)]) for k in res}


# --------------------------------------------------------------------------- m7
def fig_toy_adam(path, seeds=5, steps=1500, lr=0.05, p_out=0.03, out=20.0):
    """Estimate one value from batches of 32 noisy targets N(5, 1); 3% of targets are outliers (+20).
    One parameter (MSE) or 51 logits (HL-Gauss, support [-10, 30]); both trained with Adam."""
    edges, centers, width = support(-10, 30, 51)
    sig = 0.75 * width

    def run(kind, seed):
        rng = np.random.default_rng(seed)
        th = np.zeros(1) if kind == "mse" else np.zeros(51)
        m, v = np.zeros_like(th), np.zeros_like(th)
        est = []
        for t in range(1, steps + 1):
            y = 5 + rng.normal(0, 1, 32)
            y[rng.random(32) < p_out] += out
            if kind == "mse":
                g, q = np.array([np.mean(2 * (th[0] - y))]), th[0]
            else:
                p = softmax(th)
                g = p - np.stack([hl_gauss(u, edges, sig) for u in y]).mean(0)
                q = float((p * centers).sum())
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            th = th - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            est.append(q)
        return np.array(est)

    E = {k: np.stack([run(k, s) for s in range(seeds)]) for k in ("mse", "hl")}
    fig, ax = plt.subplots(figsize=(7, 3.0))
    for k, c, lab in (("mse", GREY, "MSE (one parameter)"), ("hl", RED, "HL-Gauss (51 logits)")):
        for i, e in enumerate(E[k]):
            ax.plot(e, color=c, lw=0.8, alpha=0.7, label=lab if i == 0 else None)
    ax.axhline(5 + p_out * out, color="k", ls=":", lw=1, label=f"mean target ({5 + p_out * out:.1f})")
    ax.set_xlabel("Adam step")
    ax.set_ylabel("estimated value")
    ax.set_ylim(0, 11)
    ax.legend(fontsize=8)
    ax.set_title("Toy problem with Adam: both reach the mean with similar noise", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    tail = {k: (E[k][:, -500:].mean(), E[k][:, -500:].std(1).mean()) for k in E}
    return tail


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--figures", default="figures")
    a = p.parse_args()
    os.makedirs(a.figures, exist_ok=True)
    F = lambda n: os.path.join(a.figures, n)  # noqa: E731
    fig_heads(F("m1_heads.png"))
    th, hl, cd = fig_targets(F("m2_targets.png"))
    fig_gradients(F("m3_gradients.png"))
    fig_sigma(F("m4_sigma.png"))
    fig_start(F("m5_start.png"))
    print("outlier at Delta=10 (cosine, share):", fig_outlier(F("m6_outlier.png")))
    print("toy Adam (mean, within-run std of the last 500 steps):", fig_toy_adam(F("m7_toy_adam.png")))
    np.set_printoptions(precision=3, suppress=True)
    print("two-hot  ", th, "\nhl-gauss ", hl, "\nc51      ", cd)
    print("wrote m1-m5 to", a.figures)


if __name__ == "__main__":
    main()
