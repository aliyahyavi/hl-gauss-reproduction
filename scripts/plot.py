"""Make every figure and table of the report from the saved runs.

  python scripts/plot.py --results results --figures figures

Score of a run = mean training return over the last 10% of training,
computed per seed; we report mean +- std over seeds.
Figures whose runs are missing are skipped with a message.
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GAMES = ["breakout", "asterix", "freeway", "space_invaders"]
TITLES = {"breakout": "Breakout", "asterix": "Asterix", "freeway": "Freeway",
          "space_invaders": "Space Invaders"}
COLORS = {"mse": "#7f7f7f", "hl_gauss": "#d62728", "two_hot": "#1f77b4", "c51": "#2ca02c",
          "mse_softmax": "#9467bd", "mse_lr2.5e-4": "#8c564b"}
LABELS = {"mse": "MSE (regression)", "hl_gauss": "HL-Gauss", "two_hot": "Two-Hot",
          "c51": "C51", "mse_softmax": "MSE + softmax head", "mse_lr2.5e-4": "MSE, lr 2.5e-4"}


def load_all(results_dir):
    runs = {}
    for f in glob.glob(os.path.join(results_dir, "*", "*.npz")):
        suite = os.path.basename(os.path.dirname(f))
        game, tag = os.path.basename(f)[:-4].split("__")
        d = dict(np.load(f))
        d["config"] = json.loads(str(d["config"]))
        runs[(suite, game, tag)] = d
    return runs


def score(run, last_frac=0.1):
    ret = run["ret"]
    k = max(1, int(round(ret.shape[1] * last_frac)))
    return np.nanmean(ret[:, -k:], axis=1)  # (seeds,)


def smooth(x, w=3):
    if x.shape[-1] < w:
        return x
    kernel = np.ones(w) / w
    pad = np.pad(x, [(0, 0), (w - 1, 0)], mode="edge")
    return np.stack([np.convolve(r, kernel, mode="valid") for r in pad])


def curve(ax, run, color, label, ls="-"):
    x = run["frames"] / 1e6
    y = smooth(run["ret"])
    m, s = np.nanmean(y, 0), np.nanstd(y, 0)
    ax.plot(x, m, color=color, label=label, ls=ls, lw=1.8)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.15)


def get(runs, game, tag, suites):
    for s in suites:
        if (s, game, tag) in runs:
            return runs[(s, game, tag)]
    return None


def fig_curves(runs, tags, suites, path, title):
    games = [g for g in GAMES if any(get(runs, g, t, suites) is not None for t in tags)]
    if not games:
        print("skip", path)
        return
    fig, axes = plt.subplots(1, len(games), figsize=(4.2 * len(games), 3.4), squeeze=False)
    for ax, g in zip(axes[0], games):
        for t in tags:
            r = get(runs, g, t, suites)
            if r is not None:
                curve(ax, r, COLORS.get(t, None), LABELS.get(t, t),
                      ls="--" if t == "mse_lr2.5e-4" else "-")
        ax.set_title(TITLES[g])
        ax.set_xlabel("frames (millions)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("episode return")
    axes[0][-1].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def fig_aggregate(runs, path):
    """Paper Fig. 4 analogue: score of each method relative to MSE, averaged over games."""
    tags = ["mse", "hl_gauss", "two_hot", "c51"]
    games = [g for g in GAMES if all(("main", g, t) in runs for t in tags)]
    if not games:
        print("skip", path)
        return
    rel = {t: [] for t in tags}
    for g in games:
        base = np.mean(score(runs[("main", g, "mse")]))
        for t in tags:
            rel[t].append(score(runs[("main", g, t)]) / max(base, 1e-8))
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for i, t in enumerate(tags):
        per_seed = np.mean(np.stack(rel[t]), axis=0)  # average over games, per seed
        ax.bar(i, per_seed.mean(), yerr=per_seed.std(), color=COLORS[t], capsize=4)
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    ax.set_xticks(range(len(tags)), [LABELS[t] for t in tags], rotation=15)
    ax.set_ylabel("score / MSE score\n(mean over games)")
    ax.set_title(f"MinAtar, {len(games)} games")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def fig_sigma(runs, path):
    games = sorted({g for (s, g, t) in runs if s == "sigma"})
    if not games:
        print("skip", path)
        return
    fig, axes = plt.subplots(1, len(games), figsize=(4.6 * len(games), 3.4), squeeze=False)
    cmap = {21: "#1b9e77", 51: "#d95f02", 101: "#7570b3"}
    for ax, g in zip(axes[0], games):
        for bins, c in cmap.items():
            pts = []
            for (s, gg, t), r in runs.items():
                cfg = r["config"]
                if s == "sigma" and gg == g and cfg["loss"] == "hl_gauss" and cfg["num_bins"] == bins:
                    sc = score(r)
                    pts.append((cfg["sigma_ratio"], sc.mean(), sc.std()))
            if pts:
                pts.sort()
                x, m, sd = map(np.array, zip(*pts))
                ax.errorbar(x, m, yerr=sd, color=c, marker="o", capsize=3, label=f"HL-Gauss, {bins} bins")
            th = runs.get(("sigma", g, f"two_hot_b{bins}"))
            if th is not None:
                ax.axhline(score(th).mean(), color=c, ls="--", lw=1, label=f"Two-Hot, {bins} bins")
        ax.set_xscale("log")
        ax.set_xticks([0.25, 0.5, 0.75, 1.25, 2.0], ["0.25", "0.5", "0.75", "1.25", "2"])
        ax.minorticks_off()
        ax.set_xlabel(r"$\sigma / \zeta$ (Gaussian width / bin width)")
        ax.set_title(TITLES[g])
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("final return")
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def fig_sticky(runs, path):
    games, on, off = [], [], []
    for g in GAMES:
        need = [("main", g, "mse"), ("main", g, "hl_gauss"),
                ("sticky_off", g, "mse_sticky0"), ("sticky_off", g, "hl_gauss_sticky0")]
        if all(k in runs for k in need):
            games.append(g)
            on.append(score(runs[need[1]]) / max(score(runs[need[0]]).mean(), 1e-8))
            off.append(score(runs[need[3]]) / max(score(runs[need[2]]).mean(), 1e-8))
    if not games:
        print("skip", path)
        return
    fig, ax = plt.subplots(figsize=(1.6 * len(games) + 2, 3.4))
    x = np.arange(len(games))
    ax.bar(x - 0.2, [o.mean() for o in off], 0.4, yerr=[o.std() for o in off], capsize=3,
           label="deterministic (sticky 0)", color="#9ecae1")
    ax.bar(x + 0.2, [o.mean() for o in on], 0.4, yerr=[o.std() for o in on], capsize=3,
           label="stochastic (sticky 0.25)", color="#08519c")
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    ax.set_xticks(x, [TITLES[g] for g in games])
    ax.set_ylabel("HL-Gauss score / MSE score")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def fig_noise(runs, path):
    games = [g for g in GAMES if any(s == "noise" and gg == g for (s, gg, t) in runs)]
    if not games:
        print("skip", path)
        return
    fig, axes = plt.subplots(1, len(games), figsize=(4.2 * len(games), 3.4), squeeze=False)
    for ax, g in zip(axes[0], games):
        for loss in ("mse", "hl_gauss"):
            pts = []
            if ("main", g, loss) in runs:
                pts.append((0.0, score(runs[("main", g, loss)])))
            for s in (0.1, 0.3, 1.0):
                r = runs.get(("noise", g, f"{loss}_noise{s}"))
                if r is not None:
                    pts.append((s, score(r)))
            if pts:
                x = np.array([p[0] for p in pts])
                ax.errorbar(x, [p[1].mean() for p in pts], yerr=[p[1].std() for p in pts],
                            marker="o", capsize=3, color=COLORS[loss], label=LABELS[loss])
        ax.set_xlabel("reward noise std")
        ax.set_title(TITLES[g])
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("final return")
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def table(runs, path):
    tags = [("main", "mse"), ("control", "mse_lr2.5e-4"), ("softmax", "mse_softmax"),
            ("main", "hl_gauss"), ("main", "two_hot"), ("main", "c51")]
    lines = ["| game | " + " | ".join(LABELS[t] for _, t in tags) + " |",
             "|---" * (len(tags) + 1) + "|"]
    for g in GAMES:
        cells = []
        for s, t in tags:
            r = runs.get((s, g, t))
            if r is None:
                cells.append("–")
            else:
                sc = score(r)
                cells.append(f"{sc.mean():.1f} ± {sc.std():.1f} (n={len(sc)})")
        lines.append(f"| {TITLES[g]} | " + " | ".join(cells) + " |")
    compute = sum(float(r["wall_clock_s"]) for r in runs.values()) / 3600
    lines += ["", f"Total wall-clock of all saved runs: {compute:.2f} h"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", path)
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--figures", default="figures")
    a = p.parse_args()
    os.makedirs(a.figures, exist_ok=True)
    runs = load_all(a.results)
    print(f"loaded {len(runs)} runs")
    F = lambda n: os.path.join(a.figures, n)  # noqa: E731
    fig_curves(runs, ["mse", "hl_gauss", "two_hot", "c51"], ["main"], F("fig4_curves.png"),
               "Claim 1: classification losses vs MSE (online, sticky actions 0.25)")
    fig_aggregate(runs, F("fig4_aggregate.png"))
    fig_curves(runs, ["mse", "mse_lr2.5e-4", "mse_softmax", "hl_gauss"], ["main", "control", "softmax"],
               F("fig11_softmax.png"), "Claim 2: is the softmax head enough without cross-entropy?")
    fig_sigma(runs, F("fig13_sigma.png"))
    fig_sticky(runs, F("fig15_sticky.png"))
    fig_noise(runs, F("ext_reward_noise.png"))
    table(runs, F("results_table.md"))


if __name__ == "__main__":
    main()
