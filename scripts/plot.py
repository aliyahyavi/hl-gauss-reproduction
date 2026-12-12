"""Make every figure and table of the report from the saved runs.

  python scripts/plot.py --results results --figures figures

Score of a run = mean training return over the last 10% of training,
computed per seed; we report mean +- std over seeds.
Runs of suite `main_more` (seeds 3-4) are merged into `main`.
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
          "mse_softmax": "#9467bd", "mse_lr2.5e-4": "#8c564b", "l2": "#7f7f7f"}
LABELS = {"mse": "MSE (regression)", "hl_gauss": "HL-Gauss", "two_hot": "Two-Hot",
          "c51": "C51", "mse_softmax": "MSE + softmax head", "mse_lr2.5e-4": "MSE, lr 2.5e-4",
          "l2": "L2 regression"}
MAIN = ["mse", "hl_gauss", "two_hot", "c51"]
DIAG_KEYS = ("gnorm", "dead", "hist", "v0")


# ---------------------------------------------------------------- loading
def load_all(results_dir):
    runs, more = {}, {}
    for f in sorted(glob.glob(os.path.join(results_dir, "*", "*.npz"))):
        suite = os.path.basename(os.path.dirname(f))
        if suite == "cifar":
            continue
        game, tag = os.path.basename(f)[:-4].split("__")
        d = dict(np.load(f))
        d["config"] = json.loads(str(d["config"]))
        (more if suite.endswith("_more") else runs)[(suite.replace("_more", ""), game, tag)] = d
    for key, extra in more.items():  # merge extra seeds
        if key not in runs:
            runs[key] = extra
            continue
        base = runs[key]
        n = min(base["ret"].shape[1], extra["ret"].shape[1])
        for k in ("ret", "episodes", "loss", "q"):
            base[k] = np.concatenate([base[k][:, :n], extra[k][:, :n]])
        base["seeds"] = np.concatenate([base["seeds"], extra["seeds"]])
        base["wall_clock_s"] = np.asarray(float(base["wall_clock_s"]) + float(extra["wall_clock_s"]))
        for k in DIAG_KEYS:
            if k in extra and k not in base:
                base[k] = extra[k]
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


def band(ax, x, y, color, label, ls="-", w=3):
    y = smooth(y, w)
    m, s = np.nanmean(y, 0), np.nanstd(y, 0)
    ax.plot(x, m, color=color, label=label, ls=ls, lw=1.8)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.15)


def get(runs, game, tag, suites):
    for s in suites:
        if (s, game, tag) in runs:
            return runs[(s, game, tag)]
    return None


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def games_with(runs, pred):
    return [g for g in GAMES if any(pred(s, gg, t) and gg == g for (s, gg, t) in runs)]


# ---------------------------------------------------------------- claim 1 (Fig. 4)
def fig_curves(runs, tags, suites, path, title):
    games = [g for g in GAMES if any(get(runs, g, t, suites) is not None for t in tags)]
    if not games:
        return print("skip", path)
    fig, axes = plt.subplots(1, len(games), figsize=(4.2 * len(games), 3.4), squeeze=False)
    for ax, g in zip(axes[0], games):
        for t in tags:
            r = get(runs, g, t, suites)
            if r is not None:
                band(ax, r["frames"] / 1e6, r["ret"], COLORS.get(t), LABELS.get(t, t),
                     ls="--" if t == "mse_lr2.5e-4" else "-")
        ax.set_title(TITLES[g])
        ax.set_xlabel("frames (millions)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("episode return")
    axes[0][-1].legend(fontsize=8)
    fig.suptitle(title)
    save(fig, path)


def fig_aggregate(runs, path):
    games = [g for g in GAMES if all(("main", g, t) in runs for t in MAIN)]
    if not games:
        return print("skip", path)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for i, t in enumerate(MAIN):
        n = min(len(score(runs[("main", g, t)])) for g in games)
        rel = np.stack([score(runs[("main", g, t)])[:n] / max(np.mean(score(runs[("main", g, "mse")])), 1e-8)
                        for g in games])
        per_seed = rel.mean(0)
        ax.bar(i, per_seed.mean(), yerr=per_seed.std(), color=COLORS[t], capsize=4)
        ax.scatter(np.full(n, i), per_seed, color="k", s=8, zorder=3)
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    ax.set_xticks(range(len(MAIN)), [LABELS[t] for t in MAIN], rotation=15)
    ax.set_ylabel("score / MSE score\n(mean over games)")
    ax.set_title(f"MinAtar, {len(games)} games (dots: seeds)")
    save(fig, path)


def fig_v30(runs, path):
    """Claim 1 again, with the categorical losses on a support matched to MinAtar."""
    games = [g for g in GAMES if ("main_v30", g, "hl_gauss_v30") in runs]
    if not games:
        return print("skip", path)
    fig, ax = plt.subplots(figsize=(1.9 * len(games) + 2, 3.6))
    x = np.arange(len(games))
    w = 0.12
    variants = [("main", "mse", "MSE", "#7f7f7f", None)]
    for t in ("hl_gauss", "two_hot", "c51"):
        variants.append(("main", t, f"{LABELS[t]} [-10,100]", COLORS[t], "//"))
        variants.append(("main_v30", f"{t}_v30", f"{LABELS[t]} [-10,30]", COLORS[t], None))
    for i, (s, t, lab, c, hatch) in enumerate(variants):
        ms, ss = [], []
        for g in games:
            r = runs.get((s, g, t))
            sc = score(r) if r is not None else np.array([np.nan])
            ms.append(np.nanmean(sc)), ss.append(np.nanstd(sc))
        ax.bar(x + (i - len(variants) / 2 + 0.5) * w, ms, w, yerr=ss, color=c, hatch=hatch,
               alpha=0.55 if hatch else 1.0, capsize=2, label=lab)
    ax.set_xticks(x, [TITLES[g] for g in games])
    ax.set_ylabel("final return")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Claim 1 with the value range matched to MinAtar")
    save(fig, path)


# ---------------------------------------------------------------- claim 3 (Fig. 13)
def fig_sigma(runs, path):
    games = games_with(runs, lambda s, g, t: s == "sigma")
    if not games:
        return print("skip", path)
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
    save(fig, path)


# ---------------------------------------------------------------- claim 4 (Fig. 15)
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
        return print("skip", path)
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
    save(fig, path)


# ---------------------------------------------------------------- claim 5 (Fig. 5/6)
def fig_scaling(runs, path):
    games = games_with(runs, lambda s, g, t: s == "scaling")
    if not games:
        return print("skip", path)
    fig, axes = plt.subplots(2, len(games), figsize=(4.4 * len(games), 6.4), squeeze=False)
    for j, g in enumerate(games):
        for row, (key, values, xlabel) in enumerate([("w", (1, 2, 4, 8), "width multiplier"),
                                                     ("d", (1, 2, 4), "hidden layers")]):
            ax = axes[row][j]
            for loss in ("mse", "hl_gauss"):
                xs, ms, ss = [], [], []
                for v in values:
                    base = ("main", g, "mse") if loss == "mse" else ("main_v30", g, "hl_gauss_v30")
                    r = runs.get(base) if v == 1 else runs.get(("scaling", g, f"{loss}_{key}{v}"))
                    if r is not None:
                        sc = score(r)
                        xs.append(v), ms.append(sc.mean()), ss.append(sc.std())
                if xs:
                    ax.errorbar(xs, ms, yerr=ss, marker="o", capsize=3, color=COLORS[loss], label=LABELS[loss])
            ax.set_xscale("log", base=2)
            ax.set_xticks(values, [str(v) for v in values])
            ax.minorticks_off()
            ax.set_xlabel(xlabel)
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(TITLES[g])
            if j == 0:
                ax.set_ylabel("final return")
    axes[0][-1].legend(fontsize=8)
    save(fig, path)


# ---------------------------------------------------------------- claim 6 (Fig. 16)
def fig_probe(runs, path):
    games = games_with(runs, lambda s, g, t: s == "probe" and t.startswith("probe_"))
    if not games:
        return print("skip", path)
    fig, axes = plt.subplots(1, len(games), figsize=(4.4 * len(games), 3.4), squeeze=False)
    for ax, g in zip(axes[0], games):
        for i, l in enumerate(MAIN):
            r = runs.get(("probe", g, f"probe_{l}"))
            if r is None:
                continue
            sc = score(r)
            ax.bar(i, sc.mean(), yerr=sc.std(), color=COLORS[l], capsize=4)
            ax.scatter(np.full(len(sc), i), sc, color="k", s=8, zorder=3)
        ax.set_xticks(range(len(MAIN)), [LABELS[l] for l in MAIN], rotation=20, fontsize=8)
        ax.set_title(TITLES[g])
        ax.grid(alpha=0.3, axis="y")
    axes[0][0].set_ylabel("return of a linear policy\non the frozen features")
    fig.suptitle("Claim 6: representation quality (linear probe), higher is better")
    save(fig, path)


# ---------------------------------------------------------------- claim 7 (Fig. 17)
def fig_cifar(results_dir, path):
    files = {os.path.basename(f)[7:-4]: dict(np.load(f)) for f in
             glob.glob(os.path.join(results_dir, "cifar", "cifar__*.npz"))}
    if not files:
        return print("skip", path)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    k = int(next(iter(files.values()))["steps_per_phase"])
    for name in ("l2", "two_hot", "hl_gauss"):
        if name not in files:
            continue
        mse = files[name]["mse"]
        w = 100  # moving average inside each phase, so spikes at a switch are not smeared
        for i in range(mse.shape[1] // k):
            seg = mse[:, i * k:(i + 1) * k]
            sm = np.stack([np.convolve(r, np.ones(w) / w, mode="valid") for r in seg])
            x = np.arange(sm.shape[1]) + i * k + w - 1
            m, s = sm.mean(0), sm.std(0)
            ax.plot(x, m, color=COLORS[name], label=f"{LABELS[name]} (n={mse.shape[0]})" if i == 0 else None)
            ax.fill_between(x, np.maximum(m - s, 1e-4), m + s, color=COLORS[name], alpha=0.15)
    d = next(iter(files.values()))
    for i, b in enumerate(d["biases"]):
        ax.axvline(i * k, color="k", lw=0.5, ls=":")
        ax.text(i * k + k * 0.03, 0.97, f"b={b:g}", transform=ax.get_xaxis_transform(), fontsize=8, va="top")
    ax.set_yscale("log")
    ax.set_ylim(3e-3, 3e2)
    ax.set_xlabel("gradient step")
    ax.set_ylabel("MSE (batch, smoothed)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    ax.set_title("Claim 7: training on a moving target (CIFAR-10)")
    save(fig, path)


# ---------------------------------------------------------------- extensions
def fig_noise(runs, path):
    games = games_with(runs, lambda s, g, t: s == "noise")
    if not games:
        return print("skip", path)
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
                ax.errorbar([p[0] for p in pts], [p[1].mean() for p in pts], yerr=[p[1].std() for p in pts],
                            marker="o", capsize=3, color=COLORS[loss], label=LABELS[loss])
        ax.set_xlabel("reward noise std")
        ax.set_title(TITLES[g])
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("final return")
    axes[0][-1].legend(fontsize=8)
    fig.suptitle("Extension 1: noisy rewards, online")
    save(fig, path)


def fig_vrange(runs, path):
    games = games_with(runs, lambda s, g, t: s == "vrange")
    if not games:
        return print("skip", path)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for g, c in zip(games, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]):
        pts = []
        for hi in (10, 30, 100, 300):
            r = {100: runs.get(("main", g, "hl_gauss")), 30: runs.get(("main_v30", g, "hl_gauss_v30"))}.get(
                hi, runs.get(("vrange", g, f"hl_gauss_v-10_{hi}")))
            if r is not None:
                sc = score(r)
                ref = score(runs[("main", g, "hl_gauss")]).mean() if ("main", g, "hl_gauss") in runs else 1.0
                pts.append((hi, sc.mean() / ref, sc.std() / ref))
        if pts:
            x, m, s = map(np.array, zip(*pts))
            ax.errorbar(x, m, yerr=s, marker="o", capsize=3, color=c, label=TITLES[g])
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xticks([10, 30, 100, 300], ["10\n(paper)", "30", "100\n(ours)", "300"])
    ax.minorticks_off()
    ax.set_xlabel(r"$v_{max}$ of the support ($v_{min}=-10$)")
    ax.set_ylabel("HL-Gauss score / score at 100")
    ax.legend(fontsize=8)
    ax.set_title("Extension 2: sensitivity to the value range")
    save(fig, path)


# ---------------------------------------------------------------- diagnostics
def fig_diagnostics(runs, path):
    games = [g for g in GAMES if all(("main", g, t) in runs and "dead" in runs[("main", g, t)] for t in MAIN)]
    if not games:
        return print("skip", path)
    rows = [("dead", "dead hidden units (fraction)"), ("gnorm", "gradient norm"), ("q", "mean predicted Q")]
    fig, axes = plt.subplots(len(rows), len(games), figsize=(4.2 * len(games), 2.6 * len(rows)), squeeze=False)
    for j, g in enumerate(games):
        for i, (k, lab) in enumerate(rows):
            ax = axes[i][j]
            for t in MAIN:
                r = runs[("main", g, t)]
                if k in r:
                    band(ax, r["frames"][: r[k].shape[1]] / 1e6, r[k], COLORS[t], LABELS[t])
            if i == 0:
                ax.set_title(TITLES[g])
            if j == 0:
                ax.set_ylabel(lab)
            if k == "gnorm":
                ax.set_yscale("log")
            ax.grid(alpha=0.3)
        axes[-1][j].set_xlabel("frames (millions)")
    axes[0][-1].legend(fontsize=7)
    save(fig, path)


def fig_value_hist(runs, path, game="breakout"):
    tags = [t for t in ("hl_gauss", "two_hot", "c51") if ("main", game, t) in runs and "hist" in runs[("main", game, t)]]
    if not tags:
        return print("skip", path)
    fig, axes = plt.subplots(1, len(tags), figsize=(4.4 * len(tags), 3.4), squeeze=False)
    for ax, t in zip(axes[0], tags):
        r = runs[("main", game, t)]
        cfg = r["config"]
        h = r["hist"][-1]  # one seed: (chunks, K)
        K = h.shape[1]
        centers = np.linspace(cfg["v_min"], cfg["v_max"], K + 1)
        centers = (centers[:-1] + centers[1:]) / 2
        used = np.where(h.max(0) > 1e-3)[0]
        lo, hi = max(used.min() - 2, 0), min(used.max() + 3, K)
        ax.imshow(h[:, lo:hi].T, aspect="auto", origin="lower", cmap="magma",
                  extent=[0, r["frames"][-1] / 1e6, centers[lo] - 0.5 * (centers[1] - centers[0]),
                          centers[hi - 1] + 0.5 * (centers[1] - centers[0])])
        ax.set_title(f"{LABELS[t]}: p(value | start state)")
        ax.set_xlabel("frames (millions)")
    axes[0][0].set_ylabel("value bin")
    fig.suptitle(f"How the predicted value distribution of one fixed state evolves ({TITLES[game]})")
    save(fig, path)


def fig_env_version(runs, path):
    """Same code and seeds-protocol, two gymnax versions: Colab run vs Kaggle re-run."""
    games = [g for g in GAMES if all(("main_colab", g, t) in runs and ("main", g, t) in runs for t in MAIN)]
    if not games:
        return print("skip", path)
    fig, axes = plt.subplots(1, len(games), figsize=(3.6 * len(games), 3.2), squeeze=False)
    for ax, g in zip(axes[0], games):
        for i, t in enumerate(MAIN):
            for j, (s, lab, a) in enumerate([("main_colab", "Colab (older gymnax)", 0.45), ("main", "Kaggle (gymnax 1.1.0)", 1.0)]):
                sc = score(runs[(s, g, t)])
                ax.bar(i + (j - 0.5) * 0.38, sc.mean(), 0.38, yerr=sc.std(), color=COLORS[t], alpha=a, capsize=2)
        ax.set_xticks(range(len(MAIN)), [LABELS[t] for t in MAIN], rotation=25, fontsize=7)
        ax.set_title(TITLES[g])
    axes[0][0].set_ylabel("final return (light: Colab, dark: Kaggle)")
    save(fig, path)


# ---------------------------------------------------------------- table
def table(runs, results_dir, path):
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
    lines += ["", "| suite | runs | GPU hours |", "|---|---|---|"]
    per = {}
    for (s, g, t), r in runs.items():
        n, h = per.get(s, (0, 0.0))
        per[s] = (n + 1, h + float(r["wall_clock_s"]) / 3600)
    for f in glob.glob(os.path.join(results_dir, "cifar", "*.npz")):
        n, h = per.get("cifar", (0, 0.0))
        per["cifar"] = (n + 1, h + float(np.load(f)["wall_clock_s"]) / 3600)
    for s, (n, h) in sorted(per.items()):
        lines.append(f"| {s} | {n} | {h:.2f} |")
    lines.append(f"| **total** | {sum(v[0] for v in per.values())} | {sum(v[1] for v in per.values()):.2f} |")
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
    fig_curves(runs, MAIN, ["main"], F("fig4_curves.png"),
               "Claim 1: classification losses vs MSE (online, sticky actions 0.25)")
    fig_aggregate(runs, F("fig4_aggregate.png"))
    fig_v30(runs, F("fig4_v30.png"))
    fig_curves(runs, ["mse", "mse_lr2.5e-4", "mse_softmax", "hl_gauss"], ["main", "control", "softmax"],
               F("fig11_softmax.png"), "Claim 2: is the softmax head enough without cross-entropy?")
    fig_sigma(runs, F("fig13_sigma.png"))
    fig_sticky(runs, F("fig15_sticky.png"))
    fig_scaling(runs, F("fig5_scaling.png"))
    fig_probe(runs, F("fig16_probe.png"))
    fig_cifar(a.results, F("fig17_cifar.png"))
    fig_noise(runs, F("ext1_reward_noise.png"))
    fig_vrange(runs, F("ext2_value_range.png"))
    fig_diagnostics(runs, F("diag_training.png"))
    fig_value_hist(runs, F("diag_value_hist.png"))
    fig_env_version(runs, F("diag_env_version.png"))
    table(runs, a.results, F("results_table.md"))


if __name__ == "__main__":
    main()
