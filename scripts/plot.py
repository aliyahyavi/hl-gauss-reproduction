"""Make every figure and table of the report from the saved runs.

  python scripts/plot.py --results results --figures figures

Score of a run = mean training return over the last 10% of training,
computed per seed; error bars are 95% t-intervals of the mean over seeds.
Runs of suite `main_more` (seeds 3-4) are merged into `main`.
Figures whose runs are missing are skipped with a message.
"""
import argparse
import glob
import json
import os
import re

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
          "l2": "L2 regression", "huber": "Huber"}
MAIN = ["mse", "hl_gauss", "two_hot", "c51"]
RED = "#d62728"
DIAG_KEYS = ("gnorm", "dead", "hist", "v0")


# ---------------------------------------------------------------- loading
def load_all(results_dir):
    """All runs keyed by (suite, game, tag). Suites named <base>_more, <base>_more2, ...
    hold extra seeds of <base> and are merged into it."""
    runs, extras = {}, {}
    for f in sorted(glob.glob(os.path.join(results_dir, "*", "*.npz"))):
        suite = os.path.basename(os.path.dirname(f))
        if suite == "cifar":
            continue
        game, tag = os.path.basename(f)[:-4].split("__")
        d = dict(np.load(f))
        d["config"] = json.loads(str(d["config"]))
        base_suite = re.sub(r"_more\d*$", "", suite)
        if base_suite == suite:
            runs[(suite, game, tag)] = d
        else:
            extras.setdefault((base_suite, game, tag), []).append(d)
    for key, ds in extras.items():
        for extra in ds:
            if key not in runs:
                runs[key] = extra
                continue
            base = runs[key]
            n = min(base["ret"].shape[1], extra["ret"].shape[1])
            for k in ("ret", "episodes", "loss", "q"):
                base[k] = np.concatenate([base[k][:, :n], extra[k][:, :n]])
            base["seeds"] = np.concatenate([base["seeds"], extra["seeds"]])
            base["wall_clock_s"] = np.asarray(float(base["wall_clock_s"]) + float(extra["wall_clock_s"]))
            for k in DIAG_KEYS + ("truncated",):  # diagnostics exist only for newer runs
                if k in extra:
                    base[k] = np.concatenate([base[k], extra[k]]) if k in base else extra[k]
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
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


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
    ax.set_xticks(x, [TITLES[g] for g in games], fontsize=10)
    ax.set_ylabel("final return", fontsize=10)
    ax.legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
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
                    pts.append((cfg["sigma_ratio"], sc.mean(), ci95(sc)))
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
                        xs.append(v), ms.append(sc.mean()), ss.append(ci95(sc))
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
                pts.append((hi, sc.mean() / ref, ci95(sc) / ref))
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



# ---------------------------------------------------------------- statistics
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
         10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}


def t975(df):
    keys = sorted(_T975)
    return _T975[max(k for k in keys if k <= df)] if df >= 1 else float("nan")


def ci95(x):
    """Half-width of the 95% t-interval of the mean."""
    x = np.asarray(x, float)
    n = len(x)
    return t975(n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")


def fmt(x):
    x = np.asarray(x, float)
    return f"{x.mean():.1f} ± {ci95(x):.1f} (n={len(x)})"


def ratio_ci(a, b):
    """Ratio of means a/b and the half-width of its 95% interval (delta method)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = a.mean() / b.mean()
    se = r * np.sqrt(a.var(ddof=1) / len(a) / a.mean() ** 2 + b.var(ddof=1) / len(b) / b.mean() ** 2)
    return r, 1.96 * se


def iqm(x):
    x = np.sort(np.asarray(x, float).ravel())
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return x[lo:hi].mean()


# ---------------------------------------------------------------- aggregate (IQM, as in the paper)
AGG = [("main", "mse", "MSE"), ("control", "mse_lr2.5e-4", "MSE, lr 2.5e-4"), ("huber", "huber", "Huber"),
       ("softmax_v30", "mse_softmax_v30", "MSE + softmax [-10,30]"), ("main", "hl_gauss", "HL-Gauss [-10,100]"),
       ("main_v30", "hl_gauss_v30", "HL-Gauss [-10,30]"), ("main_v30", "two_hot_v30", "Two-Hot [-10,30]"),
       ("main_v30", "c51_v30", "C51 [-10,30]")]


def fig_iqm(runs, path, n_boot=2000, seed=0):
    """IQM of scores normalised per game by the MSE mean, 95% stratified bootstrap CI (rliable style)."""
    rng = np.random.default_rng(seed)
    rows = []
    for s, t, lab in AGG:
        if not all((s, g, t) in runs for g in GAMES) or not all(("main", g, "mse") in runs for g in GAMES):
            continue
        per_game = [score(runs[(s, g, t)]) / score(runs[("main", g, "mse")]).mean() for g in GAMES]
        point = iqm(np.concatenate(per_game))
        boots = [iqm(np.concatenate([rng.choice(x, len(x)) for x in per_game])) for _ in range(n_boot)]
        rows.append((lab, point, np.percentile(boots, 2.5), np.percentile(boots, 97.5)))
    if not rows:
        return print("skip", path)
    fig, ax = plt.subplots(figsize=(6.2, 0.45 * len(rows) + 1.2))
    for i, (lab, p, lo, hi) in enumerate(rows):
        c = RED if "HL" in lab else ("#7f7f7f" if "MSE" in lab or "Huber" in lab else "#1f77b4")
        ax.plot([lo, hi], [i, i], color=c, lw=6, alpha=0.4, solid_capstyle="butt")
        ax.plot([p], [i], "o", color=c)
        ax.text(hi + 0.01, i, f"{p:.2f} [{lo:.2f}, {hi:.2f}]", va="center", fontsize=8)
    ax.axvline(1.0, color="k", lw=0.8, ls=":")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
    ax.set_xlabel("IQM of score / MSE score (4 games, all seeds), 95% bootstrap CI")
    ax.set_xlim(right=max(r[3] for r in rows) + 0.25)
    save(fig, path)
    return rows


# ---------------------------------------------------------------- claim 3, fair version
def fig_softmax_v30(runs, path):
    variants = [(("control",), "mse_lr2.5e-4", "MSE, lr 2.5e-4 (same optimiser)", "#8c564b"),
                (("softmax_v30",), "mse_softmax_v30", "MSE on a softmax head [-10,30]", "#9467bd"),
                (("main_v30",), "hl_gauss_v30", "HL-Gauss [-10,30]", RED)]
    games = [g for g in GAMES if all(get(runs, g, t, s) is not None for s, t, _, _ in variants)]
    if not games:
        return print("skip", path)
    fig, axes = plt.subplots(1, len(games), figsize=(2.6 * len(games), 3.0), squeeze=False)
    for ax, g in zip(axes[0], games):
        for i, (s, t, lab, c) in enumerate(variants):
            sc = score(get(runs, g, t, s))
            ax.bar(i, sc.mean(), yerr=ci95(sc), color=c, capsize=3, label=lab)
            ax.scatter(np.full(len(sc), i) + np.linspace(-0.2, 0.2, len(sc)), sc, s=5, color="k", zorder=3)
        ax.set_xticks([])
        ax.set_title(TITLES[g], fontsize=10)
    axes[0][0].set_ylabel("final return")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


# ---------------------------------------------------------------- claim 5
def fig_sticky(runs, path):
    """HL-Gauss / MSE with and without sticky actions; error bars: 95% CI of the ratio (delta method)."""
    panels = [("support [-10,100]", ("main", "hl_gauss"), ("sticky_off", "hl_gauss_sticky0")),
              ("support [-10,30]", ("main_v30", "hl_gauss_v30"), ("sticky_v30", "hl_gauss_v30_sticky0"))]
    panels = [p for p in panels if all((p[1][0], g, p[1][1]) in runs and (p[2][0], g, p[2][1]) in runs for g in GAMES)]
    if not panels:
        return print("skip", path)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.4), squeeze=False, sharey=True)
    x = np.arange(len(GAMES))
    for ax, (title, on, off) in zip(axes[0], panels):
        r_off = [ratio_ci(score(runs[(off[0], g, off[1])]), score(runs[("sticky_off", g, "mse_sticky0")])) for g in GAMES]
        r_on = [ratio_ci(score(runs[(on[0], g, on[1])]), score(runs[("main", g, "mse")])) for g in GAMES]
        ax.bar(x - 0.2, [r[0] for r in r_off], 0.4, yerr=[r[1] for r in r_off], capsize=3,
               label="deterministic (sticky 0)", color="#9ecae1")
        ax.bar(x + 0.2, [r[0] for r in r_on], 0.4, yerr=[r[1] for r in r_on], capsize=3,
               label="stochastic (sticky 0.25)", color="#08519c")
        ax.axhline(1.0, color="k", lw=0.8, ls=":")
        ax.set_xticks(x, [TITLES[g] for g in GAMES], fontsize=8)
        ax.set_title(f"HL-Gauss {title}", fontsize=10)
    axes[0][0].set_ylabel("HL-Gauss score / MSE score")
    axes[0][0].legend(fontsize=8)
    save(fig, path)


# ---------------------------------------------------------------- claim 6
def fig_probe(runs, path):
    games = games_with(runs, lambda s, g, t: s in ("probe", "probe_hl") and t.startswith("probe_"))
    if not games:
        return print("skip", path)
    fig, axes = plt.subplots(1, len(games), figsize=(4.6 * len(games), 3.4), squeeze=False)
    for ax, g in zip(axes[0], games):
        for i, l in enumerate(MAIN):
            for j, (s, t, hatch, lab) in enumerate([("probe", f"probe_{l}", None, "linear MSE probe"),
                                                    ("probe_hl", f"probe_hl_{l}", "//", "linear HL-Gauss probe")]):
                r = runs.get((s, g, t))
                if r is None:
                    continue
                sc = score(r)
                xx = i + (j - 0.5) * 0.38
                ax.bar(xx, sc.mean(), 0.38, yerr=ci95(sc), color=COLORS[l], hatch=hatch,
                       alpha=0.6 if hatch else 1.0, capsize=3, label=lab if i == 0 else None)
                ax.scatter(np.full(len(sc), xx), sc, color="k", s=6, zorder=3)
        ax.set_xticks(range(len(MAIN)), [f"features of\n{LABELS[l]}" for l in MAIN], fontsize=7)
        ax.set_title(TITLES[g])
        ax.grid(alpha=0.3, axis="y")
    axes[0][0].set_ylabel("return of a linear head\non frozen features")
    axes[0][-1].legend(fontsize=8)
    save(fig, path)


# ---------------------------------------------------------------- claim 7
def load_cifar(results_dir):
    out = {}
    for f in sorted(glob.glob(os.path.join(results_dir, "cifar", "cifar__*.npz"))):
        name = os.path.basename(f)[7:-4].split("_s")[0] if "_s" in os.path.basename(f)[7:-4] and \
            os.path.basename(f)[7:-4].split("_s")[-1].isdigit() else os.path.basename(f)[7:-4]
        d = dict(np.load(f))
        if name in out:
            out[name]["mse"] = np.concatenate([out[name]["mse"], d["mse"]])
            out[name]["wall_clock_s"] = float(out[name]["wall_clock_s"]) + float(d["wall_clock_s"])
        else:
            out[name] = d
    return out


def fig_cifar(results_dir, path):
    files = load_cifar(results_dir)
    if not files:
        return print("skip", path)
    fig, ax = plt.subplots(figsize=(7, 3.9))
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
            m = sm.mean(0)
            s = t975(len(sm) - 1) * sm.std(0, ddof=1) / np.sqrt(len(sm))  # 95% interval of the mean
            ax.plot(x, m, color=COLORS[name], label=f"{LABELS[name]} (n={mse.shape[0]})" if i == 0 else None)
            ax.fill_between(x, np.maximum(m - s, 1e-4), m + s, color=COLORS[name], alpha=0.15)
    ax.axhline(0.5, color="k", ls="--", lw=1, label="predict the mean of each task (MSE 0.5)")
    d = next(iter(files.values()))
    for i, b in enumerate(d["biases"]):
        ax.axvline(i * k, color="k", lw=0.5, ls=":")
        ax.text(i * k + k * 0.03, 0.97, f"b={b:g}", transform=ax.get_xaxis_transform(), fontsize=8, va="top")
    ax.set_yscale("log")
    ax.set_ylim(3e-3, 3e2)
    ax.set_xlabel("gradient step")
    ax.set_ylabel("MSE (batch, smoothed)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title("Claim 7: training on a moving target (CIFAR-10)")
    save(fig, path)


# ---------------------------------------------------------------- extensions
def fig_noise(runs, path):
    games = games_with(runs, lambda s, g, t: s.startswith("noise"))
    if not games:
        return print("skip", path)
    rowsdef = [("Gaussian noise N(0, s²), ours", "s", [
        ("MSE", "mse", ("main", "mse"), lambda n: ("noise", f"mse_noise{n}"), "-"),
        ("HL-Gauss [-10,100]", "hl_gauss", ("main", "hl_gauss"), lambda n: ("noise", f"hl_gauss_noise{n}"), "--"),
        ("HL-Gauss [-10,30]", "hl_gauss", ("main_v30", "hl_gauss_v30"), lambda n: ("noise_v30", f"hl_gauss_v30_noise{n}"), "-")]),
        ("Uniform noise U(0, η), as in the paper", "η", [
        ("MSE", "mse", ("main", "mse"), lambda n: ("noise_unif", f"mse_unif{n}"), "-"),
        ("HL-Gauss [-10,30]", "hl_gauss", ("main_v30", "hl_gauss_v30"), lambda n: ("noise_unif", f"hl_gauss_v30_unif{n}"), "-"),
        ("HL-Gauss, support shifted by the noise mean", "hl_gauss", ("main_v30", "hl_gauss_v30"),
         lambda n: ("noise_unif_wide", f"hl_gauss_wide_unif{n}"), ":")])]
    rowsdef = [r for r in rowsdef if any(r[2][i][3](0.3) in [(s, t) for (s, g, t) in runs] for i in range(len(r[2])))]
    fig, axes = plt.subplots(len(rowsdef), len(games), figsize=(3.6 * len(games), 3.0 * len(rowsdef)), squeeze=False)
    for row, (title, sym, lines) in enumerate(rowsdef):
        for ax, g in zip(axes[row], games):
            for lab, colkey, base, fn, ls in lines:
                pts = []
                if (base[0], g, base[1]) in runs:
                    pts.append((0.0, score(runs[(base[0], g, base[1])])))
                for n in (0.1, 0.3, 1.0):
                    s, t = fn(n)
                    if (s, g, t) in runs:
                        pts.append((n, score(runs[(s, g, t)])))
                if len(pts) > 1:
                    ax.errorbar([p[0] for p in pts], [p[1].mean() for p in pts], yerr=[ci95(p[1]) for p in pts],
                                marker="o", ms=4, capsize=2, color=COLORS[colkey], ls=ls, label=lab)
            ax.set_title(f"{TITLES[g]}", fontsize=9)
            ax.set_xlabel(f"noise {sym}", fontsize=8)
            ax.grid(alpha=0.3)
        axes[row][0].set_ylabel(f"{title}\nfinal return", fontsize=8)
        axes[row][-1].legend(fontsize=7)
    save(fig, path)


def fig_huber(runs, path):
    variants = [(("main",), "mse", "MSE", "#7f7f7f", None), (("huber",), "huber", "Huber", "#bcbd22", None),
                (("control",), "mse_lr2.5e-4", "MSE, lr 2.5e-4", "#7f7f7f", "//"),
                (("huber",), "huber_lr2.5e-4", "Huber, lr 2.5e-4", "#bcbd22", "//"),
                (("main_v30",), "hl_gauss_v30", "HL-Gauss [-10,30]", RED, None)]
    games = [g for g in GAMES if get(runs, g, "huber", ("huber",)) is not None]
    if not games:
        return print("skip", path)
    fig, axes = plt.subplots(1, len(games), figsize=(2.8 * len(games), 3.0), squeeze=False)
    for ax, g in zip(axes[0], games):
        for i, (s, t, lab, c, h) in enumerate(variants):
            r = get(runs, g, t, s)
            if r is None:
                continue
            sc = score(r)
            ax.bar(i, sc.mean(), yerr=ci95(sc), color=c, hatch=h, alpha=0.6 if h else 1.0, capsize=3, label=lab)
        ax.set_xticks([])
        ax.set_title(TITLES[g], fontsize=10)
    axes[0][0].set_ylabel("final return")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def fig_sigma_abs(runs, path):
    games = games_with(runs, lambda s, g, t: s == "sigma_abs")
    if not games:
        return print("skip", path)
    fig, axes = plt.subplots(1, 2 * len(games), figsize=(9.5 * len(games), 3.4), squeeze=False)
    cmap = {21: "#1b9e77", 51: "#d95f02", 101: "#7570b3"}
    for gi, g in enumerate(games):
        for panel, (suite, key, xlab) in enumerate([("sigma", "sigma_ratio", r"$\sigma/\zeta$ (relative to the bin width)"),
                                                    ("sigma_abs", "sigma_abs", r"$\sigma$ in value units")]):
            ax = axes[0][2 * gi + panel]
            for bins, c in cmap.items():
                pts = sorted((r["config"][key], score(r)) for (s, gg, t), r in runs.items()
                             if s == suite and gg == g and r["config"]["loss"] == "hl_gauss"
                             and r["config"]["num_bins"] == bins and r["config"].get(key) is not None)
                if pts:
                    ax.errorbar([p[0] for p in pts], [p[1].mean() for p in pts], yerr=[ci95(p[1]) for p in pts],
                                marker="o", capsize=3, color=c, label=f"{bins} bins")
            ax.set_xlabel(xlab)
            ax.set_title(f"{TITLES[g]}: {'ratio fixed' if panel == 0 else 'absolute width fixed'}", fontsize=10)
            ax.grid(alpha=0.3)
        axes[0][2 * gi].set_ylabel("final return")
        axes[0][2 * gi + 1].legend(fontsize=8)
    save(fig, path)


def fig_env_version(runs, path):
    """The same code with two gymnax versions (+ a control run that changes only gymnax)."""
    games = [g for g in GAMES if all(("main_colab", g, t) in runs and ("main", g, t) in runs for t in MAIN)]
    if not games:
        return print("skip", path)
    fig, axes = plt.subplots(1, len(games), figsize=(3.6 * len(games), 3.2), squeeze=False)
    for ax, g in zip(axes[0], games):
        for i, t in enumerate(MAIN):
            bars = [("main_colab", 0.45, None), ("main", 1.0, None)]
            if ("envctl", g, t) in runs:
                bars.append(("envctl", 0.75, "//"))
            w = 0.8 / len(bars)
            for j, (s, a, h) in enumerate(bars):
                sc = score(runs[(s, g, t)])
                ax.bar(i + (j - (len(bars) - 1) / 2) * w, sc.mean(), w, yerr=ci95(sc), color=COLORS[t], alpha=a,
                       hatch=h, capsize=2)
        ax.set_xticks(range(len(MAIN)), [LABELS[t] for t in MAIN], rotation=25, fontsize=7)
        ax.set_title(TITLES[g])
    axes[0][0].set_ylabel("final return\nlight: Colab, dark: Kaggle,\nhatched: Kaggle + old gymnax", fontsize=8)
    save(fig, path)


# ---------------------------------------------------------------- tables
def table(runs, results_dir, path):
    cols = [("main", "mse", "MSE"), ("control", "mse_lr2.5e-4", "MSE lr 2.5e-4"), ("huber", "huber", "Huber"),
            ("softmax", "mse_softmax", "MSE+softmax [-10,100]"), ("softmax_v30", "mse_softmax_v30", "MSE+softmax [-10,30]"),
            ("main", "hl_gauss", "HL-Gauss [-10,100]"), ("main_v30", "hl_gauss_v30", "HL-Gauss [-10,30]"),
            ("main", "two_hot", "Two-Hot [-10,100]"), ("main_v30", "two_hot_v30", "Two-Hot [-10,30]"),
            ("main", "c51", "C51 [-10,100]"), ("main_v30", "c51_v30", "C51 [-10,30]")]
    cols = [c for c in cols if any((c[0], g, c[1]) in runs for g in GAMES)]
    lines = ["Final return, mean ± 95% t-interval half-width (n = seeds).", "",
             "| game | " + " | ".join(c[2] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for g in GAMES:
        lines.append(f"| {TITLES[g]} | " + " | ".join(fmt(score(runs[(s, g, t)])) if (s, g, t) in runs else "–"
                                                     for s, t, _ in cols) + " |")
    # time-limit bootstrapping
    if any(s == "trunc" for (s, g, t) in runs):
        lines += ["", "Time-limit ends: default (end = terminal) vs bootstrapping through truncations.", "",
                  "| game | truncated episodes | MSE | MSE, bootstrap | HL-Gauss [-10,30] | HL-Gauss [-10,30], bootstrap |",
                  "|---|---|---|---|---|---|"]
        for g in GAMES:
            r = runs.get(("trunc", g, "mse_boot"))
            if r is None:
                continue
            frac = np.nansum(r["truncated"]) / max(np.nansum(r["episodes"]), 1)
            cells = [fmt(score(runs[k])) if k in runs else "–" for k in
                     [("main", g, "mse"), ("trunc", g, "mse_boot"), ("main_v30", g, "hl_gauss_v30"),
                      ("trunc", g, "hl_gauss_v30_boot")]]
            lines.append(f"| {TITLES[g]} | {100 * frac:.0f}% | " + " | ".join(cells) + " |")
    # compute
    lines += ["", "| suite | configurations | training runs (x seeds) | GPU hours |", "|---|---|---|---|"]
    per = {}
    for f in glob.glob(os.path.join(results_dir, "*", "*.npz")):
        s = os.path.basename(os.path.dirname(f))
        d = np.load(f)
        n_seeds = d["mse"].shape[0] if s == "cifar" else len(d["seeds"])
        c, r, h = per.get(s, (0, 0, 0.0))
        per[s] = (c + 1, r + n_seeds, h + float(d["wall_clock_s"]) / 3600)
    for s, (c, r, h) in sorted(per.items()):
        lines.append(f"| {s} | {c} | {r} | {h:.2f} |")
    lines.append(f"| **total** | {sum(v[0] for v in per.values())} | {sum(v[1] for v in per.values())} | "
                 f"{sum(v[2] for v in per.values()):.2f} |")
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
               F("fig11_softmax.png"), "Claim 3: is the softmax head enough without cross-entropy?")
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
    fig_iqm(runs, F("fig4_iqm.png"))
    fig_softmax_v30(runs, F("fig11_softmax_v30.png"))
    fig_huber(runs, F("ext4_huber.png"))
    fig_sigma_abs(runs, F("ext3_sigma_abs.png"))
    table(runs, a.results, F("results_table.md"))


if __name__ == "__main__":
    main()
