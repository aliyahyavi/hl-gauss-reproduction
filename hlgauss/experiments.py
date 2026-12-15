"""Named experiment suites. Each maps to one claim (figure) of the paper.

A suite is a list of (tag, config overrides). Every run is saved to
<out>/<suite>/<game>__<tag>.npz and skipped if that file already exists,
so an interrupted session can simply be restarted.

The special override "_probe_of": <tag> means: train a linear probe on top of
the frozen torso saved by run <tag> of the same suite and game.
"""
ALL_GAMES = ["breakout", "asterix", "freeway", "space_invaders"]
# After claim 1 showed that [-10, 100] is too coarse for MinAtar (Q-values 2-11),
# the later suites (sigma, scaling, probe) use the support [-10, 30].
V30 = dict(v_max=30.0)
TWO_GAMES = ["breakout", "space_invaders"]
MAIN_LOSSES = ("mse", "hl_gauss", "two_hot", "c51")


def _main():
    return [(loss, dict(loss=loss)) for loss in MAIN_LOSSES]


def _control():
    # MSE with the *same* optimiser as the cross-entropy methods: rules out
    # that HL-Gauss wins only because of its larger learning rate.
    return [("mse_lr2.5e-4", dict(loss="mse", lr=2.5e-4, adam_eps=3.125e-4))]


def _softmax():
    return [("mse_softmax", dict(loss="mse_softmax"))]


def _sticky_off():
    return [(f"{l}_sticky0", dict(loss=l, sticky_prob=0.0)) for l in ("mse", "hl_gauss")]


def _sigma():
    runs = []
    for bins in (21, 51, 101):
        runs.append((f"two_hot_b{bins}", dict(loss="two_hot", num_bins=bins, **V30)))
        for ratio in (0.25, 0.5, 0.75, 1.25, 2.0):
            runs.append((f"hl_gauss_b{bins}_s{ratio}",
                         dict(loss="hl_gauss", num_bins=bins, sigma_ratio=ratio, **V30)))
    return runs


def _scaling():
    # Fig. 5 grows the penultimate layer (1-8 experts); Fig. 6 grows the whole
    # network. We widen the network 2x/4x/8x and deepen it to 2/4 hidden layers.
    # Width 1 / depth 1: MSE from `main`, HL-Gauss from `main_v30`.
    runs = []
    for l in ("mse", "hl_gauss"):
        for w in (8, 4, 2):  # largest first, so the smoke test checks memory
            runs.append((f"{l}_w{w}", dict(loss=l, width_mult=w, **V30)))
        for d in (2, 4):
            runs.append((f"{l}_d{d}", dict(loss=l, depth=d, **V30)))
    return runs


def _probe():
    # Fig. 16: train with each loss (saving weights), then freeze the torso and
    # re-learn a policy with a fresh linear MSE head on top of it.
    runs = [(f"{l}_src", dict(loss=l, save_params=True, **V30)) for l in MAIN_LOSSES]
    runs += [(f"probe_{l}", dict(loss="mse", lr=2.5e-4, adam_eps=3.125e-4,
                                 total_frames=1_500_000, _probe_of=f"{l}_src"))
             for l in MAIN_LOSSES]
    return runs


def _noise():
    return [(f"{l}_noise{s}", dict(loss=l, reward_noise=s))
            for s in (0.1, 0.3, 1.0) for l in ("mse", "hl_gauss")]


def _vrange():
    # Extension 2: the paper uses [-10, 10] (Atari, clipped rewards); we use
    # [-10, 100]. How sensitive is HL-Gauss to this choice on MinAtar?
    # (v_max = 30 is in `main_v30`, v_max = 100 is `main`.)
    return [(f"hl_gauss_v{lo}_{hi}", dict(loss="hl_gauss", v_min=float(lo), v_max=float(hi)))
            for lo, hi in ((-10, 10), (-10, 300))]


def _main_v30():
    # Diagnosis of claim 1: the learned Q-values on MinAtar are only 2-11, so
    # with [-10, 100] and 51 bins (bin width 2.2) they fall in a handful of
    # bins. Re-run the categorical losses with [-10, 30] (bin width 0.78).
    return [(f"{l}_v30", dict(loss=l, v_max=30.0)) for l in ("hl_gauss", "two_hot", "c51")]


SUITES = {
    # name: dict(runs, games, frames, seeds, figure)
    "main":       dict(runs=_main, games=ALL_GAMES, frames=3_000_000, seeds=[0, 1, 2], figure="Fig. 4 (left)"),
    "main_more":  dict(runs=_main, games=ALL_GAMES, frames=3_000_000, seeds=[3, 4], figure="Fig. 4, seeds 3-4 + diagnostics"),
    "control":    dict(runs=_control, games=ALL_GAMES, frames=3_000_000, seeds=[0, 1, 2], figure="fairness control"),
    "softmax":    dict(runs=_softmax, games=ALL_GAMES, frames=3_000_000, seeds=[0, 1, 2], figure="Fig. 11"),
    "sticky_off": dict(runs=_sticky_off, games=ALL_GAMES, frames=3_000_000, seeds=[0, 1, 2], figure="Fig. 15"),
    "sigma":      dict(runs=_sigma, games=TWO_GAMES, frames=2_000_000, seeds=[0, 1, 2], figure="Fig. 13"),
    "scaling":    dict(runs=_scaling, games=TWO_GAMES, frames=3_000_000, seeds=[0, 1, 2], figure="Fig. 5/6"),
    "probe":      dict(runs=_probe, games=TWO_GAMES, frames=3_000_000, seeds=[0, 1, 2], figure="Fig. 16"),
    "noise":      dict(runs=_noise, games=ALL_GAMES, frames=3_000_000, seeds=[0, 1, 2], figure="Extension 1"),
    "main_v30":   dict(runs=_main_v30, games=ALL_GAMES, frames=3_000_000, seeds=[0, 1, 2], figure="Claim 1, value range [-10, 30]"),
    "vrange":     dict(runs=_vrange, games=ALL_GAMES, frames=3_000_000, seeds=[0, 1, 2], figure="Extension 2"),
}


# ----------------------------------------------------------------------------
# Second round, after review (session D and E)
# ----------------------------------------------------------------------------
def _softmax_v30():
    # Claim 3 again, fairly: the softmax head trained with MSE on the SAME
    # support as HL-Gauss ([-10, 30]), so both start from the same value.
    return [("mse_softmax_v30", dict(loss="mse_softmax", **V30))]


def _main_more2():
    return [(l, dict(loss=l)) for l in ("mse", "hl_gauss")]


def _sticky_v30():
    # Claim 5 again with the better support (MSE does not use a support, so
    # mse_sticky0 from `sticky_off` is reused).
    return [("hl_gauss_v30_sticky0", dict(loss="hl_gauss", sticky_prob=0.0, **V30))]


def _probe_hl():
    # Claim 6 again with a *classification* probe: a linear HL-Gauss head.
    runs = [(f"{l}_src", dict(loss=l, save_params=True, **V30)) for l in MAIN_LOSSES]
    runs += [(f"probe_hl_{l}", dict(loss="hl_gauss", total_frames=1_500_000, _probe_of=f"{l}_src", **V30))
             for l in MAIN_LOSSES]
    return runs


def _huber():
    # Is a bounded gradient enough? Huber's gradient is bounded by delta = 1.
    return [("huber", dict(loss="huber")),
            ("huber_lr2.5e-4", dict(loss="huber", lr=2.5e-4, adam_eps=3.125e-4))]


def _sigma_abs():
    # Extension 3, tested directly: sigma fixed in value units for every bin count.
    return [(f"hl_gauss_b{b}_abs{a}", dict(loss="hl_gauss", num_bins=b, sigma_abs=a, **V30))
            for b in (21, 51, 101) for a in (0.5, 1.0, 1.5, 2.0)]


def _trunc():
    # Time-limit ends treated as non-terminal (bootstrap from the last state).
    return [("mse_boot", dict(loss="mse", bootstrap_truncation=True)),
            ("hl_gauss_v30_boot", dict(loss="hl_gauss", bootstrap_truncation=True, **V30))]


def _noise_v30():
    # Extension 1 again: HL-Gauss on [-10, 30] (MSE needs no support: reuse `noise`).
    return [(f"hl_gauss_v30_noise{s}", dict(loss="hl_gauss", reward_noise=s, **V30)) for s in (0.1, 0.3, 1.0)]


def _noise_unif():
    # Extension 1 with the paper's noise: U(0, eta) added to every reward (Fig. 14 is offline).
    runs = []
    for eta in (0.1, 0.3, 1.0):
        runs.append((f"mse_unif{eta}", dict(loss="mse", reward_noise=eta, noise_type="uniform")))
        runs.append((f"hl_gauss_v30_unif{eta}",
                     dict(loss="hl_gauss", reward_noise=eta, noise_type="uniform", **V30)))
    return runs


def _noise_unif_wide():
    # U(0, eta) noise has mean eta/2, which raises every value by eta / (2 (1 - gamma)):
    # +5, +15, +50 for eta = 0.1, 0.3, 1.0. On [-10, 30] the larger ones are clipped, so
    # here the support's top is moved up by that shift: noise and clipping are separated.
    return [(f"hl_gauss_wide_unif{eta}", dict(loss="hl_gauss", reward_noise=eta, noise_type="uniform",
                                               v_max=30.0 + eta / (2 * (1 - 0.99))))
            for eta in (0.1, 0.3, 1.0)]


def _envctl():
    # Run with an older gymnax installed (see notebooks/kaggle_E.ipynb).
    return [(l, dict(loss=l)) for l in ("mse", "hl_gauss")]


SUITES.update({
    "softmax_v30":   dict(runs=_softmax_v30, games=ALL_GAMES, frames=3_000_000, seeds=list(range(10)), figure="Claim 3, same support"),
    "control_more":  dict(runs=_control, games=ALL_GAMES, frames=3_000_000, seeds=list(range(3, 10)), figure="fairness control, seeds 3-9"),
    "main_v30_more": dict(runs=_main_v30, games=ALL_GAMES, frames=3_000_000, seeds=list(range(3, 10)), figure="Claim 1, seeds 3-9"),
    "main_more2":    dict(runs=_main_more2, games=ALL_GAMES, frames=3_000_000, seeds=list(range(5, 10)), figure="Claim 1, seeds 5-9"),
    "sticky_v30":    dict(runs=_sticky_v30, games=ALL_GAMES, frames=3_000_000, seeds=[0, 1, 2], figure="Claim 5, support [-10, 30]"),
    "probe_hl":      dict(runs=_probe_hl, games=TWO_GAMES, frames=3_000_000, seeds=[0, 1, 2], figure="Claim 6, classification probe"),
    "huber":         dict(runs=_huber, games=ALL_GAMES, frames=3_000_000, seeds=[0, 1, 2], figure="Extension 4: Huber"),
    "sigma_abs":     dict(runs=_sigma_abs, games=["space_invaders"], frames=2_000_000, seeds=[0, 1, 2], figure="Extension 3: sigma in value units"),
    "trunc":         dict(runs=_trunc, games=ALL_GAMES, frames=3_000_000, seeds=[0, 1, 2], figure="time-limit bootstrapping"),
    "noise_v30":     dict(runs=_noise_v30, games=ALL_GAMES, frames=3_000_000, seeds=[0, 1, 2], figure="Extension 1, support [-10, 30]"),
    "noise_unif":    dict(runs=_noise_unif, games=ALL_GAMES, frames=3_000_000, seeds=[0, 1, 2], figure="Extension 1, paper's noise"),
    "noise_unif_wide": dict(runs=_noise_unif_wide, games=ALL_GAMES, frames=3_000_000, seeds=[0, 1, 2], figure="Extension 1, support shifted by the noise mean"),
    "envctl":        dict(runs=_envctl, games=["space_invaders"], frames=3_000_000, seeds=[0, 1, 2], figure="environment-version control"),
})
