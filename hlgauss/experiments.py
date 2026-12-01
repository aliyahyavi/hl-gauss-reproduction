"""Named experiment suites. Each maps to one claim (figure) of the paper.

A suite is a list of (tag, config overrides). Every run is saved to
<out>/<suite>/<game>__<tag>.npz and skipped if that file already exists,
so an interrupted Colab session can simply be restarted.
"""
ALL_GAMES = ["breakout", "asterix", "freeway", "space_invaders"]


def _suite_main():
    return [(loss, dict(loss=loss)) for loss in ("mse", "hl_gauss", "two_hot", "c51")]


def _suite_control():
    # MSE with the *same* optimiser as the cross-entropy methods: rules out
    # that HL-Gauss wins only because of its larger learning rate.
    return [("mse_lr2.5e-4", dict(loss="mse", lr=2.5e-4, adam_eps=3.125e-4))]


def _suite_softmax():
    return [("mse_softmax", dict(loss="mse_softmax"))]


def _suite_sticky_off():
    return [(f"{l}_sticky0", dict(loss=l, sticky_prob=0.0)) for l in ("mse", "hl_gauss")]


def _suite_sigma():
    runs = []
    for bins in (21, 51, 101):
        runs.append((f"two_hot_b{bins}", dict(loss="two_hot", num_bins=bins)))
        for ratio in (0.25, 0.5, 0.75, 1.25, 2.0):
            runs.append((f"hl_gauss_b{bins}_s{ratio}",
                         dict(loss="hl_gauss", num_bins=bins, sigma_ratio=ratio)))
    return runs


def _suite_noise():
    return [(f"{l}_noise{s}", dict(loss=l, reward_noise=s))
            for s in (0.1, 0.3, 1.0) for l in ("mse", "hl_gauss")]


SUITES = {
    # name: (runs, default games, default frames, paper figure)
    "main": (_suite_main, ALL_GAMES, 3_000_000, "Fig. 4 (left)"),
    "control": (_suite_control, ALL_GAMES, 3_000_000, "fairness control"),
    "softmax": (_suite_softmax, ALL_GAMES, 3_000_000, "Fig. 11"),
    "sticky_off": (_suite_sticky_off, ALL_GAMES, 3_000_000, "Fig. 15"),
    "sigma": (_suite_sigma, ["breakout", "space_invaders"], 2_000_000, "Fig. 13"),
    "noise": (_suite_noise, ALL_GAMES, 3_000_000, "extension: online reward noise"),
}
