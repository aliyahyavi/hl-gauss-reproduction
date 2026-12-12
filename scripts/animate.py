"""Animated GIF of the predicted value histogram of a fixed start state during training.

  python scripts/animate.py --results results --out figures/value_hist.gif

Uses the `hist` diagnostic logged every 50k frames (runs with diagnostics: main seeds 3-4).
"""
import argparse
import glob
import io
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

COLORS = {"hl_gauss": "#d62728", "two_hot": "#1f77b4", "c51": "#2ca02c"}
LABELS = {"hl_gauss": "HL-Gauss", "two_hot": "Two-Hot", "c51": "C51"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--game", default="breakout")
    p.add_argument("--out", default="figures/value_hist.gif")
    a = p.parse_args()
    runs = {}
    for t in COLORS:
        for f in glob.glob(os.path.join(a.results, "main*", f"{a.game}__{t}.npz")):
            d = np.load(f)
            if "hist" in d:
                runs[t] = (d["hist"][0], json.loads(str(d["config"])), d["frames"], d["v0"][0])
    if not runs:
        raise SystemExit("no runs with the 'hist' diagnostic found")
    frames = []
    n = min(r[0].shape[0] for r in runs.values())
    for i in range(n):
        fig, axes = plt.subplots(1, len(runs), figsize=(4 * len(runs), 2.8), sharey=True)
        for ax, (t, (h, cfg, fr, v0)) in zip(np.atleast_1d(axes), runs.items()):
            K = h.shape[1]
            edges = np.linspace(cfg["v_min"], cfg["v_max"], K + 1)
            centers = (edges[:-1] + edges[1:]) / 2
            ax.bar(centers, h[i], width=edges[1] - edges[0], color=COLORS[t])
            ax.axvline(v0[i], color="k", ls="--", lw=1)
            ax.set_title(f"{LABELS[t]}: value {v0[i]:.1f}", fontsize=10)
            ax.set_xlim(cfg["v_min"], cfg["v_max"])
            ax.set_ylim(0, 1)
            ax.set_xlabel("value")
        fig.suptitle(f"{a.game}: predicted value histogram of a fixed start state, {fr[i]/1e6:.2f}M frames", fontsize=10)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=80)
        plt.close(fig)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=150, loop=0)
    print("wrote", a.out, len(frames), "frames")


if __name__ == "__main__":
    main()
