"""Run one or more experiment suites, or a single custom run.

Examples
  python scripts/run.py --suite main
  python scripts/run.py --suite sigma --games breakout --frames 1000000
  python scripts/run.py --single --game breakout --loss hl_gauss --frames 200000   # smoke test
"""
import argparse
import dataclasses
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hlgauss.dqn import LOSSES, Config, run_experiment  # noqa: E402
from hlgauss.experiments import SUITES  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", nargs="+", choices=list(SUITES), default=None)
    p.add_argument("--single", action="store_true", help="one run from the flags below")
    p.add_argument("--games", nargs="+", default=None)
    p.add_argument("--game", default="breakout")
    p.add_argument("--loss", default="hl_gauss", choices=LOSSES)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--frames", type=int, default=None)
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--learning-starts", type=int, default=None)
    p.add_argument("--out", default="results")
    a = p.parse_args()

    def base_overrides():
        o = {}
        if a.log_every:
            o["log_every_frames"] = a.log_every
        if a.learning_starts:
            o["learning_starts"] = a.learning_starts
        return o

    if a.single:
        cfg = Config(game=a.game, loss=a.loss, total_frames=a.frames or 3_000_000,
                     **base_overrides())
        os.makedirs(os.path.join(a.out, "single"), exist_ok=True)
        path = os.path.join(a.out, "single", f"{a.game}__{a.loss}.npz")
        run_experiment(cfg, a.seeds, path)
        print("saved", path)
        return

    for suite in a.suite or ["main"]:
        runs_fn, default_games, default_frames, figure = SUITES[suite]
        games = a.games or default_games
        frames = a.frames or default_frames
        os.makedirs(os.path.join(a.out, suite), exist_ok=True)
        runs = runs_fn()
        print(f"== suite '{suite}' ({figure}): {len(runs)} configs x {len(games)} games, "
              f"{frames/1e6:.1f}M frames, seeds {a.seeds}")
        for game in games:
            for tag, overrides in runs:
                path = os.path.join(a.out, suite, f"{game}__{tag}.npz")
                if os.path.exists(path):
                    print("skip (exists)", path)
                    continue
                cfg = dataclasses.replace(Config(game=game, total_frames=frames),
                                          **overrides, **base_overrides())
                run_experiment(cfg, a.seeds, path)
                print("saved", path)


if __name__ == "__main__":
    main()
