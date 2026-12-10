"""Run one or more experiment suites, or a single custom run.

Examples
  python scripts/run.py --suite main
  python scripts/run.py --suite sigma --games breakout --frames 1000000
  python scripts/run.py --suite all --smoke --out /tmp/smoke      # quick check of every suite
  python scripts/run.py --single --game breakout --loss hl_gauss --frames 200000
"""
import argparse
import dataclasses
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hlgauss.dqn import LOSSES, Config, params_path, run_experiment  # noqa: E402
from hlgauss.experiments import SUITES  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", nargs="+", default=None, help="suite names, or 'all'")
    p.add_argument("--single", action="store_true", help="one run from the flags below")
    p.add_argument("--smoke", action="store_true",
                   help="tiny version of each suite (1 game, 100k frames) to catch errors fast")
    p.add_argument("--games", nargs="+", default=None)
    p.add_argument("--game", default="breakout")
    p.add_argument("--loss", default="hl_gauss", choices=LOSSES)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--frames", type=int, default=None)
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--learning-starts", type=int, default=None)
    p.add_argument("--out", default="results")
    a = p.parse_args()

    base = {}
    if a.log_every:
        base["log_every_frames"] = a.log_every
    if a.learning_starts:
        base["learning_starts"] = a.learning_starts
    if a.smoke:
        base.update(log_every_frames=50_000, learning_starts=10_000)

    if a.single:
        cfg = Config(game=a.game, loss=a.loss, total_frames=a.frames or 3_000_000, **base)
        os.makedirs(os.path.join(a.out, "single"), exist_ok=True)
        path = os.path.join(a.out, "single", f"{a.game}__{a.loss}.npz")
        run_experiment(cfg, a.seeds or [0, 1, 2], path)
        print("saved", path)
        return

    suites = a.suite or ["main"]
    if suites == ["all"]:
        suites = list(SUITES)
    for suite in suites:
        s = SUITES[suite]
        games = a.games or (s["games"][:1] if a.smoke else s["games"])
        seeds = a.seeds or ([0, 1] if a.smoke else s["seeds"])
        runs = s["runs"]()
        if a.smoke:  # first and last config only (+ the probe that matches the first)
            pick = [runs[0], runs[-1]] if len(runs) > 1 else runs
            if "_probe_of" in pick[-1][1]:
                pick[-1] = next(r for r in runs if r[1].get("_probe_of") == runs[0][0])
            runs = pick
        os.makedirs(os.path.join(a.out, suite), exist_ok=True)
        print(f"== suite '{suite}' ({s['figure']}): {len(runs)} configs x {len(games)} games, seeds {seeds}",
              flush=True)
        for game in games:
            for tag, overrides in runs:
                overrides = dict(overrides)
                path = os.path.join(a.out, suite, f"{game}__{tag}.npz")
                if os.path.exists(path):
                    print("skip (exists)", path)
                    continue
                if "_probe_of" in overrides:
                    src = os.path.join(a.out, suite, f"{game}__{overrides.pop('_probe_of')}.npz")
                    overrides["probe_source"] = params_path(src)
                frames = overrides.pop("total_frames", None) or s["frames"]
                if a.frames:
                    frames = a.frames
                if a.smoke:
                    frames = 100_000
                cfg = dataclasses.replace(Config(game=game, total_frames=frames), **overrides, **base)
                run_experiment(cfg, seeds, path)
                print("saved", path, flush=True)


if __name__ == "__main__":
    main()
