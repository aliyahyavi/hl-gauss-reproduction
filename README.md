# Stop Regressing on MinAtar: a reproduction

A scaled-down reproduction of **Farebrother et al., *Stop Regressing: Training Value Functions via Classification for Scalable Deep RL*, ICML 2024** ([arXiv:2403.03950](https://arxiv.org/abs/2403.03950)), for the CMP5103 semester project.

The paper trains value functions with a **classification** loss instead of mean-squared-error regression: the network outputs a histogram over value bins and is trained with cross-entropy towards a Gaussian-smoothed target (**HL-Gauss**). We re-implement DQN with five value losses in JAX and test the paper's main claims on the four MinAtar games available in gymnax.

Report page: `https://aliyahyavi.github.io/hl-gauss-reproduction/`

## Claims tested

| # | Claim | Paper | Suite |
|---|---|---|---|
| 1 | HL-Gauss beats MSE, Two-Hot and C51 in online DQN | Fig. 4 (left) | `main`, `main_more`, `main_v30` |
| 2 | Bigger networks help HL-Gauss but not MSE | Fig. 5 / 6 | `scaling` |
| 3 | A softmax head trained with MSE gives no gain; the cross-entropy loss is what matters | Fig. 11 | `softmax`, `control` |
| 4 | A wide range of σ/ζ beats Two-Hot; the best σ/ζ does not depend on the number of bins | Fig. 13 | `sigma` |
| 5 | HL-Gauss beats MSE under stochastic dynamics (sticky actions), not on deterministic games | Fig. 15 | `sticky_off` |
| 6 | Classification losses learn better representations (linear probe) | Fig. 16 | `probe` |
| 7 | Classification losses keep plasticity under non-stationary targets (CIFAR-10) | Fig. 17 | `cifar_nonstationary.py` |
| E1 | Extension: robustness to reward noise in *online* RL (the paper tests it only offline, Fig. 14) | — | `noise` |
| E2 | Extension: sensitivity to the value range of the support | — | `vrange` |

## Repository layout

```
hlgauss/
  losses.py       support, HL-Gauss / Two-Hot / C51 targets, cross-entropy
  networks.py     MinAtar Q-network (conv 16 → dense 128 → scalar or histogram head)
  envs.py         gymnax MinAtar + our sticky-action wrapper
  buffer.py       circular replay buffer in JAX arrays
  dqn.py          DQN training loop (jit + vmap over seeds), Config with all hyperparameters
  experiments.py  experiment suites, one per tested claim
scripts/
  run.py                 run suites (or --smoke for a quick check of every suite)
  cifar_nonstationary.py paper Fig. 17 (supervised, CIFAR-10)
  plot.py                all figures and the results table
tests/test_losses.py
notebooks/colab_run.ipynb   Colab: main experiment (and everything else, in order)
notebooks/kaggle_A.ipynb    Kaggle, 2x T4: control, softmax, sticky_off, vrange | noise, main_more
notebooks/kaggle_B.ipynb    Kaggle, 2x T4: sigma, CIFAR-10 | scaling, probe
results/        saved runs (.npz, one per game × config, 3 seeds each)
figures/        figures used on the report page
```

## Reproduce it yourself

**What we used:** the `main` suite ran on Google Colab (`notebooks/colab_run.ipynb`, T4 GPU); everything else ran on Kaggle (`notebooks/kaggle_A.ipynb`, `notebooks/kaggle_B.ipynb`, 2x T4, one job per GPU).

**Locally:**
```bash
pip install -U -r requirements.txt   # for an NVIDIA GPU: pip install -U "jax[cuda12]"
python tests/test_losses.py
python scripts/run.py --smoke --suite all --out /tmp/smoke   # 1-hour check that everything runs
python scripts/setup_env.py                                 # Colab/Kaggle: libraries matching the GPU JAX
python scripts/run.py --suite main main_more main_v30       # claim 1
python scripts/run.py --suite scaling                       # claim 2
python scripts/run.py --suite control softmax               # claim 3
python scripts/run.py --suite sigma                         # claim 4
python scripts/run.py --suite sticky_off                    # claim 5
python scripts/run.py --suite probe                         # claim 6
python scripts/cifar_nonstationary.py --out results/cifar   # claim 7
python scripts/run.py --suite noise vrange                  # extensions
python scripts/plot.py --results results --figures figures
```
Finished runs are skipped, so an interrupted job can be restarted with the same command.

Expected run time on a Colab T4: _to be filled in after the runs_.

## Hyperparameters

| Parameter | Value | Source |
|---|---|---|
| Frames per run | 3M (σ sweep: 2M) | scaled down from 200M |
| Parallel environments | 4 (one update per 4 frames) | Atari DQN update period |
| Replay buffer | 100k | MinAtar DQN |
| Batch size | 32 | paper |
| Discount γ | 0.99 | paper |
| Target network update | every 1000 updates (4000 frames) | MinAtar scale |
| ε-greedy | 1.0 → 0.01 over 250k frames | Dopamine |
| Learning starts | 20k frames | Dopamine |
| Optimiser (CE losses) | Adam, lr 2.5e-4, eps 3.125e-4 | paper |
| Optimiser (MSE) | Adam, lr 6.25e-5, eps 1.5e-4 | paper (DQN+Adam) |
| Bins / σ/ζ | 51 / 0.75 | paper |
| Value range | [-10, 100] (`main`), [-10, 30] (`main_v30`, `sigma`, `scaling`, `probe`) | **changed**, paper: [-10, 10] |
| Sticky actions | 0.25 | paper |
| Seeds | 3 (main: 5) | course minimum (paper: 5) |
| Width / depth (scaling) | ×1, 2, 4, 8 / 1, 2, 4 hidden layers | scaled-down Fig. 5/6 |
| Linear probe | frozen torso + linear MSE head, 1.5M frames | Fig. 16 protocol, scaled down |
| CIFAR-10 task | sin(1e5·f(x)) + b, b ∈ {0,8,16,24,32}, 5k steps each, Adam 1e-3, batch 512, [-40,40] × 101 bins, 10 seeds | paper App. B.4 (30 seeds) |

## Implementation notes

1. Value range: our first choice [-10, 100] turned out too wide (learned Q-values are 2-11, so they fall into a few bins of width 2.2); `main_v30` repeats claim 1 with [-10, 30], and the later suites (`sigma`, `scaling`, `probe`) use [-10, 30]. MinAtar rewards are not clipped and returns are larger than in Atari, so the value range is [-10, 100] instead of [-10, 10].
2. Targets outside the support are clipped to it before building HL-Gauss / Two-Hot targets.
3. HL-Gauss uses bin *edges* to integrate the Gaussian and renormalises the mass inside the support; all categorical heads read out the value at the bin *centers*.
4. Bootstrapping uses the target network's greedy action (plain DQN, not Double DQN) for every loss.
5. Time-limit truncations are treated as terminal states (newer gymnax returns terminated and truncated separately; we combine them).
6. gymnax has no MinAtar Seaquest, so we use 4 of the 5 MinAtar games.
7. Sticky actions are implemented by our own wrapper; any sticky option in the base environment is switched off.
8. Environment version: our first `main` run (Colab) used an older gymnax; all other runs use gymnax 1.1.0 (pinned in `scripts/setup_env.py`). Space Invaders scores differ clearly between the two versions, so `main` was re-run on Kaggle and the Colab run is kept separately as `results/main_colab` (figure `diag_env_version.png`).
9. CIFAR-10: the paper does not give the conv layers or σ; we use 3 conv layers + 1 dense layer and σ/ζ = 0.75.
10. Linear probe: the paper reports an optimality gap to human scores; MinAtar has no human scores, so we report the probe's return.
11. The score of a run is the mean training return over the last 10% of frames, averaged per seed; we report mean ± std over seeds.

## Reference code

No official implementation of the paper was used.

## License

MIT
