# Stop Regressing on MinAtar: a reproduction

A scaled-down reproduction of **Farebrother et al., *Stop Regressing: Training Value Functions via Classification for Scalable Deep RL*, ICML 2024** ([arXiv:2403.03950](https://arxiv.org/abs/2403.03950)), for the CMP5103 semester project. The report is [`report/report.pdf`](report/report.pdf).

The paper trains value functions with a **classification** loss instead of mean-squared-error regression: the network outputs a histogram over value bins and is trained with cross-entropy towards a Gaussian-smoothed target (**HL-Gauss**). This repository re-implements DQN with five value losses in JAX and tests seven claims of the paper on MinAtar (Breakout, Asterix, Freeway, Space Invaders) and CIFAR-10: 167 runs, 36.5 GPU-hours.

## Results at a glance

| # | Claim | Paper | Verdict | Figure |
|---|---|---|---|---|
| 1 | HL-Gauss beats MSE, Two-Hot and C51 | Fig. 4 | Partly | `fig4_v30.png`, `fig4_curves.png` |
| 2 | Larger networks help HL-Gauss but not MSE | Fig. 5/6 | Partly | `fig5_scaling.png` |
| 3 | The gain comes from the cross-entropy loss, not the softmax head | Fig. 11 | Reproduced | `fig11_softmax.png` |
| 4 | Many σ/ζ beat Two-Hot; best σ/ζ independent of the bin count | Fig. 13 | Partly | `fig13_sigma.png` |
| 5 | HL-Gauss helps under stochastic dynamics only | Fig. 15 | Not reproduced | `fig15_sticky.png` |
| 6 | Classification losses learn better representations | Fig. 16 | Not reproduced | `fig16_probe.png` |
| 7 | Classification losses keep plasticity on non-stationary targets | Fig. 17 | Partly | `fig17_cifar.png` |
| E1 | Beyond the paper: reward noise in *online* RL | – | – | `ext1_reward_noise.png` |
| E2 | Beyond the paper: sensitivity to the value support | – | – | `ext2_value_range.png`, `diag_value_hist.png` |

### Animation: a classification head starts in the middle of its support

![value histogram over training](figures/value_hist.gif)

The predicted value histogram of one fixed start state of Breakout during training (support [-10, 100], 51 bins). Every classification head starts near 45, the middle of the support, while the true value is about 5, and needs 0.15–0.65M of the 3M frames to come down. This is Extension 2 of the report.

## Repository layout

```
hlgauss/
  losses.py         support; HL-Gauss, Two-Hot and C51 targets; cross-entropy
  networks.py       MinAtar Q-network: torso (conv 16 + dense 128, scalable) + scalar or histogram head
  envs.py           gymnax MinAtar + sticky-action wrapper
  buffer.py         circular replay buffer in JAX arrays
  dqn.py            DQN loop (jit + scan, vmap over seeds), diagnostics, linear probe; Config = all hyperparameters
  experiments.py    every experiment as a named suite
scripts/
  setup_env.py              installs flax/optax/gymnax matching the GPU build of JAX (Colab, Kaggle)
  run.py                    runs suites (or --smoke: every suite for 100k frames)
  cifar_nonstationary.py    paper Fig. 17 on CIFAR-10
  plot.py                   every result figure and results_table.md
  method_figures.py         the teaching figures of Section 2 (m1–m5)
  animate.py                figures/value_hist.gif
tests/test_losses.py        checks of the target constructions
notebooks/                  colab_run.ipynb, kaggle_A/B/C.ipynb: the notebooks that produced the results
results/<suite>/            one .npz per game x configuration (all seeds), see below
figures/                    every figure of the report
report/report.tex, .pdf     the report
```

## Setup

**Google Colab or Kaggle (what I used, free T4 GPUs).** Open a notebook from `notebooks/`, choose a GPU (Kaggle: *GPU T4 x2*, Internet on) and run it. The first cell clones this repository and runs `scripts/setup_env.py`, which keeps the platform's own GPU JAX and installs Flax, Optax and **gymnax 1.1.0** to match.

**Locally (Linux with an NVIDIA GPU):**
```bash
git clone https://github.com/aliyahyavi/hl-gauss-reproduction.git
cd hl-gauss-reproduction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt "jax[cuda13]==0.11.1"   # pinned versions; or jax[cuda12]
python tests/test_losses.py
python tests/test_env.py      # the environment wrapper keeps gymnax's time limits
```
Without a GPU, `pip install jax` instead of `jax[cuda12]`; everything runs, but much more slowly. Versions used for the results (see `requirements.txt` and `results/environment.txt`): jax 0.11.1 (CUDA 13 plugin), flax 0.12.12, optax 0.2.9, gymnax 1.1.0, numpy 2.1.3, Python 3.13.16.

**The gymnax version matters.** With an older gymnax, Space Invaders scores were 23–57% lower for the same code (report, Section 6, `diag_env_version.png`). Use 1.1.0 to reproduce the numbers in the report.

## Reproducing the report

Every number and figure in the report comes from the files in `results/` through `scripts/plot.py`. To regenerate the figures from the saved results (CPU, a minute):
```bash
python scripts/plot.py --results results --figures figures
python scripts/method_figures.py --figures figures
python scripts/animate.py --results results --out figures/value_hist.gif
```

To re-run the experiments (GPU hours on one T4 in brackets; seeds run in parallel on the GPU):

| Report | Command | Time |
|---|---|---|
| check that everything runs | `python scripts/run.py --suite all --smoke --out /tmp/smoke` | 0.5 h |
| Claim 1 | `python scripts/run.py --suite main main_more control main_v30` | 6.4 h |
| Claim 2 | `python scripts/run.py --suite scaling` | 10.7 h |
| Claim 3 | `python scripts/run.py --suite softmax control` | 1.1 h |
| Claim 4 | `python scripts/run.py --suite sigma` | 3.0 h |
| Claim 5 | `python scripts/run.py --suite sticky_off` | 1.1 h |
| Claim 6 | `python scripts/run.py --suite probe` | 1.3 h |
| Claim 7 | `python scripts/cifar_nonstationary.py --seeds 10 --out results/cifar` | 4.3 h per loss |
| Extension 1 | `python scripts/run.py --suite noise` | 3.2 h |
| Extension 2 | `python scripts/run.py --suite vrange` (plus `main`, `main_v30`) | 1.1 h |

`main` (seeds 0–2) and `main_more` (seeds 3–4, with diagnostics) are merged into one 5-seed result by `plot.py`. `results/main_colab` is the first run of `main` with an older gymnax, kept only for the version comparison. Finished runs are skipped, so an interrupted command can be restarted. The suites and their settings are defined in `hlgauss/experiments.py`; all hyperparameters are in `Config` in `hlgauss/dqn.py`.

## Result files

`results/<suite>/<game>__<tag>.npz`, one per configuration, all seeds together. Arrays have shape `(seeds, checkpoints)`, one checkpoint every 50k frames: `ret` (mean training return of the episodes finished in that interval), `loss`, `q` (mean predicted Q of the batch), and for runs with diagnostics `gnorm` (gradient norm), `dead` (fraction of dead hidden units), `hist` and `v0` (predicted value histogram and value of a fixed start state). `config` holds the full configuration as JSON. The score of a run is the mean of `ret` over the last 10% of training.

## Hyperparameters

| Setting | Value | Source |
|---|---|---|
| Frames per run | 3M (σ sweep 2M, linear probe 1.5M) | scaled down from 200M |
| Parallel environments | 4 (one gradient step every 4 frames) | Atari DQN |
| Replay buffer / batch | 100k / 32 | MinAtar DQN / paper |
| Discount γ | 0.99 | paper |
| Target network update | every 1000 updates | my choice |
| ε-greedy | 1.0 → 0.01 over 250k frames, learning starts at 20k | Dopamine |
| Optimiser, classification losses | Adam, lr 2.5e-4, eps 3.125e-4 | paper |
| Optimiser, MSE | Adam, lr 6.25e-5, eps 1.5e-4 (control: 2.5e-4) | paper |
| Bins / σ/ζ | 51 / 0.75 | paper |
| Value support | [-10, 100] (`main`), [-10, 30] (`main_v30`, `sigma`, `scaling`, `probe`) | changed; paper: [-10, 10] |
| Sticky actions | 0.25 | paper |
| Seeds | 5 (main), 3 (others), 3–10 (CIFAR) | paper: 5 |

Implementation details that the paper does not specify are listed in Section 3 of the report.

## AI use

AI assistance (Claude, Anthropic) was used for this project; see the AI Use Declaration in Section 7 of the report.

## License

MIT
