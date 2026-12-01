# Stop Regressing on MinAtar: a reproduction

A scaled-down reproduction of **Farebrother et al., *Stop Regressing: Training Value Functions via Classification for Scalable Deep RL*, ICML 2024** ([arXiv:2403.03950](https://arxiv.org/abs/2403.03950)), for the CMP5103 semester project.

The paper trains value functions with a **classification** loss instead of mean-squared-error regression: the network outputs a histogram over value bins and is trained with cross-entropy towards a Gaussian-smoothed target (**HL-Gauss**). We re-implement DQN with five value losses in JAX and test the paper's main claims on the four MinAtar games available in gymnax.

Report page: `https://aliyahyavi.github.io/hl-gauss-reproduction/`

## Claims tested

| # | Claim | Paper | Suite |
|---|---|---|---|
| 1 | HL-Gauss beats MSE, Two-Hot and C51 in online DQN | Fig. 4 (left) | `main` |
| 2 | A softmax head trained with MSE gives no gain; the cross-entropy loss is what matters | Fig. 11 | `softmax`, `control` |
| 3 | A wide range of σ/ζ beats Two-Hot; the best σ/ζ does not depend on the number of bins | Fig. 13 | `sigma` |
| 4 | HL-Gauss beats MSE under stochastic dynamics (sticky actions), not on deterministic games | Fig. 15 | `sticky_off` |
| E | Extension: robustness to reward noise in *online* RL (the paper tests it only offline) | — (Fig. 14 is offline) | `noise` |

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
  run.py          run suites or a single configuration
  plot.py         all figures and the results table
tests/test_losses.py
notebooks/colab_run.ipynb   the notebook used to produce every result
results/        saved runs (.npz, one per game × config, 3 seeds each)
figures/        figures used on the report page
```

## Reproduce it yourself

**Google Colab (what we used):** open `notebooks/colab_run.ipynb` in Colab, choose a T4 GPU runtime and run all cells.

**Locally:**
```bash
pip install -r requirements.txt          # for an NVIDIA GPU install jax[cuda12] instead of jax
python tests/test_losses.py
python scripts/run.py --suite main                       # claim 1
python scripts/run.py --suite control softmax sticky_off # claims 2 and 4
python scripts/run.py --suite sigma                      # claim 3
python scripts/run.py --suite noise                      # extension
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
| Value range | [-10, 100] | **changed**, paper: [-10, 10] |
| Sticky actions | 0.25 | paper |
| Seeds | 3 | course minimum |

## Implementation notes

1. MinAtar rewards are not clipped and returns are larger than in Atari, so the value range is [-10, 100] instead of [-10, 10].
2. Targets outside the support are clipped to it before building HL-Gauss / Two-Hot targets.
3. HL-Gauss uses bin *edges* to integrate the Gaussian and renormalises the mass inside the support; all categorical heads read out the value at the bin *centers*.
4. Bootstrapping uses the target network's greedy action (plain DQN, not Double DQN) for every loss.
5. Time-limit truncations are treated as terminal states.
6. gymnax has no MinAtar Seaquest, so we use 4 of the 5 MinAtar games.
7. Sticky actions are implemented by our own wrapper; any sticky option in the base environment is switched off.
8. The score of a run is the mean training return over the last 10% of frames, averaged per seed; we report mean ± std over seeds.

## Reference code

No official implementation of the paper was used.

## License

MIT
