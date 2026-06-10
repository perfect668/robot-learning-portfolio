# PPO CartPole

This project is the first end-to-end reinforcement learning baseline in the
portfolio. It trains a Proximal Policy Optimization agent on `CartPole-v1`
with Stable-Baselines3.

## Learning goals

- Understand the environment-agent training loop.
- Run PPO with explicit, reproducible hyperparameters.
- Write TensorBoard logs and periodic evaluation results.
- Save a trained policy and evaluate it in a separate process.
- Keep generated artifacts out of Git while committing reproducible code and
  compact result summaries.

## Verified baseline

The baseline was trained for 50,000 environment steps with seed 42. The best
checkpoint was then loaded in a fresh Python process and evaluated for 50
episodes with seed 100.

| Metric | Result |
| --- | ---: |
| Mean reward | 499.24 |
| Standard deviation | 3.20 |
| Minimum reward | 481 |
| Maximum reward | 500 |

`CartPole-v1` ends at 500 steps, so this policy is effectively solving the
environment. Full machine-readable metrics are in
`results/baseline_metrics.json`.

## Project files

- `train.py`: creates the environments, trains PPO, logs metrics, saves the
  best/final models, and writes a JSON summary.
- `evaluate.py`: loads a saved model and reports episode reward statistics.
- `results/baseline_metrics.json`: committed result from the verified baseline
  run.

## Server environment

The commands below assume the existing server setup:

```bash
cd /root/gpufree-data/robot-learning-portfolio/projects/ppo_cartpole
PYTHON=/root/gpufree-data/sb3/bin/python-sb3
```

## Train

```bash
$PYTHON train.py \
  --total-timesteps 50000 \
  --seed 42 \
  --run-name baseline
```

Generated files are written to `artifacts/baseline/`:

- `models/best_model.zip`
- `models/final_model.zip`
- `tensorboard/`
- `eval/evaluations.npz`
- `summary.json`

CartPole uses a very small multilayer perceptron. CPU training is intentional:
the overhead of moving these tiny batches to a GPU is usually larger than the
compute saved.

## Evaluate

```bash
$PYTHON evaluate.py \
  artifacts/baseline/models/best_model.zip \
  --episodes 50 \
  --seed 100 \
  --output results/baseline_metrics.json
```

## TensorBoard

Run this on the server:

```bash
/root/gpufree-data/conda_envs/unitree_rl/bin/tensorboard \
  --logdir artifacts/baseline/tensorboard \
  --host 0.0.0.0 \
  --port 6006
```

From the local computer, create an SSH tunnel:

```bash
ssh -i ~/.ssh/codex_leo_tmp_ed25519 \
  -p 31659 \
  -L 6006:127.0.0.1:6006 \
  root@183.147.142.40
```

Then open `http://127.0.0.1:6006`.

## PPO concepts represented in the code

- The actor outputs an action distribution.
- The critic estimates the state value.
- GAE controls the bias-variance trade-off of advantage estimates.
- The clipped PPO objective limits destructive policy updates.
- Periodic deterministic evaluation is separated from stochastic training.
