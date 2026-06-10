# PPO CartPole Baseline Design

## Goal

Create the smallest complete reinforcement learning experiment that can be
trained, evaluated, reproduced, and reviewed from the portfolio repository.

## Components

1. `train.py` owns environment creation, reproducibility, PPO configuration,
   TensorBoard logging, model checkpoints, and a post-training evaluation.
2. `evaluate.py` loads a saved model in a fresh process and produces compact
   JSON metrics.
3. Generated models and logs remain server-side under `artifacts/`; a small
   baseline metrics JSON is committed as evidence.

## Verification

- Import and syntax checks must pass in the SB3 overlay environment.
- A 50,000-step baseline run must finish successfully.
- Independent evaluation must load the saved checkpoint.
- The committed result must report the mean, standard deviation, minimum, and
  maximum reward across multiple episodes.
- The final commit must be pushed from the cloud server to GitHub.
