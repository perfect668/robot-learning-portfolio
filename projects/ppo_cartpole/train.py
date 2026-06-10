import argparse
import json
import platform
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed


PROJECT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an SB3 PPO agent on CartPole-v1."
    )
    parser.add_argument("--total-timesteps", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--run-name",
        default=None,
        help="Run directory name. Defaults to a timestamped name.",
    )
    return parser.parse_args()


def make_env(seed: int) -> Monitor:
    env = Monitor(gym.make("CartPole-v1"))
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


def main() -> None:
    args = parse_args()
    run_name = args.run_name or datetime.now().strftime("ppo_%Y%m%d_%H%M%S")
    run_dir = PROJECT_DIR / "artifacts" / run_name
    tensorboard_dir = run_dir / "tensorboard"
    model_dir = run_dir / "models"
    eval_dir = run_dir / "eval"
    for directory in (tensorboard_dir, model_dir, eval_dir):
        directory.mkdir(parents=True, exist_ok=True)

    set_random_seed(args.seed)
    train_env = make_env(args.seed)
    eval_env = make_env(args.seed + 1)

    hyperparameters = {
        "policy": "MlpPolicy",
        "learning_rate": 3e-4,
        "n_steps": 1024,
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "total_timesteps": args.total_timesteps,
        "seed": args.seed,
        "device": "cpu",
    }

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=hyperparameters["learning_rate"],
        n_steps=hyperparameters["n_steps"],
        batch_size=hyperparameters["batch_size"],
        n_epochs=hyperparameters["n_epochs"],
        gamma=hyperparameters["gamma"],
        gae_lambda=hyperparameters["gae_lambda"],
        clip_range=hyperparameters["clip_range"],
        tensorboard_log=str(tensorboard_dir),
        seed=args.seed,
        verbose=1,
        device=hyperparameters["device"],
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(model_dir),
        log_path=str(eval_dir),
        eval_freq=5_000,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    model.learn(
        total_timesteps=args.total_timesteps,
        callback=eval_callback,
        tb_log_name=run_name,
    )

    final_model_path = model_dir / "final_model"
    model.save(final_model_path)

    episode_rewards, episode_lengths = evaluate_policy(
        model,
        eval_env,
        n_eval_episodes=20,
        deterministic=True,
        return_episode_rewards=True,
    )
    summary = {
        "run_name": run_name,
        "environment": "CartPole-v1",
        "hyperparameters": hyperparameters,
        "evaluation": {
            "episodes": len(episode_rewards),
            "mean_reward": float(np.mean(episode_rewards)),
            "std_reward": float(np.std(episode_rewards)),
            "min_reward": float(np.min(episode_rewards)),
            "max_reward": float(np.max(episode_rewards)),
            "mean_episode_length": float(np.mean(episode_lengths)),
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "stable_baselines3": sb3.__version__,
            "gymnasium": gym.__version__,
        },
        "model_path": str(final_model_path.with_suffix(".zip")),
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    train_env.close()
    eval_env.close()

    print("\nTraining complete")
    print(f"Model: {summary['model_path']}")
    print(f"Summary: {summary_path}")
    print(
        "Evaluation: "
        f"{summary['evaluation']['mean_reward']:.2f} "
        f"+/- {summary['evaluation']['std_reward']:.2f}"
    )


if __name__ == "__main__":
    main()
