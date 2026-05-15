"""Train a Gymnasium/SB3 PPO agent on the IEEE 39-bus load-shedding task.

This repeats the README's IEEE39 load-shedding experiment with the newest
environment API and a modern PyTorch RL implementation.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "rlgc-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path("/tmp") / "rlgc-cache"))

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed


REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_DIR = REPO_ROOT / "src" / "environments"
if str(ENV_DIR) not in sys.path:
    sys.path.insert(0, str(ENV_DIR))

from PowerDynSimEnvDef_v8 import PowerDynSimEnv  # noqa: E402


def build_env(port: int, seed: int, log_dir: Path | None = None) -> Monitor:
    case_files = [
        REPO_ROOT / "testData" / "IEEE39" / "IEEE39bus_multiloads_xfmr4_smallX_v30.raw",
        REPO_ROOT / "testData" / "IEEE39" / "IEEE39bus_3AC.dyr",
    ]
    env = PowerDynSimEnv(
        [str(path) for path in case_files],
        str(REPO_ROOT / "testData" / "IEEE39" / "json" / "IEEE39_dyn_config.json"),
        str(REPO_ROOT / "testData" / "IEEE39" / "json" / "IEEE39_RL_loadShedding_3motor_continuous.json"),
        str(REPO_ROOT / "lib" / "RLGCJavaServer1.0.0_rc.jar"),
        server_port_num=port,
        verbose=0,
    )
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return Monitor(env, filename=str(log_dir) if log_dir is not None else None)


def evaluate_policy(model: PPO, env: Monitor, episodes: int) -> list[float]:
    rewards = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += float(reward)
            done = terminated or truncated
        rewards.append(episode_reward)
    return rewards


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-timesteps", type=int, default=5_000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--java-port", type=int, default=25034)
    parser.add_argument("--eval-java-port", type=int, default=25035)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--n-steps", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--check-env", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "gymnasium_ppo_runs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_random_seed(args.seed)

    run_name = (
        f"ieee39_ppo_seed{args.seed}_steps{args.total_timesteps}"
        f"_lr{args.learning_rate:g}"
    )
    run_dir = args.output_dir / run_name
    model_dir = run_dir / "models"
    log_dir = run_dir / "logs"
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    train_env = build_env(args.java_port, args.seed, log_dir / "train_monitor.csv")
    eval_env = build_env(args.eval_java_port, args.seed + 1, log_dir / "eval_monitor.csv")

    try:
        if args.check_env:
            check_env(train_env.unwrapped, warn=True)

        callbacks = [
            CheckpointCallback(
                save_freq=max(args.n_steps, 1_000),
                save_path=str(model_dir / "checkpoints"),
                name_prefix="ppo_ieee39",
            ),
            EvalCallback(
                eval_env,
                best_model_save_path=str(model_dir / "best"),
                log_path=str(log_dir / "eval"),
                eval_freq=max(args.n_steps, 1_000),
                n_eval_episodes=max(args.eval_episodes, 1),
                deterministic=True,
            ),
        ]

        model = PPO(
            "MlpPolicy",
            train_env,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            gamma=args.gamma,
            seed=args.seed,
            verbose=1,
            device="cpu",
            tensorboard_log=str(log_dir / "tensorboard"),
            policy_kwargs={"net_arch": [256, 256]},
        )

        start = time.time()
        model.learn(total_timesteps=args.total_timesteps, callback=callbacks)
        elapsed = time.time() - start

        final_model_path = model_dir / "final_model"
        model.save(final_model_path)

        rewards = evaluate_policy(model, eval_env, args.eval_episodes)
        np.save(log_dir / "eval_episode_rewards.npy", np.array(rewards, dtype=np.float32))
        print(f"Saved model: {final_model_path}.zip")
        print(f"Eval rewards: {rewards}")
        print(f"Mean eval reward: {np.mean(rewards):.3f}")
        print(f"Total running time: {elapsed:.1f} seconds")
    finally:
        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
