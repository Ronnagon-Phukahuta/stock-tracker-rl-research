"""SAC Agent using stable-baselines3.

SAC (Soft Actor-Critic) is often superior to PPO for continuous action spaces
like portfolio weight allocation. Uses entropy regularisation to encourage
exploration while maintaining good sample efficiency.

Usage
-----
from agents.sac_agent import make_sac, load_sac

agent = make_sac(env, config)
agent.learn(total_timesteps=500_000)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

try:
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import (
        CallbackList,
        CheckpointCallback,
        EvalCallback,
    )
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import VecEnv
except ImportError as e:
    raise ImportError(f"Install stable-baselines3: pip install stable-baselines3  ({e})")

from envs.portfolio_gym import PortfolioEnv
from agents.callbacks import PortfolioMetricsCallback, TRAIN_LOG


SAC_DEFAULTS: dict[str, Any] = {
    "learning_rate": 3e-4,
    "buffer_size": 1_000_000,
    "learning_starts": 1_000,
    "batch_size": 256,
    "tau": 0.005,
    "gamma": 0.99,
    "train_freq": 1,
    "gradient_steps": 1,
    "ent_coef": "auto",             # automatic entropy tuning
    "target_entropy": "auto",
    "use_sde": False,               # State-Dependent Exploration (try True for smoother policies)
    "policy_kwargs": {
        "net_arch": [256, 256],
        "activation_fn": "relu",
    },
    "verbose": 1,
    "tensorboard_log": "experiments/tensorboard/",
    "device": "auto",
}


def _resolve_activation(name: str):
    import torch.nn as nn

    return {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU}.get(name, nn.ReLU)


def _wrap_env_for_sb3(env):
    if isinstance(env, VecEnv):
        return env
    return Monitor(env)


def make_sac(env: PortfolioEnv, config: dict | None = None) -> SAC:
    """Create a SAC agent.

    SAC is recommended when:
    - The action space is continuous (portfolio weights ✓)
    - Sample efficiency matters (SAC is more sample-efficient than PPO)
    - You have GPU available for replay buffer operations
    """
    cfg = {**SAC_DEFAULTS}
    if config:
        cfg.update(config)

    pk = dict(cfg.get("policy_kwargs", {}))
    if "activation_fn" in pk and isinstance(pk["activation_fn"], str):
        pk["activation_fn"] = _resolve_activation(pk["activation_fn"])
    cfg["policy_kwargs"] = pk

    return SAC(
        policy="MlpPolicy",
        env=_wrap_env_for_sb3(env),
        learning_rate=cfg["learning_rate"],
        buffer_size=cfg["buffer_size"],
        learning_starts=cfg["learning_starts"],
        batch_size=cfg["batch_size"],
        tau=cfg["tau"],
        gamma=cfg["gamma"],
        train_freq=cfg["train_freq"],
        gradient_steps=cfg["gradient_steps"],
        ent_coef=cfg["ent_coef"],
        target_entropy=cfg["target_entropy"],
        use_sde=cfg.get("use_sde", False),
        policy_kwargs=cfg["policy_kwargs"],
        verbose=cfg.get("verbose", 1),
        tensorboard_log=cfg.get("tensorboard_log"),
        device=cfg.get("device", "auto"),
    )


def make_sac_from_config(env: PortfolioEnv, rl_config_path: str | Path) -> SAC:
    path = Path(rl_config_path)
    cfg = {}
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        cfg = loaded.get("sac", {})
    return make_sac(env, cfg)


def load_sac(model_path: str | Path, env: PortfolioEnv) -> SAC:
    return SAC.load(str(model_path), env=_wrap_env_for_sb3(env))


def build_callbacks(
    eval_env: PortfolioEnv,
    save_dir: str | Path = "experiments/checkpoints/",
    eval_freq: int = 5_000,
    total_steps: int = 1_000_000,
    train_eval_env: PortfolioEnv | None = None,
    n_eval_episodes: int = 5,
    eval_ep_per_tick: int = 1,
    log_path: str | Path | None = None,
    run_id: str | None = None,
) -> CallbackList:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_cb = CheckpointCallback(
        save_freq=eval_freq,
        save_path=str(save_dir),
        name_prefix="sac_portfolio",
    )
    metrics_cb = PortfolioMetricsCallback(
        eval_env=eval_env,
        train_eval_env=train_eval_env,
        eval_freq=eval_freq,
        n_eval_ep=n_eval_episodes,
        eval_ep_per_tick=eval_ep_per_tick,
        total_steps=total_steps,
        algo="SAC",
        log_path=log_path or TRAIN_LOG,
        run_id=run_id,
        verbose=1,
    )
    return CallbackList([checkpoint_cb, metrics_cb])
