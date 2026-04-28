"""PPO Agent using stable-baselines3.

Wraps SB3's PPO with a custom MlpPolicy architecture tuned for
portfolio management with N-Body observation inputs.

Usage
-----
from agents.ppo_agent import make_ppo, load_ppo

# Train
agent = make_ppo(env, config)
agent.learn(total_timesteps=1_000_000)
agent.save("experiments/ppo_v1/model")

# Load and run
agent = load_ppo("experiments/ppo_v1/model", env)
obs, _ = env.reset()
action, _ = agent.predict(obs, deterministic=True)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

try:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import (
        BaseCallback,
        CallbackList,
        CheckpointCallback,
        EvalCallback,
    )
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv
except ImportError as e:
    raise ImportError(f"Install stable-baselines3: pip install stable-baselines3  ({e})")

from envs.portfolio_gym import PortfolioEnv
from agents.callbacks import PortfolioMetricsCallback, TRAIN_LOG


# ── Default hyperparameters ────────────────────────────────────────────────────

PPO_DEFAULTS: dict[str, Any] = {
    "learning_rate": 3e-4,
    "n_steps": 2048,           # steps per rollout per env
    "batch_size": 256,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "policy_kwargs": {
        "net_arch": [256, 256, 128],   # MLP layers
        "activation_fn": "tanh",
    },
    "verbose": 1,
    "tensorboard_log": "experiments/tensorboard/",
    "device": "auto",           # "cuda" / "cpu" / "auto"
}


# ── Custom callback for Calmar tracking ────────────────────────────────────────


class CalmarCallback(BaseCallback):
    """Log rolling Calmar from episode infos to TensorBoard."""

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._episode_calmars: list[float] = []
        self._episode_cagrs: list[float] = []
        self._episode_dds: list[float] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "calmar" in info:
                self._episode_calmars.append(info["calmar"])
                self._episode_cagrs.append(info.get("cagr", 0.0))
                self._episode_dds.append(info.get("max_drawdown", 0.0))
        if self._episode_calmars:
            self.logger.record("portfolio/calmar", float(np.mean(self._episode_calmars[-20:])))
            self.logger.record("portfolio/cagr", float(np.mean(self._episode_cagrs[-20:])))
            self.logger.record("portfolio/max_dd", float(np.mean(self._episode_dds[-20:])))
        return True


# ── Factory functions ──────────────────────────────────────────────────────────


def _resolve_activation(name: str):
    import torch.nn as nn

    return {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU}.get(name, nn.Tanh)


def _wrap_env_for_sb3(env):
    if isinstance(env, VecEnv):
        return env
    return Monitor(env)


def make_ppo(env: PortfolioEnv, config: dict | None = None) -> PPO:
    """Create a PPO agent with the given config (merged with defaults).

    Parameters
    ----------
    env    : PortfolioEnv (already wrapped with Monitor if needed)
    config : dict of PPO hyperparameters (overrides PPO_DEFAULTS)

    Returns
    -------
    PPO instance ready for .learn()
    """
    cfg = {**PPO_DEFAULTS}
    if config:
        cfg.update(config)

    # Resolve activation function string → torch.nn class.
    pk = dict(cfg.get("policy_kwargs", {}))
    if "activation_fn" in pk and isinstance(pk["activation_fn"], str):
        pk["activation_fn"] = _resolve_activation(pk["activation_fn"])
    cfg["policy_kwargs"] = pk

    monitored = _wrap_env_for_sb3(env)

    return PPO(
        policy="MlpPolicy",
        env=monitored,
        learning_rate=cfg["learning_rate"],
        n_steps=cfg["n_steps"],
        batch_size=cfg["batch_size"],
        n_epochs=cfg["n_epochs"],
        gamma=cfg["gamma"],
        gae_lambda=cfg["gae_lambda"],
        clip_range=cfg["clip_range"],
        ent_coef=cfg["ent_coef"],
        vf_coef=cfg["vf_coef"],
        max_grad_norm=cfg["max_grad_norm"],
        policy_kwargs=cfg["policy_kwargs"],
        verbose=cfg.get("verbose", 1),
        tensorboard_log=cfg.get("tensorboard_log"),
        device=cfg.get("device", "auto"),
    )


def make_ppo_from_config(env: PortfolioEnv, rl_config_path: str | Path) -> PPO:
    """Load PPO config from rl_config.yaml and build agent."""
    path = Path(rl_config_path)
    cfg = {}
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        cfg = loaded.get("ppo", {})
    return make_ppo(env, cfg)


def load_ppo(model_path: str | Path, env: PortfolioEnv) -> PPO:
    """Load a saved PPO model."""
    return PPO.load(str(model_path), env=_wrap_env_for_sb3(env))


def build_callbacks(
    eval_env: PortfolioEnv,
    save_dir: str | Path = "experiments/checkpoints/",
    eval_freq: int = 10_000,
    total_steps: int = 1_000_000,
    train_eval_env: PortfolioEnv | None = None,
    n_eval_episodes: int = 5,
    eval_ep_per_tick: int = 1,
    log_path: str | Path | None = None,
    run_id: str | None = None,
) -> CallbackList:
    """Standard callback stack: checkpoint + portfolio metrics logging."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_cb = CheckpointCallback(
        save_freq=eval_freq,
        save_path=str(save_dir),
        name_prefix="ppo_portfolio",
    )
    metrics_cb = PortfolioMetricsCallback(
        eval_env=eval_env,
        train_eval_env=train_eval_env,
        eval_freq=eval_freq,
        n_eval_ep=n_eval_episodes,
        eval_ep_per_tick=eval_ep_per_tick,
        total_steps=total_steps,
        algo="PPO",
        log_path=log_path or TRAIN_LOG,
        run_id=run_id,
        verbose=1,
    )
    calmar_cb = CalmarCallback()
    return CallbackList([checkpoint_cb, metrics_cb, calmar_cb])
