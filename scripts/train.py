"""Main GPU training loop for RL + N-Body portfolio agent.

Modes
-----
1. Direct training   : python scripts/train.py --config configs/rl_config.yaml
2. Optuna tuning     : python scripts/train.py --optuna --trials 30
3. Resume training   : python scripts/train.py --resume experiments/checkpoints/best/

Output
------
experiments/
  checkpoints/best/model.zip   — best model by eval Calmar
  tensorboard/                 — TensorBoard logs
  experiments.jsonl            — same format as stock-tracker ml_vlab
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

# Add project root to path.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from envs.portfolio_gym import PortfolioEnv
from agents.ppo_agent import (
    make_ppo,
    make_ppo_from_config,
    load_ppo,
    build_callbacks as ppo_callbacks,
)
from agents.sac_agent import (
    make_sac,
    make_sac_from_config,
    load_sac,
    build_callbacks as sac_callbacks,
)


EXPERIMENTS_LOG = ROOT / "experiments" / "experiments.jsonl"
RUNS_ROOT = ROOT / "experiments" / "runs"


# ── Helpers ───────────────────────────────────────────────────────────────────


def _load_cfg(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def _log_experiment(record: dict) -> None:
    EXPERIMENTS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with EXPERIMENTS_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _eval_agent(agent, env: PortfolioEnv, n_episodes: int = 5) -> dict:
    """Evaluate agent on env, return mean Calmar, CAGR, MaxDD."""
    calmars, cagrs, maxdds = [], [], []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        ep_info = {}
        while not done:
            action, _ = agent.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_info = info
        calmars.append(ep_info.get("calmar", 0.0))
        cagrs.append(ep_info.get("cagr", 0.0))
        maxdds.append(ep_info.get("max_drawdown", 0.0))
    return {
        "mean_calmar": float(np.mean(calmars)),
        "mean_cagr": float(np.mean(cagrs)),
        "mean_maxdd": float(np.mean(maxdds)),
        "std_calmar": float(np.std(calmars)),
    }


# ── Direct training ────────────────────────────────────────────────────────────


def train(
    rl_config: str = "configs/rl_config.yaml",
    env_config: str = "configs/env_config.yaml",
    resume: str | None = None,
    run_id: str | None = None,
) -> dict:
    cfg = _load_cfg(rl_config)
    algo = cfg.get("algorithm", "sac").lower()
    total_timesteps = int(cfg.get("total_timesteps", 1_000_000))
    eval_freq = int(cfg.get("eval_freq", 20_000))
    eval_n_episodes = int(cfg.get("eval_n_episodes", 5))
    eval_episodes_per_tick = int(cfg.get("eval_episodes_per_tick", 1))
    eval_include_train_region = cfg.get("eval_include_train_region", True)
    n_envs = int(cfg.get("n_envs", 1))
    vec_env_type = str(cfg.get("vec_env", "subproc")).strip().lower()
    seed = cfg.get("seed")

    run_id = run_id or f"rl_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    print(f"\n{'='*70}")
    print(f"RL Portfolio Training  |  algo={algo.upper()}  |  run_id={run_id}")
    print(f"{'='*70}")

    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir = RUNS_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    run_train_log = run_dir / "train_log.jsonl"
    # Fresh log for new runs; resume appends to the same run log.
    if not resume:
        run_train_log.write_text("", encoding="utf-8")

    # Build environments (strict walk-forward: train vs held-out test dates).
    train_env_single = PortfolioEnv.from_config(env_config, episode_region="train")
    eval_env = PortfolioEnv.from_config(env_config, episode_region="test")
    train_eval_env = train_env_single if eval_include_train_region else None

    if n_envs > 1:
        def _make_env(rank: int):
            def _init():
                env = PortfolioEnv.from_config(env_config, episode_region="train")
                if seed is not None:
                    env.reset(seed=int(seed) + rank)
                return env
            return _init

        env_fns = [_make_env(i) for i in range(n_envs)]
        if vec_env_type == "dummy":
            train_env = DummyVecEnv(env_fns)
        else:
            train_env = SubprocVecEnv(env_fns)
    else:
        train_env = train_env_single

    if seed is not None:
        if n_envs > 1:
            train_env.seed(int(seed))
        else:
            train_env.reset(seed=seed)
        eval_env.reset(seed=seed + 1)

    # Build or load agent.
    if resume:
        print(f"Resuming from: {resume}")
        agent = load_ppo(resume, train_env) if algo == "ppo" else load_sac(resume, train_env)
    elif algo == "ppo":
        agent = make_ppo_from_config(train_env, rl_config)
    else:
        agent = make_sac_from_config(train_env, rl_config)

    print(f"Device: {agent.device}")
    print(f"Policy network: {agent.policy}")
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Observation dim: {train_env_single.observation_space.shape[0]}")
    print(f"Action dim: {train_env_single.action_space.shape[0]}  (assets: {train_env_single.N})")
    print(f"Train env workers: {n_envs} ({'single' if n_envs == 1 else vec_env_type})")
    print()

    # Callbacks.
    callbacks_fn = ppo_callbacks if algo == "ppo" else sac_callbacks
    callbacks = callbacks_fn(
        eval_env=eval_env,
        train_eval_env=train_eval_env,
        save_dir=cfg.get("checkpoint_dir", "experiments/checkpoints/"),
        eval_freq=eval_freq,
        n_eval_episodes=eval_n_episodes,
        eval_ep_per_tick=eval_episodes_per_tick,
        total_steps=total_timesteps,
        log_path=run_train_log,
        run_id=run_id,
    )

    # Train.
    started_at = time.time()
    agent.learn(total_timesteps=total_timesteps, callback=callbacks, reset_num_timesteps=not resume)
    elapsed = time.time() - started_at

    # Final evaluation.
    print("\nRunning final evaluation...")
    metrics = _eval_agent(agent, eval_env, n_episodes=10)
    print(f"  Mean Calmar : {metrics['mean_calmar']:.4f}")
    print(f"  Mean CAGR   : {metrics['mean_cagr'] * 100:.2f}%")
    print(f"  Mean Max DD : {metrics['mean_maxdd'] * 100:.2f}%")
    print(f"  Elapsed     : {elapsed / 60:.1f} min")

    # Save final model.
    save_path = Path(cfg.get("checkpoint_dir", "experiments/checkpoints/")) / run_id / "final"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    agent.save(str(save_path))
    print(f"\nModel saved to: {save_path}.zip")

    # Log experiment (same format as stock-tracker experiments.jsonl).
    record = {
        "run_id": run_id,
        "algorithm": algo,
        "total_timesteps": total_timesteps,
        "elapsed_seconds": round(elapsed, 1),
        "tickers": train_env_single.sim.tickers,
        "n_assets": train_env_single.N,
        "obs_dim": train_env_single.observation_space.shape[0],
        "mean_calmar": metrics["mean_calmar"],
        "mean_cagr": metrics["mean_cagr"],
        "mean_maxdd": metrics["mean_maxdd"],
        "std_calmar": metrics["std_calmar"],
        "model_path": str(save_path) + ".zip",
        "logged_at": datetime.now(timezone.utc).isoformat(),
        "source": "rl_nbody",
    }
    _log_experiment(record)

    return {**metrics, "run_id": run_id, "model_path": str(save_path) + ".zip"}


# ── Optuna hyperparameter search ──────────────────────────────────────────────


def run_optuna(
    rl_config: str = "configs/rl_config.yaml",
    env_config: str = "configs/env_config.yaml",
    n_trials: int | None = None,
) -> None:
    try:
        import optuna
    except ImportError:
        raise ImportError("pip install optuna")

    cfg = _load_cfg(rl_config)
    optuna_cfg = cfg.get("optuna", {})
    n_trials = n_trials or int(optuna_cfg.get("n_trials", 30))
    eval_ts = int(optuna_cfg.get("eval_timesteps", 200_000))
    n_eval_ep = int(optuna_cfg.get("n_eval_episodes", 5))
    study_name = str(optuna_cfg.get("study_name", "rl_nbody_portfolio"))
    storage = str(optuna_cfg.get("storage", "sqlite:///experiments/optuna_rl.db"))
    ss = optuna_cfg.get("search_space", {})

    print(f"\nOptuna: {n_trials} trials | {eval_ts:,} timesteps each | study={study_name}")

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
    )

    def objective(trial: optuna.Trial) -> float:
        # Sample hyperparameters.
        trial_cfg = {}
        for param, spec in ss.items():
            ptype = spec.get("type", "float")
            if ptype == "float":
                trial_cfg[param] = trial.suggest_float(
                    param, spec["low"], spec["high"], log=spec.get("log", False)
                )
            elif ptype == "int":
                trial_cfg[param] = trial.suggest_int(param, spec["low"], spec["high"])
            elif ptype == "categorical":
                trial_cfg[param] = trial.suggest_categorical(param, spec["choices"])

        # Build env with sampled params.
        ep_len = trial_cfg.pop("episode_length", 252)
        lam_dd = trial_cfg.pop("lambda_dd", 2.0)
        net_size = trial_cfg.pop("net_arch_size", 256)

        env_cfg_override = {
            **(_load_cfg(env_config)),
            "episode_length": ep_len,
            "lambda_dd": lam_dd,
        }
        import tempfile, os

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False, encoding="utf-8"
        ) as f:
            yaml.dump(env_cfg_override, f)
            tmp_env_cfg = f.name
        try:
            train_env = PortfolioEnv.from_config(tmp_env_cfg, episode_region="train")
            eval_env = PortfolioEnv.from_config(tmp_env_cfg, episode_region="test")
        finally:
            os.unlink(tmp_env_cfg)

        # Build agent with sampled LR/batch.
        agent_cfg = {
            **cfg.get(cfg.get("algorithm", "sac"), {}),
            **{k: v for k, v in trial_cfg.items()},
            "policy_kwargs": {"net_arch": [net_size, net_size]},
        }
        algo = cfg.get("algorithm", "sac").lower()
        agent = make_sac(train_env, agent_cfg) if algo == "sac" else make_ppo(train_env, agent_cfg)

        try:
            agent.learn(eval_ts, reset_num_timesteps=True)
            metrics = _eval_agent(agent, eval_env, n_episodes=n_eval_ep)
            calmar = metrics["mean_calmar"]
        except Exception as exc:
            print(f"Trial {trial.number} failed: {exc}")
            calmar = -999.0

        # Prune bad trials early.
        trial.report(calmar, step=1)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

        _log_experiment(
            {
                "run_id": f"optuna_trial_{trial.number}",
                "trial_number": trial.number,
                "params": trial.params,
                "mean_calmar": calmar,
                "mean_cagr": metrics.get("mean_cagr", 0.0),
                "mean_maxdd": metrics.get("mean_maxdd", 0.0),
                "study_name": study_name,
                "logged_at": datetime.now(timezone.utc).isoformat(),
                "source": "rl_nbody_optuna",
            }
        )
        return calmar

    study.optimize(objective, n_trials=n_trials)
    print(f"\nBest Calmar: {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")


# ── CLI ───────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="RL + N-Body portfolio training")
    parser.add_argument("--config", default="configs/rl_config.yaml")
    parser.add_argument("--env-config", default="configs/env_config.yaml")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--optuna", action="store_true", help="Run Optuna hyperparameter search")
    parser.add_argument("--trials", type=int, default=None, help="Number of Optuna trials")
    parser.add_argument("--run-id", default=None, help="Custom run ID")
    args = parser.parse_args()

    if args.optuna:
        run_optuna(args.config, args.env_config, n_trials=args.trials)
    else:
        result = train(args.config, args.env_config, resume=args.resume, run_id=args.run_id)
        print(f"\nDone. model_path={result['model_path']}")


if __name__ == "__main__":
    main()
