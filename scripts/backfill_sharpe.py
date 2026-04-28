"""Backfill real Sharpe metrics into existing run train logs.

Usage
-----
python scripts/backfill_sharpe.py --runs race_safe race_balanced race_aggressive
python scripts/backfill_sharpe.py --runs race_safe --episodes 10 --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from envs.portfolio_gym import PortfolioEnv
from agents.ppo_agent import load_ppo
from agents.sac_agent import load_sac


RUNS_DIR = ROOT / "experiments" / "runs"
CKPT_DIR = ROOT / "experiments" / "checkpoints"
DEFAULT_ENV_CFG = ROOT / "configs" / "env_config.yaml"


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _infer_algo(records: list[dict]) -> str:
    for rec in reversed(records):
        algo = str(rec.get("algo") or "").strip().lower()
        if algo in {"sac", "ppo"}:
            return algo
    return "sac"


def _infer_total_steps(records: list[dict]) -> int:
    for rec in reversed(records):
        step = rec.get("step")
        if isinstance(step, int):
            return step
    return 1_000_000


def _resolve_model_path(run_id: str) -> Path:
    final_zip = CKPT_DIR / run_id / "final.zip"
    if final_zip.exists():
        return final_zip
    candidates = sorted((CKPT_DIR / run_id).glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"No model zip found for run '{run_id}' in {CKPT_DIR / run_id}")


def _resolve_env_config(run_id: str, override: str | None) -> Path:
    if override:
        p = Path(override)
        return p if p.is_absolute() else ROOT / p
    specific = ROOT / "configs" / f"env_config_{run_id}.yaml"
    if specific.exists():
        return specific
    rid = run_id.lower()
    if "race_aggressive" in rid:
        p = ROOT / "configs" / "env_config_race_aggressive.yaml"
        if p.exists():
            return p
    if "race_balanced" in rid:
        p = ROOT / "configs" / "env_config_race_balanced.yaml"
        if p.exists():
            return p
    if "race_safe" in rid:
        p = ROOT / "configs" / "env_config_race_safe.yaml"
        if p.exists():
            return p
    return DEFAULT_ENV_CFG


def _evaluate_model(agent, env: PortfolioEnv, n_episodes: int) -> dict:
    rewards, calmars, cagrs, maxdds, sharpes = [], [], [], [], []
    weight_rows: list[np.ndarray] = []
    turnovers: list[float] = []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        ep_reward = 0.0
        ep_info: dict = {}
        while not done:
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += float(reward)
            done = bool(terminated or truncated)
            ep_info = info
            if "weights" in info:
                weight_rows.append(np.asarray(info["weights"], dtype=np.float64))
            if "step_turnover" in info:
                turnovers.append(float(info["step_turnover"]))

        rewards.append(ep_reward)
        calmars.append(float(ep_info.get("calmar", 0.0)))
        cagrs.append(float(ep_info.get("cagr", 0.0)))
        maxdds.append(float(ep_info.get("max_drawdown", 0.0)))
        s = ep_info.get("sharpe")
        sharpes.append(float(s) if s is not None else np.nan)

    sh = np.asarray(sharpes, dtype=np.float64)
    sh_valid = np.isfinite(sh)
    sh_mean = float(np.mean(sh[sh_valid])) if sh_valid.any() else None
    sh_std = float(np.std(sh[sh_valid])) if sh_valid.any() else None
    mean_w = np.mean(np.asarray(weight_rows, dtype=np.float64), axis=0).tolist() if weight_rows else []

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_calmar": float(np.mean(calmars)),
        "std_calmar": float(np.std(calmars)),
        "mean_cagr": float(np.mean(cagrs)),
        "std_cagr": float(np.std(cagrs)),
        "mean_maxdd": float(np.mean(maxdds)),
        "std_maxdd": float(np.std(maxdds)),
        "mean_sharpe": sh_mean,
        "std_sharpe": sh_std,
        "mean_sharpe_episode": sh_mean,
        "std_sharpe_episode": sh_std,
        "mean_sharpe_tick_rolling": sh_mean,
        "std_sharpe_tick_rolling": sh_std,
        "sharpe_valid_episodes": int(sh_valid.sum()),
        "mean_weights": mean_w,
        "mean_step_turnover": float(np.mean(turnovers)) if turnovers else 0.0,
        "tickers": list(env.sim.tickers),
    }


def backfill_run(run_id: str, env_config: str | None, episodes: int, dry_run: bool) -> dict:
    log_path = RUNS_DIR / run_id / "train_log.jsonl"
    if not log_path.exists():
        raise FileNotFoundError(f"Run log not found: {log_path}")

    records = _read_jsonl(log_path)
    algo = _infer_algo(records)
    step = _infer_total_steps(records)

    model_path = _resolve_model_path(run_id)
    env_cfg_path = _resolve_env_config(run_id, env_config)

    env = PortfolioEnv.from_config(str(env_cfg_path), episode_region="test")
    try:
        if algo == "ppo":
            agent = load_ppo(model_path, env)
        else:
            agent = load_sac(model_path, env)
        metrics = _evaluate_model(agent, env, n_episodes=episodes)
    finally:
        try:
            env.close()
        except Exception:
            pass

    record = {
        "event": "eval",
        "backfill_sharpe": True,
        "step": int(step),
        "total_steps": int(step),
        "algo": algo.upper(),
        "pct_complete": 100.0,
        "eval_test": metrics,
        "eval_train": None,
        "mean_reward": round(metrics["mean_reward"], 4),
        "std_reward": round(metrics["std_reward"], 4),
        "mean_calmar": round(metrics["mean_calmar"], 4),
        "std_calmar": round(metrics["std_calmar"], 4),
        "mean_cagr": round(metrics["mean_cagr"], 4),
        "std_cagr": round(metrics["std_cagr"], 4),
        "mean_maxdd": round(metrics["mean_maxdd"], 4),
        "std_maxdd": round(metrics["std_maxdd"], 4),
        "mean_sharpe": None if metrics["mean_sharpe"] is None else round(metrics["mean_sharpe"], 4),
        "std_sharpe": None if metrics["std_sharpe"] is None else round(metrics["std_sharpe"], 4),
        "mean_sharpe_episode": None if metrics["mean_sharpe_episode"] is None else round(metrics["mean_sharpe_episode"], 4),
        "std_sharpe_episode": None if metrics["std_sharpe_episode"] is None else round(metrics["std_sharpe_episode"], 4),
        "mean_sharpe_tick_rolling": None if metrics["mean_sharpe_tick_rolling"] is None else round(metrics["mean_sharpe_tick_rolling"], 4),
        "std_sharpe_tick_rolling": None if metrics["std_sharpe_tick_rolling"] is None else round(metrics["std_sharpe_tick_rolling"], 4),
        "sharpe_valid_episodes": int(metrics["sharpe_valid_episodes"]),
        "parallel_envs": next((int(r.get("parallel_envs")) for r in records if isinstance(r.get("parallel_envs"), int)), 1),
        "run_id": run_id,
        "ts": datetime.now(timezone.utc).isoformat(),
        "note": f"backfilled from {model_path.relative_to(ROOT)} using {episodes} deterministic episodes",
    }

    if not dry_run:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "run_id": run_id,
        "algo": algo,
        "model_path": str(model_path),
        "env_config": str(env_cfg_path),
        "episodes": episodes,
        "mean_sharpe": metrics["mean_sharpe"],
        "sharpe_valid_episodes": metrics["sharpe_valid_episodes"],
        "log_path": str(log_path),
        "dry_run": dry_run,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill true Sharpe into run train_log.jsonl without retraining")
    parser.add_argument("--runs", nargs="+", required=True, help="Run IDs, e.g. race_safe race_balanced race_aggressive")
    parser.add_argument("--episodes", type=int, default=5, help="Deterministic episodes used for backfill eval")
    parser.add_argument("--env-config", default=None, help="Optional override env config path for all runs")
    parser.add_argument("--dry-run", action="store_true", help="Compute and print only, do not append to logs")
    args = parser.parse_args()

    for run_id in args.runs:
        try:
            out = backfill_run(run_id=run_id, env_config=args.env_config, episodes=max(1, args.episodes), dry_run=args.dry_run)
            ms = out["mean_sharpe"]
            sharpe_text = "None" if ms is None else f"{ms:.4f}"
            print(f"[OK] {run_id}: sharpe={sharpe_text} valid_eps={out['sharpe_valid_episodes']} dry_run={out['dry_run']}")
        except Exception as e:
            print(f"[FAIL] {run_id}: {e}")


if __name__ == "__main__":
    main()

