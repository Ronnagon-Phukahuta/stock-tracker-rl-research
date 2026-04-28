"""Custom SB3 callbacks for RL portfolio training.

PortfolioMetricsCallback
  Runs deterministic evaluation on test (OOS) and optionally train (IS) envs,
  logs mean/std metrics, weight distribution, and turnover to train_log.jsonl.
"""

from __future__ import annotations

from collections import deque
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import VecEnv
except ImportError:
    raise ImportError("pip install stable-baselines3")


TRAIN_LOG = Path("experiments/train_log.jsonl")

BASELINE = {
    "calmar": 1.2829,
    "cagr": 0.138,
    "max_dd": -0.107,
}


def _nanmean(v: np.ndarray) -> float | None:
    if v.size == 0:
        return None
    mask = np.isfinite(v)
    if not mask.any():
        return None
    return float(np.mean(v[mask]))


def _nanstd(v: np.ndarray) -> float | None:
    if v.size == 0:
        return None
    mask = np.isfinite(v)
    if not mask.any():
        return None
    return float(np.std(v[mask]))


def _round_or_none(v: float | None, ndigits: int = 4):
    if v is None:
        return None
    if not np.isfinite(v):
        return None
    return round(float(v), ndigits)


def _summarize_eval_episodes(env, model, n_episodes: int) -> dict:
    rewards, calmars, cagrs, maxdds, sharpes = [], [], [], [], []
    weight_rows: list[np.ndarray] = []
    turnovers: list[float] = []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        ep_reward = 0.0
        ep_info: dict = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += float(reward)
            done = terminated or truncated
            ep_info = info
            if "weights" in info:
                weight_rows.append(np.asarray(info["weights"], dtype=np.float64))
            if "step_turnover" in info:
                turnovers.append(float(info["step_turnover"]))
        rewards.append(ep_reward)
        calmars.append(ep_info.get("calmar", 0.0))
        cagrs.append(ep_info.get("cagr", 0.0))
        maxdds.append(ep_info.get("max_drawdown", 0.0))
        s = ep_info.get("sharpe", None)
        sharpes.append(float(s) if s is not None else np.nan)

    mean_w = np.mean(weight_rows, axis=0).tolist() if weight_rows else []
    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_calmar": float(np.mean(calmars)),
        "std_calmar": float(np.std(calmars)),
        "mean_cagr": float(np.mean(cagrs)),
        "std_cagr": float(np.std(cagrs)),
        "mean_maxdd": float(np.mean(maxdds)),
        "std_maxdd": float(np.std(maxdds)),
        "mean_sharpe": _nanmean(np.asarray(sharpes, dtype=np.float64)),
        "std_sharpe": _nanstd(np.asarray(sharpes, dtype=np.float64)),
        "sharpe_valid_episodes": int(np.isfinite(np.asarray(sharpes, dtype=np.float64)).sum()),
        "mean_sharpe_episode": _nanmean(np.asarray(sharpes, dtype=np.float64)),
        "std_sharpe_episode": _nanstd(np.asarray(sharpes, dtype=np.float64)),
        "mean_sharpe_tick_rolling": None,
        "std_sharpe_tick_rolling": None,
        "mean_weights": mean_w,
        "mean_step_turnover": float(np.mean(turnovers)) if turnovers else 0.0,
        "tickers": list(env.sim.tickers),
    }


def _run_one_eval_episode(env, model) -> dict:
    """Run exactly one deterministic eval episode (lower per-tick blocking)."""
    obs, _ = env.reset()
    done = False
    ep_reward = 0.0
    ep_info: dict = {}
    weight_rows: list[np.ndarray] = []
    turnovers: list[float] = []
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        ep_reward += float(reward)
        done = terminated or truncated
        ep_info = info
        if "weights" in info:
            weight_rows.append(np.asarray(info["weights"], dtype=np.float64))
        if "step_turnover" in info:
            turnovers.append(float(info["step_turnover"]))

    return {
        "reward": float(ep_reward),
        "calmar": float(ep_info.get("calmar", 0.0)),
        "cagr": float(ep_info.get("cagr", 0.0)),
        "maxdd": float(ep_info.get("max_drawdown", 0.0)),
        "sharpe": float(ep_info["sharpe"]) if ep_info.get("sharpe") is not None else np.nan,
        "mean_weights": np.mean(weight_rows, axis=0).astype(np.float64) if weight_rows else None,
        "mean_turnover": float(np.mean(turnovers)) if turnovers else 0.0,
    }


class PortfolioMetricsCallback(BaseCallback):
    """Periodic evaluation: OOS (test) + optional IS (train) metrics to JSONL."""

    def __init__(
        self,
        eval_env,
        eval_freq: int = 20_000,
        n_eval_ep: int = 5,
        eval_ep_per_tick: int = 1,
        total_steps: int = 1_000_000,
        algo: str = "SAC",
        log_path: Path | str = TRAIN_LOG,
        train_eval_env=None,
        run_id: str | None = None,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.eval_env = eval_env
        self.train_eval_env = train_eval_env
        self.eval_freq = eval_freq
        self.n_eval_ep = n_eval_ep
        self.eval_ep_per_tick = max(1, int(eval_ep_per_tick))
        self.total_steps = total_steps
        self.algo = algo
        self.log_path = Path(log_path)
        self.run_id = run_id
        self._start_time = time.time()
        self._best_calmar_oos = -np.inf
        self._parallel_envs = 1
        self._buf_test = self._new_eval_buffer()
        self._buf_train = self._new_eval_buffer()
        self._tick_sharpe_test = deque(maxlen=10)
        self._tick_sharpe_train = deque(maxlen=10)
        self._last_eval_step = 0

    def _new_eval_buffer(self) -> dict:
        w = int(max(1, self.n_eval_ep))
        return {
            "reward": deque(maxlen=w),
            "calmar": deque(maxlen=w),
            "cagr": deque(maxlen=w),
            "maxdd": deque(maxlen=w),
            "sharpe": deque(maxlen=w),
            "weights": deque(maxlen=w),
            "turnover": deque(maxlen=w),
        }

    def _append_episode_metrics(self, buf: dict, ep: dict) -> None:
        buf["reward"].append(float(ep["reward"]))
        buf["calmar"].append(float(ep["calmar"]))
        buf["cagr"].append(float(ep["cagr"]))
        buf["maxdd"].append(float(ep["maxdd"]))
        s = ep.get("sharpe", np.nan)
        buf["sharpe"].append(float(s) if s is not None else np.nan)
        if ep.get("mean_weights") is not None:
            buf["weights"].append(np.asarray(ep["mean_weights"], dtype=np.float64))
        buf["turnover"].append(float(ep.get("mean_turnover", 0.0)))

    def _aggregate_buffer(self, buf: dict, tickers: list[str]) -> dict:
        rewards = np.asarray(list(buf["reward"]), dtype=np.float64)
        calmars = np.asarray(list(buf["calmar"]), dtype=np.float64)
        cagrs = np.asarray(list(buf["cagr"]), dtype=np.float64)
        maxdds = np.asarray(list(buf["maxdd"]), dtype=np.float64)
        sharpes = np.asarray(list(buf["sharpe"]), dtype=np.float64)
        turns = np.asarray(list(buf["turnover"]), dtype=np.float64)
        wrows = list(buf["weights"])
        mean_w = np.mean(np.stack(wrows, axis=0), axis=0).tolist() if wrows else []
        mean_sh = _nanmean(sharpes)
        std_sh = _nanstd(sharpes)
        valid_sh = int(np.isfinite(sharpes).sum())
        return {
            "mean_reward": float(rewards.mean()) if rewards.size else 0.0,
            "std_reward": float(rewards.std()) if rewards.size else 0.0,
            "mean_calmar": float(calmars.mean()) if calmars.size else 0.0,
            "std_calmar": float(calmars.std()) if calmars.size else 0.0,
            "mean_cagr": float(cagrs.mean()) if cagrs.size else 0.0,
            "std_cagr": float(cagrs.std()) if cagrs.size else 0.0,
            "mean_maxdd": float(maxdds.mean()) if maxdds.size else 0.0,
            "std_maxdd": float(maxdds.std()) if maxdds.size else 0.0,
            "mean_sharpe": mean_sh,
            "std_sharpe": std_sh,
            "sharpe_valid_episodes": valid_sh,
            "mean_sharpe_episode": mean_sh,
            "std_sharpe_episode": std_sh,
            "mean_sharpe_tick_rolling": None,
            "std_sharpe_tick_rolling": None,
            "mean_weights": mean_w,
            "mean_step_turnover": float(turns.mean()) if turns.size else 0.0,
            "tickers": tickers,
        }

    def _detect_num_training_envs(self) -> int:
        """1 for single Monitor env; N for DummyVecEnv/SubprocVecEnv (rollout workers)."""
        try:
            e = self.training_env
            for _ in range(10):
                if e is None:
                    return 1
                if isinstance(e, VecEnv):
                    return int(e.num_envs)
                e = getattr(e, "env", None)
            return 1
        except Exception:
            return 1

    def _on_training_start(self) -> None:
        self._parallel_envs = self._detect_num_training_envs()
        self._start_time = time.time()
        self._last_eval_step = 0
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._write(
            {
                "event": "start",
                "step": 0,
                "total_steps": self.total_steps,
                "algo": self.algo,
                "pct_complete": 0.0,
                "has_train_eval": self.train_eval_env is not None,
                "parallel_envs": self._parallel_envs,
            }
        )

    def _on_step(self) -> bool:
        # Schedule eval by actual environment timesteps (VecEnv-safe),
        # not callback call count. This keeps cadence stable with n_envs > 1.
        if (self.num_timesteps - self._last_eval_step) < self.eval_freq:
            return True
        self._last_eval_step = self.num_timesteps

        for _ in range(self.eval_ep_per_tick):
            ep = _run_one_eval_episode(self.eval_env, self.model)
            self._append_episode_metrics(self._buf_test, ep)
        metrics_test = self._aggregate_buffer(self._buf_test, list(self.eval_env.sim.tickers))
        if metrics_test.get("mean_sharpe_episode") is not None:
            self._tick_sharpe_test.append(float(metrics_test["mean_sharpe_episode"]))
        t_sh = np.asarray(list(self._tick_sharpe_test), dtype=np.float64)
        metrics_test["mean_sharpe_tick_rolling"] = _nanmean(t_sh)
        metrics_test["std_sharpe_tick_rolling"] = _nanstd(t_sh)
        metrics_train = None
        if self.train_eval_env is not None:
            for _ in range(self.eval_ep_per_tick):
                ep = _run_one_eval_episode(self.train_eval_env, self.model)
                self._append_episode_metrics(self._buf_train, ep)
            metrics_train = self._aggregate_buffer(
                self._buf_train, list(self.train_eval_env.sim.tickers)
            )
            if metrics_train.get("mean_sharpe_episode") is not None:
                self._tick_sharpe_train.append(float(metrics_train["mean_sharpe_episode"]))
            tr_sh = np.asarray(list(self._tick_sharpe_train), dtype=np.float64)
            metrics_train["mean_sharpe_tick_rolling"] = _nanmean(tr_sh)
            metrics_train["std_sharpe_tick_rolling"] = _nanstd(tr_sh)

        elapsed = time.time() - self._start_time
        step = self.num_timesteps
        pct = min(step / max(self.total_steps, 1) * 100, 100.0)
        eta_sec = (elapsed / max(pct, 0.1)) * (100 - pct) if pct > 0 else None

        calmar_oos = metrics_test["mean_calmar"]
        if calmar_oos > self._best_calmar_oos:
            self._best_calmar_oos = calmar_oos

        record = {
            "event": "eval",
            "step": step,
            "total_steps": self.total_steps,
            "algo": self.algo,
            "pct_complete": round(pct, 2),
            "elapsed_sec": round(elapsed, 1),
            "eta_sec": round(eta_sec, 0) if eta_sec is not None else None,
            "eval_test": metrics_test,
            "eval_train": metrics_train,
            "mean_reward": round(metrics_test["mean_reward"], 4),
            "std_reward": round(metrics_test["std_reward"], 4),
            "mean_calmar": round(calmar_oos, 4),
            "std_calmar": round(metrics_test["std_calmar"], 4),
            "mean_cagr": round(metrics_test["mean_cagr"], 4),
            "std_cagr": round(metrics_test["std_cagr"], 4),
            "mean_maxdd": round(metrics_test["mean_maxdd"], 4),
            "std_maxdd": round(metrics_test["std_maxdd"], 4),
            "mean_sharpe": _round_or_none(metrics_test.get("mean_sharpe"), 4),
            "std_sharpe": _round_or_none(metrics_test.get("std_sharpe"), 4),
            "mean_sharpe_episode": _round_or_none(metrics_test.get("mean_sharpe_episode"), 4),
            "std_sharpe_episode": _round_or_none(metrics_test.get("std_sharpe_episode"), 4),
            "mean_sharpe_tick_rolling": _round_or_none(metrics_test.get("mean_sharpe_tick_rolling"), 4),
            "std_sharpe_tick_rolling": _round_or_none(metrics_test.get("std_sharpe_tick_rolling"), 4),
            "sharpe_valid_episodes": int(metrics_test.get("sharpe_valid_episodes") or 0),
            "best_calmar": round(self._best_calmar_oos, 4),
            "beats_baseline": calmar_oos > BASELINE["calmar"],
            "ts": datetime.now(timezone.utc).isoformat(),
            "parallel_envs": self._parallel_envs,
        }
        self._write(record)

        if self.verbose >= 1:
            beat = "BEAT" if record["beats_baseline"] else "..."
            line = (
                f"[Eval {step:>8,}] OOS Calmar={calmar_oos:.3f}+-{metrics_test['std_calmar']:.3f} "
                f"CAGR={metrics_test['mean_cagr']*100:.1f}% | {beat} baseline={BASELINE['calmar']} ({pct:.1f}%)"
            )
            if metrics_train:
                line += (
                    f"  |  IS Calmar={metrics_train['mean_calmar']:.3f}+-{metrics_train['std_calmar']:.3f}"
                )
            print(line)

        return True

    def _on_training_end(self) -> None:
        metrics_test = _summarize_eval_episodes(self.eval_env, self.model, self.n_eval_ep)
        metrics_train = None
        if self.train_eval_env is not None:
            metrics_train = _summarize_eval_episodes(
                self.train_eval_env, self.model, self.n_eval_ep
            )
        elapsed = time.time() - self._start_time
        self._write(
            {
                "event": "end",
                "step": self.num_timesteps,
                "total_steps": self.total_steps,
                "algo": self.algo,
                "pct_complete": 100.0,
                "elapsed_sec": round(elapsed, 1),
                "eta_sec": 0,
                "eval_test": metrics_test,
                "eval_train": metrics_train,
                "mean_reward": round(metrics_test["mean_reward"], 4),
                "std_reward": round(metrics_test["std_reward"], 4),
                "mean_calmar": round(metrics_test["mean_calmar"], 4),
                "std_calmar": round(metrics_test["std_calmar"], 4),
                "mean_cagr": round(metrics_test["mean_cagr"], 4),
                "mean_maxdd": round(metrics_test["mean_maxdd"], 4),
                "mean_sharpe": _round_or_none(metrics_test.get("mean_sharpe"), 4),
                "mean_sharpe_episode": _round_or_none(metrics_test.get("mean_sharpe_episode"), 4),
                "mean_sharpe_tick_rolling": _round_or_none(metrics_test.get("mean_sharpe_tick_rolling"), 4),
                "sharpe_valid_episodes": int(metrics_test.get("sharpe_valid_episodes") or 0),
                "best_calmar": round(self._best_calmar_oos, 4),
                "beats_baseline": metrics_test["mean_calmar"] > BASELINE["calmar"],
                "ts": datetime.now(timezone.utc).isoformat(),
                "parallel_envs": self._parallel_envs,
            }
        )

    def _write(self, record: dict) -> None:
        rec = dict(record)
        if self.run_id and "run_id" not in rec:
            rec["run_id"] = self.run_id
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
