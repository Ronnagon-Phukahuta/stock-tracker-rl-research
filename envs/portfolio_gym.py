"""Gymnasium wrapper around NBodyMarket for RL training.

Observation space
-----------------
Flat float32 vector combining:
  - N-Body physics features (pos, vel, forces, energies, CoM, momentum)
  - Portfolio state (current weights, cash, step return, rolling Calmar)

Action space
------------
Continuous Box(N) in [0, 1]: target portfolio weight for each asset.
Actions are normalised to sum to 1 (softmax-style) so they represent
the full portfolio allocation (no leverage, no short).

Reward
------
Step Calmar increment:
  R_t = delta_cagr_t - lambda_dd * delta_maxdd_t

Where:
  delta_cagr_t   = change in annualised portfolio return this step
  delta_maxdd_t  = change (worsening) in max drawdown this step
  lambda_dd      = drawdown penalty coefficient (from env_config.yaml)

Episode
-------
One episode = one training fold window (e.g. 12 months).
Episode ends when T steps exhausted or max_drawdown_hard is breached.

Usage
-----
import gymnasium as gym
from envs.portfolio_gym import PortfolioEnv

env = PortfolioEnv.from_config("configs/env_config.yaml")
obs, info = env.reset()
for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
"""

from __future__ import annotations

import hashlib
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    raise ImportError("Install gymnasium: pip install gymnasium")

from envs.nbody_market import CORR_WINDOW, NBodyMarket, NBodyState, load_features


# ── Config defaults ────────────────────────────────────────────────────────────

_DEFAULT_CFG = {
    "features_path": "data/features/ml_features.parquet",
    "tickers": ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"],
    "episode_length": 252,          # ~1 year of trading days
    "step_penalty": 0.0001,         # small cost per step (avoids over-trading)
    "lambda_dd": 2.0,               # drawdown penalty multiplier
    "max_drawdown_hard": -0.25,     # episode terminates if DD < this
    "initial_portfolio_value": 1.0,
    "use_gpu": None,                # auto-detect
    "reward_scale": 10.0,           # scale rewards for RL stability
    "transaction_cost": 0.0005,     # 5bps per rebalance (realistic)
    "calmar_window_days": 90,       # rolling Calmar window
    "zscore_window": 252,           # causal rolling z-score for N-Body positions
    "force_topk_neighbors": None,   # sparse N-Body: O(N*K) approximation (None = full O(N^2))
    "force_topk_recompute_every_steps": 10_000,  # dynamic graph refresh interval
    "precompute_cache_enabled": True,
    "precompute_cache_dir": "experiments/cache/precompute",
    "risk_free_rate_annual": 0.0,  # used in standard Sharpe: (mean(excess)/vol) * sqrt(252)
    "sharpe_min_days": 60,         # minimum episode days before Sharpe is considered valid
}


def _episode_start_bounds(
    sim: NBodyMarket,
    episode_length: int,
    walk_forward: dict | None,
    region: str,
) -> tuple[int, int]:
    """Inclusive [lo, hi] range for episode start index ``start_t``.

    Legacy behaviour (no walk-forward): matches
    ``randint(0, max(1, T - episode_length - 1))``.
    """
    T = sim.T
    max_start_exc = max(1, max(0, T - episode_length - 1))
    hi = max_start_exc - 1
    lo = 0

    if not walk_forward or not walk_forward.get("enabled", True):
        return lo, hi

    dates = sim._date_strs
    if len(dates) < T:
        dates = list(dates) + [dates[-1]] * (T - len(dates)) if dates else []
    elif len(dates) > T:
        dates = dates[:T]

    def first_ge(target: str) -> int:
        key = target.strip()[:10]
        for i, d in enumerate(dates):
            if str(d)[:10] >= key:
                return i
        return T - 1

    def last_le(target: str) -> int:
        key = target.strip()[:10]
        last = 0
        for i, d in enumerate(dates):
            if str(d)[:10] <= key:
                last = i
        return last

    train_end = walk_forward.get("train_end_date")
    test_start = walk_forward.get("test_start_date")

    if region == "train":
        train_start = walk_forward.get("train_start_date")
        tr_lo = first_ge(train_start) if train_start else lo
        tr_hi = last_le(train_end) - episode_length + 1 if train_end else hi
        lo = max(lo, tr_lo)
        hi = min(hi, tr_hi)
    elif region == "test":
        test_end = walk_forward.get("test_end_date")
        te_lo = first_ge(test_start) if test_start else lo
        te_hi = hi
        if test_end:
            te_hi = min(te_hi, last_le(test_end) - episode_length + 1)
        lo = max(lo, te_lo)
        hi = min(hi, te_hi)

    # Optional: skip early rows where rolling z-score still uses expanding windows (< zscore_window).
    if walk_forward:
        burn = walk_forward.get("burn_in_days")
        if burn is not None:
            lo = max(lo, int(burn))

    return lo, hi


def _rank_tickers_by_liquidity(
    prices_path: Path,
    eligible: set[str],
    rank_by: str,
    cap: int | None,
) -> list[str]:
    """Order eligible symbols by liquidity using stock_prices parquet.

    * ``dollar_volume`` — mean(price * volume) across all loaded rows (proxy for size / activity).
    * ``volume`` — mean(volume).
    * ``alphabetical`` — sorted name (legacy).
    Symbols without prices fall back to the end (sorted).
    """
    rb = (rank_by or "dollar_volume").strip().lower()
    if rb in ("alphabetical", "alpha", "sort"):
        out = sorted(eligible)
        return out[: int(cap)] if cap is not None else out

    if not prices_path.exists():
        print(f"[PortfolioEnv] {prices_path} not found — falling back to alphabetical universe order")
        out = sorted(eligible)
        return out[: int(cap)] if cap is not None else out

    sp = pl.read_parquet(prices_path)
    need = {"ticker", "volume"}
    if not need.issubset(set(sp.columns)):
        print("[PortfolioEnv] stock_prices missing ticker/volume — alphabetical fallback")
        out = sorted(eligible)
        return out[: int(cap)] if cap is not None else out

    sp = sp.filter(pl.col("ticker").is_in(list(eligible)))

    if rb in ("volume", "vol", "share_volume"):
        agg = sp.group_by("ticker").agg(pl.col("volume").cast(pl.Float64).fill_null(0).mean().alias("score"))
    else:
        # dollar_volume (default)
        if "price" not in sp.columns:
            print("[PortfolioEnv] stock_prices missing price — using volume-only rank")
            agg = sp.group_by("ticker").agg(pl.col("volume").cast(pl.Float64).fill_null(0).mean().alias("score"))
        else:
            sp = sp.with_columns(
                (
                    pl.col("price").cast(pl.Float64).fill_null(0)
                    * pl.col("volume").cast(pl.Float64).fill_null(0)
                ).alias("dv")
            )
            agg = sp.group_by("ticker").agg(pl.col("dv").mean().alias("score"))

    agg = agg.filter(pl.col("score") > 0)
    ranked = agg.sort("score", descending=True).select("ticker").to_series().to_list()

    seen: set[str] = set()
    ordered: list[str] = []
    for t in ranked:
        if t in eligible and t not in seen:
            ordered.append(t)
            seen.add(t)
    for t in sorted(eligible):
        if t not in seen:
            ordered.append(t)

    if cap is not None:
        ordered = ordered[: int(cap)]
    return ordered


# ── Gymnasium environment ──────────────────────────────────────────────────────


class PortfolioEnv(gym.Env):
    """N-Body informed portfolio management environment.

    The RL agent observes N-Body physics state + portfolio metrics and
    outputs portfolio weights to be held until the next step.

    Parameters
    ----------
    sim         : NBodyMarket instance
    episode_length  : max steps per episode
    lambda_dd   : drawdown penalty coefficient in reward
    max_drawdown_hard : terminate episode if MaxDD crosses this threshold
    transaction_cost  : fractional cost per unit of portfolio turnover
    reward_scale  : multiplier applied to raw reward for RL stability
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        sim: NBodyMarket,
        episode_length: int = 252,
        lambda_dd: float = 2.0,
        max_drawdown_hard: float = -0.25,
        transaction_cost: float = 0.0005,
        reward_scale: float = 10.0,
        step_penalty: float = 0.0001,
        calmar_window_days: int = 90,
        risk_free_rate_annual: float = 0.0,
        sharpe_min_days: int = 60,
        start_t_lo: int | None = None,
        start_t_hi: int | None = None,
    ) -> None:
        super().__init__()
        self.sim = sim
        self.N = sim.N
        self.episode_length = episode_length
        self.lambda_dd = lambda_dd
        self.max_drawdown_hard = max_drawdown_hard
        self.transaction_cost = transaction_cost
        self.reward_scale = reward_scale
        self.step_penalty = step_penalty
        self.calmar_window_days = calmar_window_days
        self.risk_free_rate_annual = float(risk_free_rate_annual)
        self.sharpe_min_days = int(max(2, sharpe_min_days))

        if start_t_lo is None or start_t_hi is None:
            lo, hi = _episode_start_bounds(sim, episode_length, None, "train")
        else:
            lo, hi = start_t_lo, start_t_hi
        self._start_t_lo = int(lo)
        self._start_t_hi = int(hi)

        # ── Spaces ──────────────────────────────────────────────────────────
        # Physics obs + portfolio state (weights N, value, maxDD, calmar, step_return)
        n_portfolio_features = self.N + 4   # weights + value + maxdd + calmar + step_ret
        obs_size = sim.obs_dim + n_portfolio_features
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(obs_size,), dtype=np.float32
        )

        # Actions: target weights in [0, 1], softmax-normalised inside step().
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.N,), dtype=np.float32
        )

        # ── Internal state ───────────────────────────────────────────────────
        self._nbody_state: NBodyState | None = None
        self._portfolio_value: float = 1.0
        self._peak_value: float = 1.0
        self._max_drawdown: float = 0.0
        self._weights: np.ndarray = np.ones(self.N, dtype=np.float32) / self.N
        self._step_count: int = 0
        self._start_t: int = 0
        self._returns_history: list[float] = []
        self._step_ret_last: float = 0.0
        self._roll_returns: deque[float] = deque(maxlen=self.calmar_window_days)
        self._roll_equity: float = 1.0
        self._roll_calmar: float = 0.0

    # ── Gymnasium API ──────────────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        # Sample start_t within configured calendar range (walk-forward train/test).
        if options and "start_t" in options:
            start_t = int(options["start_t"])
        else:
            lo, hi = self._start_t_lo, self._start_t_hi
            if hi < lo:
                raise RuntimeError(
                    f"Invalid episode start range [{lo}, {hi}]. "
                    "Check walk_forward dates and episode_length."
                )
            start_t = int(self.np_random.integers(lo, hi + 1))

        self._start_t = start_t
        self._nbody_state = self.sim.reset(t=start_t)
        self._portfolio_value = 1.0
        self._peak_value = 1.0
        self._max_drawdown = 0.0
        self._weights = np.ones(self.N, dtype=np.float32) / self.N
        self._step_count = 0
        self._returns_history = []
        self._step_ret_last = 0.0
        self._roll_returns.clear()
        self._roll_equity = 1.0
        self._roll_calmar = 0.0

        obs = self._get_obs()
        info = {"start_t": start_t, "n_assets": self.N}
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert self._nbody_state is not None, "Call reset() before step()."

        # 1. Normalise action → target weights (softmax-style).
        action = np.clip(action, 0.0, None)
        total = action.sum()
        target_weights = action / (total if total > 1e-9 else 1.0)

        # 2. Transaction cost = sum(|delta_weight|) * cost_rate.
        turnover = float(np.abs(target_weights - self._weights).sum())
        tc_cost = turnover * self.transaction_cost

        # 3. Advance N-Body simulation + apply new mass in one pass (no double force compute).
        state_prev = self._nbody_state
        self._nbody_state = self.sim.step_with_mass(
            state_prev, next_weights=target_weights, dt=1.0
        )
        self._weights = target_weights.copy()

        # 4. Compute step portfolio return using actual 1-day returns from features.
        #    N-Body physics are used for observations only; P&L uses real market data.
        asset_returns = self.sim.actual_returns_at(self._nbody_state.t)   # (N,)
        step_return = float((target_weights * asset_returns).sum()) - tc_cost

        # 5. Update portfolio value and drawdown.
        self._portfolio_value *= (1.0 + step_return)
        self._portfolio_value = max(self._portfolio_value, 1e-6)
        if self._portfolio_value > self._peak_value:
            self._peak_value = self._portfolio_value
        dd = (self._portfolio_value - self._peak_value) / self._peak_value
        self._max_drawdown = min(self._max_drawdown, dd)

        self._returns_history.append(step_return)
        self._step_ret_last = step_return
        self._update_rolling_calmar(step_return)
        self._step_count += 1

        # 6. Compute reward: Calmar-style.
        #    reward = step_return - lambda_dd * max(0, dd_worsening) - step_penalty
        dd_worsening = max(0.0, -dd + max(0.0, -self._max_drawdown))
        raw_reward = step_return - self.lambda_dd * dd_worsening - self.step_penalty
        reward = float(raw_reward * self.reward_scale)

        # 7. Check termination.
        terminated = bool(dd < self.max_drawdown_hard)
        truncated = bool(self._step_count >= self.episode_length)
        if self._nbody_state.t >= self.sim.T - 1:
            truncated = True

        obs = self._get_obs()
        info = self._episode_info(step_return, dd, terminated)
        info["weights"] = self._weights.astype(np.float32).tolist()
        info["step_turnover"] = turnover
        return obs, reward, terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        physics = self.sim.physics_obs(self._nbody_state)
        rolling_calmar = self._roll_calmar
        portfolio_tail = np.array(
            [self._portfolio_value, self._max_drawdown, rolling_calmar, self._step_ret_last],
            dtype=np.float32,
        )
        portfolio_features = np.concatenate([self._weights, portfolio_tail]).astype(np.float32)
        obs = np.concatenate([physics, portfolio_features]).astype(np.float32)
        return np.clip(obs, -10.0, 10.0)

    def _update_rolling_calmar(self, step_return: float) -> None:
        """Incremental rolling-calmar update with vectorized drawdown refresh."""
        old = self._roll_returns[0] if len(self._roll_returns) == self._roll_returns.maxlen else None
        self._roll_returns.append(float(step_return))

        if old is not None:
            self._roll_equity /= max(1.0 + float(old), 1e-9)
        self._roll_equity *= max(1.0 + float(step_return), 1e-9)
        self._roll_equity = max(self._roll_equity, 1e-9)

        n = len(self._roll_returns)
        if n < 5:
            self._roll_calmar = 0.0
            return

        r = np.fromiter(self._roll_returns, dtype=np.float32, count=n)
        eq = np.cumprod(1.0 + r, dtype=np.float64)
        peaks = np.maximum.accumulate(eq)
        dd = (eq - peaks) / np.maximum(peaks, 1e-9)
        max_dd = float(np.min(dd)) if dd.size else 0.0
        cagr = (self._roll_equity ** (252.0 / n) - 1.0) if n > 0 else 0.0
        self._roll_calmar = (
            float(cagr / max(abs(max_dd), 1e-6)) if max_dd < 0.0 else 0.0
        )

    def _episode_info(self, step_return: float, dd: float, terminated: bool) -> dict:
        n = len(self._returns_history)
        cagr = (self._portfolio_value ** (252.0 / max(n, 1)) - 1.0)
        calmar = cagr / max(abs(self._max_drawdown), 1e-6) if self._max_drawdown < 0 else 0.0
        sharpe = None
        if n >= self.sharpe_min_days:
            r = np.asarray(self._returns_history, dtype=np.float64)
            rf_daily = self.risk_free_rate_annual / 252.0
            ex = r - rf_daily
            mu = float(np.mean(ex))
            vol = float(np.std(ex))
            if vol > 1e-12:
                sharpe = float((mu / vol) * np.sqrt(252.0))
        return {
            "step": self._step_count,
            "portfolio_value": self._portfolio_value,
            "step_return": step_return,
            "max_drawdown": self._max_drawdown,
            "current_dd": dd,
            "cagr": cagr,
            "calmar": calmar,
            "sharpe": sharpe,
            "sharpe_min_days": self.sharpe_min_days,
            "terminated_early": terminated,
        }

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_config(cls, config_path: str | Path, episode_region: str = "train") -> "PortfolioEnv":
        """Build PortfolioEnv from configs/env_config.yaml.

        Parameters
        ----------
        episode_region
            ``\"train\"`` — sample episodes only from in-sample dates (walk-forward).
            ``\"test\"`` — sample only out-of-sample dates (held-out evaluation).
        """
        cfg = {**_DEFAULT_CFG}
        path = Path(config_path)
        if path.exists():
            loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            cfg.update(loaded)

        features = load_features(cfg["features_path"])
        available = set(features.select("ticker").unique().to_series().to_list())

        ep_len = int(cfg["episode_length"])
        zw_cfg = int(cfg.get("zscore_window", _DEFAULT_CFG["zscore_window"]))
        min_hist = cfg.get("universe_min_history_days")
        if min_hist is None:
            min_hist = max(ep_len + 60, zw_cfg + 40)
        else:
            min_hist = int(min_hist)
        cnt = features.group_by("ticker").agg(pl.len().alias("n"))
        eligible = (
            cnt.filter(pl.col("n") >= int(min_hist))["ticker"].to_list()
        )
        eligible_set = set(eligible)

        universe = str(cfg.get("universe", "explicit")).lower()
        if universe == "full":
            cap = cfg.get("universe_cap")
            rank_by = str(cfg.get("universe_rank_by", "dollar_volume")).strip()
            prices_path = Path(cfg.get("stock_prices_path", "data/analytics/stock_prices.parquet"))
            eligible_avail = eligible_set & available
            pool = _rank_tickers_by_liquidity(prices_path, eligible_avail, rank_by, cap)
            valid = pool
            dropped = len(available) - len(eligible_set & available)
            head = ",".join(valid[: min(5, len(valid))])
            print(
                f"[PortfolioEnv] universe=full  rank={rank_by}  symbols={len(valid)} (cap={cap})  "
                f"min_history={min_hist}d  dropped_short_history~{dropped}  head=[{head}]"
            )
        else:
            tickers = cfg.get("tickers") or []
            valid = [t for t in tickers if t in available and t in eligible_set]

        if not valid:
            raise ValueError(f"No valid tickers found. Available: {sorted(available)[:15]}")

        # Rolling correlation tensor is (T, N, N) float32 — dominant RAM term.
        n_sym = len(valid)
        rows_one = features.filter(pl.col("ticker") == valid[0]).height if valid else 0
        est_corr_gb = rows_one * (n_sym ** 2) * 4 / (1024**3)
        max_gb = float(cfg.get("universe_max_corr_gb", 4.0))
        allow_large = bool(cfg.get("allow_large_universe", False))
        if est_corr_gb > max_gb and not allow_large:
            raise RuntimeError(
                f"Correlation cache ~{est_corr_gb:.1f} GB (estimated for N={n_sym}, T~{rows_one}) "
                f"exceeds universe_max_corr_gb={max_gb}. "
                f"Set universe_cap (e.g. 200), or allow_large_universe: true if you have enough RAM."
            )
        if n_sym > 120:
            od = 7 * n_sym + 10  # matches NBodyMarket.obs_dim + portfolio features
            print(
                f"[PortfolioEnv] Large N={n_sym}: obs_dim~{od}. "
                f"Reduce rl_config sac.buffer_size (replay memory ~ buffer_size * obs * 16 bytes)."
            )

        zwin = int(cfg.get("zscore_window", _DEFAULT_CFG["zscore_window"]))
        cache_dir = None
        cache_key = None
        if bool(cfg.get("precompute_cache_enabled", _DEFAULT_CFG["precompute_cache_enabled"])):
            cache_dir = cfg.get("precompute_cache_dir", _DEFAULT_CFG["precompute_cache_dir"])
            fpath = Path(cfg["features_path"])
            try:
                st = fpath.stat()
                src_tag = f"{fpath.resolve()}|{st.st_size}|{st.st_mtime_ns}"
            except OSError:
                src_tag = str(fpath)
            key_raw = (
                f"v1|{src_tag}|z{zwin}|cw{CORR_WINDOW}|n{len(valid)}|"
                + ",".join(valid)
            )
            cache_key = hashlib.sha1(key_raw.encode("utf-8")).hexdigest()
        sim = NBodyMarket(
            features,
            valid,
            use_gpu=cfg.get("use_gpu"),
            zscore_window=zwin,
            force_topk_neighbors=cfg.get("force_topk_neighbors"),
            force_topk_recompute_every_steps=cfg.get("force_topk_recompute_every_steps"),
            precompute_cache_dir=cache_dir,
            precompute_cache_key=cache_key,
        )

        wf = cfg.get("walk_forward")
        lo, hi = _episode_start_bounds(sim, int(cfg["episode_length"]), wf, episode_region)
        if lo > hi:
            raise ValueError(
                f"Empty episode range for region={episode_region!r}: "
                f"start_t in [{lo}, {hi}]. "
                f"Adjust walk_forward dates or episode_length."
            )

        if wf and wf.get("enabled", True):
            d_lo = str(sim._date_strs[lo])[:10] if sim._date_strs else "?"
            d_hi = str(sim._date_strs[hi])[:10] if sim._date_strs else "?"
            print(
                f"[PortfolioEnv] region={episode_region}  "
                f"episode start_t in [{lo}, {hi}]  (dates ~{d_lo} .. ~{d_hi})"
            )

        return cls(
            sim=sim,
            episode_length=cfg["episode_length"],
            lambda_dd=cfg["lambda_dd"],
            max_drawdown_hard=cfg["max_drawdown_hard"],
            transaction_cost=cfg["transaction_cost"],
            reward_scale=cfg["reward_scale"],
            step_penalty=cfg["step_penalty"],
            calmar_window_days=cfg["calmar_window_days"],
            risk_free_rate_annual=float(cfg.get("risk_free_rate_annual", _DEFAULT_CFG["risk_free_rate_annual"])),
            sharpe_min_days=int(cfg.get("sharpe_min_days", _DEFAULT_CFG["sharpe_min_days"])),
            start_t_lo=lo,
            start_t_hi=hi,
        )
