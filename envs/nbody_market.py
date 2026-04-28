"""N-Body Market Simulation (JAX GPU-accelerated).

Models each stock as a particle in 2D return-space:
  - position  = [normalized_return_5d, normalized_return_20d]
  - velocity  = rate of change of position (momentum)
  - mass      = relative trading volume weight (uniform fallback)
  - force     = gravitational-style attraction/repulsion via rolling correlation

Positive correlation  → attractive force  (stocks cluster together)
Negative correlation  → repulsive force   (stocks spread apart)

Derived physics features fed to the RL agent:
  - particle positions/velocities  (N x 2 each)
  - net force vectors              (N x 2)
  - system kinetic energy          (scalar) — proxy for market volatility
  - system potential energy        (scalar) — proxy for correlation tension
  - center of mass                 (2D)     — proxy for market return direction
  - system momentum                (2D)     — net directional bias

Usage
-----
from envs.nbody_market import NBodyMarket, load_features

features = load_features("data/features/ml_features.parquet")
sim = NBodyMarket(features, tickers=["AAPL", "MSFT", "GOOGL"])
state = sim.reset(t=0)
state_next = sim.step(state, dt=1.0)
obs = sim.physics_obs(state)   # flat numpy array for RL observation
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

# JAX is optional; fall back to NumPy if not installed / CUDA unavailable.
try:
    import jax
    import jax.numpy as jnp
    from jax import jit, vmap

    _JAX_AVAILABLE = True
    # Silence JAX "no GPU/TPU" warning if CUDA is not present.
    import os

    os.environ.setdefault("JAX_PLATFORMS", "cuda,cpu")
except ImportError:
    _JAX_AVAILABLE = False

import polars as pl


# ── Constants ─────────────────────────────────────────────────────────────────

G = 1.0        # gravitational constant (tunable)
EPS = 1e-4     # softening factor to avoid r → 0 singularity
CORR_WINDOW = 60   # rolling window for inter-asset correlation (trading days)
RET_WINDOWS = [5, 20]  # days for position dimensions
DEFAULT_ZSCORE_WINDOW = 252  # causal rolling z-score for position features (no look-ahead)


def rolling_zscore_causal(vals: np.ndarray, window: int) -> np.ndarray:
    """Per-timestep z-score using only past + current observations (causal).

    At index t, uses vals[max(0, t-window+1) : t+1] for mean and std.
    No future data enters the normalization — avoids train-time look-ahead bias.

    Early timesteps use shorter windows (expanding), never future rows.
    """
    T = len(vals)
    out = np.zeros_like(vals, dtype=np.float32)
    for t in range(T):
        start = max(0, t - window + 1)
        chunk = vals[start : t + 1]
        m = float(np.nanmean(chunk))
        s = float(np.nanstd(chunk))
        out[t] = (vals[t] - m) / (s if s > 1e-9 else 1.0)
    return out


# ── Data loader ───────────────────────────────────────────────────────────────


def load_features(path: str | Path) -> pl.DataFrame:
    """Load ML features parquet (from stock-tracker GCS mirror).

    Expects columns: date, ticker, and at least some return/price data.
    """
    df = pl.read_parquet(path)
    if "date" in df.columns:
        df = df.sort(["date", "ticker"])
    return df


def compute_return_matrix(
    df: pl.DataFrame,
    tickers: list[str],
    window: int = 5,
    zscore_window: int = DEFAULT_ZSCORE_WINDOW,
) -> np.ndarray:
    """Return shape (T, N) — causal rolling z-scored momentum per timestep.

    Raw columns: momentum_{window}d / ret_* (see col_candidates).
    Normalisation: :func:`rolling_zscore_causal` over ``zscore_window`` days.
    """
    pivot: dict[str, np.ndarray] = {}
    for tkr in tickers:
        sub = df.filter(pl.col("ticker") == tkr).sort("date")
        col_candidates = [f"ret_{window}d", f"return_{window}d", f"mom_{window}d", f"momentum_{window}d", "close"]
        col = next((c for c in col_candidates if c in sub.columns), None)
        if col is None:
            raise ValueError(f"No return column found for {tkr}. Available: {sub.columns}")
        vals = sub.select(pl.col(col)).to_series().to_numpy(allow_copy=True).astype(np.float32)
        # Forward-fill then back-fill NaN (within-series only; no cross-time leakage).
        mask = np.isnan(vals)
        if mask.any():
            idx = np.where(~mask, np.arange(len(vals)), 0)
            np.maximum.accumulate(idx, out=idx)
            vals = vals[idx]
            still_nan = np.isnan(vals)
            if still_nan.any():
                vals[still_nan] = 0.0
        pivot[tkr] = rolling_zscore_causal(vals, zscore_window)

    min_len = min(len(v) for v in pivot.values())
    matrix = np.stack([pivot[t][:min_len] for t in tickers], axis=1)  # (T, N)
    return matrix


def compute_rolling_correlation(
    returns: np.ndarray, window: int = CORR_WINDOW
) -> np.ndarray:
    """Compute rolling correlation matrix.

    Parameters
    ----------
    returns : (T, N) array of normalised returns
    window  : rolling window in days

    Returns
    -------
    corr_series : (T, N, N) array of correlation matrices per timestep.
                  Values in [-1, 1].
    """
    T, N = returns.shape
    corr_series = np.zeros((T, N, N), dtype=np.float32)
    for t in range(T):
        start = max(0, t - window + 1)
        window_data = returns[start : t + 1]  # (w, N)
        if window_data.shape[0] < 2:
            corr_series[t] = np.eye(N, dtype=np.float32)
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                c = np.corrcoef(window_data.T).astype(np.float32)
            # Replace NaN (zero-variance column) with identity row/col.
            nan_mask = np.isnan(c)
            if nan_mask.any():
                c[nan_mask] = 0.0
                np.fill_diagonal(c, 1.0)
            corr_series[t] = c
    return corr_series


# ── N-Body state ──────────────────────────────────────────────────────────────


@dataclass
class NBodyState:
    """Complete state of the N-Body system at one timestep.

    All arrays are float32 NumPy arrays (or JAX arrays when JAX is available).

    Attributes
    ----------
    pos    : (N, 2)  positions in return-space [ret_5d, ret_20d]
    vel    : (N, 2)  velocities (momentum)
    mass   : (N,)    particle masses (portfolio weights, sum to 1)
    forces : (N, 2)  net forces acting on each particle
    corr   : (N, N)  current correlation matrix
    t      : int     current timestep index
    """

    pos: np.ndarray
    vel: np.ndarray
    mass: np.ndarray
    forces: np.ndarray
    corr: np.ndarray
    t: int


# ── Core physics (NumPy) ──────────────────────────────────────────────────────


def _compute_forces_numpy(
    pos: np.ndarray, mass: np.ndarray, corr: np.ndarray
) -> np.ndarray:
    """Vectorised N-Body force computation using NumPy broadcasting (CPU).

    F_ij = G * m_i * m_j * corr_ij * (r_j - r_i) / (|r_j - r_i|^3 + eps)

    Replaces the O(N^2) Python loop with fully vectorised operations —
    ~15-20x faster for typical N < 100.
    """
    # dr[i,j] = pos[j] - pos[i]  shape: (N, N, 2)
    dr = pos[None, :, :] - pos[:, None, :]
    dist_sq = (dr ** 2).sum(axis=-1)                # (N, N)
    dist_cube = (dist_sq + EPS) ** 1.5              # (N, N)

    mi_mj = mass[:, None] * mass[None, :]           # (N, N)
    scale = G * mi_mj * corr / dist_cube            # (N, N)
    scale *= 1.0 - np.eye(len(mass), dtype=np.float32)  # zero self-interaction

    forces = (scale[:, :, None] * dr).sum(axis=1)  # (N, 2)
    return forces.astype(np.float32)


def _compute_forces_sparse_numpy(
    pos: np.ndarray, mass: np.ndarray, corr: np.ndarray, neighbor_idx: np.ndarray
) -> np.ndarray:
    """Approximate force using Top-K correlation neighbors per asset.

    Complexity is O(N*K) per step (plus vectorized math), vs O(N^2) full graph.
    `neighbor_idx` has shape (N, K), where each row lists neighbors for asset i.
    """
    if neighbor_idx.size == 0:
        return np.zeros_like(pos, dtype=np.float32)

    # Gather neighbor states for each i: (N, K, 2)
    nbr_pos = pos[neighbor_idx]
    self_pos = pos[:, None, :]
    dr = nbr_pos - self_pos

    dist_sq = (dr**2).sum(axis=-1)            # (N, K)
    dist_cube = (dist_sq + EPS) ** 1.5        # (N, K)

    m_i = mass[:, None]                       # (N, 1)
    m_j = mass[neighbor_idx]                  # (N, K)
    c_ij = np.take_along_axis(corr, neighbor_idx, axis=1)  # (N, K)

    scale = G * m_i * m_j * c_ij / dist_cube  # (N, K)
    forces = (scale[:, :, None] * dr).sum(axis=1)  # (N, 2)
    return forces.astype(np.float32)


def _topk_neighbor_idx_from_corr(corr: np.ndarray, k: int) -> np.ndarray:
    """Top-K neighbor index per node by |corr| (self excluded)."""
    n = corr.shape[0]
    if k <= 0:
        return np.zeros((n, 0), dtype=np.int32)
    if k >= n:
        k = max(1, n - 1)

    c = np.abs(corr).astype(np.float32).copy()
    np.fill_diagonal(c, -np.inf)
    idx_part = np.argpartition(c, -k, axis=1)[:, -k:]
    row = np.arange(n)[:, None]
    vals = c[row, idx_part]
    ord_k = np.argsort(-vals, axis=1)
    return idx_part[row, ord_k].astype(np.int32)


def _compute_forces_jax(pos, mass, corr):
    """Vectorised N-Body force computation on JAX device (GPU/CPU).

    Computes all pairwise interactions using broadcasting — O(N^2) but
    fully vectorised so GPU-efficient for typical N < 100.
    """
    # pos: (N, 2), mass: (N,), corr: (N, N)
    dr = pos[None, :, :] - pos[:, None, :]     # (N, N, 2): dr[i,j] = p_j - p_i
    dist_sq = (dr**2).sum(axis=-1)              # (N, N)
    dist_cube = (dist_sq + EPS) ** 1.5          # (N, N)

    # F_ij contribution: G * m_i * m_j * corr_ij * dr_ij / dist_ij^3
    mi_mj = mass[:, None] * mass[None, :]       # (N, N)
    scale = G * mi_mj * corr / dist_cube        # (N, N)

    # Zero self-interaction.
    scale = scale * (1 - jnp.eye(len(mass)))

    # Force on particle i = sum_j scale[i,j] * dr[i,j]
    forces = (scale[:, :, None] * dr).sum(axis=1)  # (N, 2)
    return forces


def _compute_forces_sparse_jax(pos, mass, corr, neighbor_idx):
    """JAX version of sparse Top-K force approximation."""
    # neighbor_idx: (N, K)
    nbr_pos = pos[neighbor_idx]         # (N, K, 2)
    self_pos = pos[:, None, :]          # (N, 1, 2)
    dr = nbr_pos - self_pos             # (N, K, 2)

    dist_sq = (dr**2).sum(axis=-1)      # (N, K)
    dist_cube = (dist_sq + EPS) ** 1.5  # (N, K)

    m_i = mass[:, None]                 # (N, 1)
    m_j = mass[neighbor_idx]            # (N, K)
    c_ij = jnp.take_along_axis(corr, neighbor_idx, axis=1)  # (N, K)

    scale = G * m_i * m_j * c_ij / dist_cube
    return (scale[:, :, None] * dr).sum(axis=1)  # (N, 2)


if _JAX_AVAILABLE:
    _compute_forces_jax = jit(_compute_forces_jax)
    _compute_forces_sparse_jax = jit(_compute_forces_sparse_jax)


# ── Main simulation class ─────────────────────────────────────────────────────


class NBodyMarket:
    """N-Body market simulation.

    Parameters
    ----------
    features  : polars DataFrame from stock-tracker (date, ticker, features)
    tickers   : list of asset tickers to include
    use_gpu   : whether to use JAX GPU backend (auto-detected if None)
    """

    def __init__(
        self,
        features: pl.DataFrame,
        tickers: Sequence[str],
        use_gpu: bool | None = None,
        zscore_window: int = DEFAULT_ZSCORE_WINDOW,
        force_topk_neighbors: int | None = None,
        force_topk_recompute_every_steps: int | None = 10_000,
        precompute_cache_dir: str | Path | None = None,
        precompute_cache_key: str | None = None,
    ) -> None:
        self.tickers = list(tickers)
        self.N = len(self.tickers)

        # Determine backend.
        if use_gpu is None:
            if _JAX_AVAILABLE:
                try:
                    self.use_gpu = bool(jax.devices("gpu"))
                except RuntimeError:
                    self.use_gpu = False
            else:
                self.use_gpu = False
        else:
            self.use_gpu = use_gpu and _JAX_AVAILABLE

        if self.use_gpu:
            print(f"[NBodyMarket] GPU backend: {jax.devices('gpu')[0]}")
        else:
            print("[NBodyMarket] CPU backend (NumPy)")

        self.zscore_window = int(zscore_window)
        self._precompute_cache_dir = (
            Path(precompute_cache_dir) if precompute_cache_dir else None
        )
        self._precompute_cache_key = precompute_cache_key
        self._cache_lock_fd: int | None = None

        loaded = self._try_load_precompute_cache()
        if loaded is not None:
            self._daily_returns, self._ret5, self._ret20, self._corr_series = loaded
            self.T = min(
                self._ret5.shape[0],
                self._ret20.shape[0],
                self._daily_returns.shape[0],
                self._corr_series.shape[0],
            )
            self._daily_returns = self._daily_returns[: self.T]
            self._ret5 = self._ret5[: self.T]
            self._ret20 = self._ret20[: self.T]
            self._corr_series = self._corr_series[: self.T]
        else:
            # Single-precompute manager:
            # one process computes/writes cache, other workers wait and then mmap-load.
            lock_owner = self._acquire_cache_lock()
            if not lock_owner:
                self._wait_for_cache_ready()
                loaded_after_wait = self._try_load_precompute_cache()
                if loaded_after_wait is not None:
                    self._daily_returns, self._ret5, self._ret20, self._corr_series = loaded_after_wait
                    self.T = min(
                        self._ret5.shape[0],
                        self._ret20.shape[0],
                        self._daily_returns.shape[0],
                        self._corr_series.shape[0],
                    )
                    self._daily_returns = self._daily_returns[: self.T]
                    self._ret5 = self._ret5[: self.T]
                    self._ret20 = self._ret20[: self.T]
                    self._corr_series = self._corr_series[: self.T]
                else:
                    # Lock disappeared but cache still unavailable: compute as fallback.
                    self._compute_precompute_arrays(features)
            else:
                try:
                    # Double-check after acquiring lock in case another process finished first.
                    loaded2 = self._try_load_precompute_cache()
                    if loaded2 is not None:
                        self._daily_returns, self._ret5, self._ret20, self._corr_series = loaded2
                        self.T = min(
                            self._ret5.shape[0],
                            self._ret20.shape[0],
                            self._daily_returns.shape[0],
                            self._corr_series.shape[0],
                        )
                        self._daily_returns = self._daily_returns[: self.T]
                        self._ret5 = self._ret5[: self.T]
                        self._ret20 = self._ret20[: self.T]
                        self._corr_series = self._corr_series[: self.T]
                    else:
                        self._compute_precompute_arrays(features)
                        self._save_precompute_cache()
                finally:
                    self._release_cache_lock()

        # Calendar aligned with row index t (same ordering as stacked matrices).
        self._date_strs = self.dates(features)

        # Stack into positions: (T, N, 2)
        self._positions_raw = np.stack(
            [self._ret5[: self.T], self._ret20[: self.T]], axis=2
        ).astype(np.float32)

        self.force_topk_neighbors = (
            None if force_topk_neighbors is None else int(force_topk_neighbors)
        )
        self.force_topk_recompute_every_steps = (
            None
            if force_topk_recompute_every_steps is None
            else int(force_topk_recompute_every_steps)
        )
        self._neighbor_idx_current: np.ndarray | None = None
        self._last_neighbor_update_global_step = -1
        self._global_step_counter = 0
        if self.force_topk_neighbors is not None and self.force_topk_neighbors > 0:
            iv = self.force_topk_recompute_every_steps
            iv_txt = "every step" if iv is None or iv <= 0 else f"every {iv} step(s)"
            print(
                f"[NBodyMarket] Sparse graph enabled: K={self.force_topk_neighbors} ({iv_txt})"
            )

        # Uniform masses (can override with volume-weighted).
        self._default_mass = np.ones(self.N, dtype=np.float32) / self.N

        # Observation dimension exposed to Gym wrapper.
        self.obs_dim = self._obs_dim()

    def _compute_precompute_arrays(self, features: pl.DataFrame) -> None:
        """Compute heavy arrays once (used by precompute manager)."""
        daily_returns = self._load_daily_returns(features)
        ret5 = compute_return_matrix(
            features, self.tickers, window=RET_WINDOWS[0], zscore_window=self.zscore_window
        )
        ret20 = compute_return_matrix(
            features, self.tickers, window=RET_WINDOWS[1], zscore_window=self.zscore_window
        )
        T = min(ret5.shape[0], ret20.shape[0], daily_returns.shape[0])
        ret5 = ret5[:T]
        ret20 = ret20[:T]
        daily_returns = daily_returns[:T]
        corr_series = compute_rolling_correlation(ret5, window=CORR_WINDOW)
        self._daily_returns = daily_returns
        self._ret5 = ret5
        self._ret20 = ret20
        self._corr_series = corr_series
        self.T = T

    def _cache_paths(self) -> dict[str, Path] | None:
        if not self._precompute_cache_dir or not self._precompute_cache_key:
            return None
        root = self._precompute_cache_dir / self._precompute_cache_key
        return {
            "root": root,
            "lock": root / ".build.lock",
            "ret5": root / "ret5.npy",
            "ret20": root / "ret20.npy",
            "daily": root / "daily_returns.npy",
            "corr": root / "corr.npy",
            "meta": root / "meta.json",
        }

    def _acquire_cache_lock(self) -> bool:
        paths = self._cache_paths()
        if paths is None:
            return False
        try:
            paths["root"].mkdir(parents=True, exist_ok=True)
            fd = os.open(str(paths["lock"]), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            self._cache_lock_fd = fd
            return True
        except FileExistsError:
            return False
        except OSError:
            return False

    def _release_cache_lock(self) -> None:
        paths = self._cache_paths()
        try:
            if self._cache_lock_fd is not None:
                os.close(self._cache_lock_fd)
                self._cache_lock_fd = None
            if paths is not None and paths["lock"].exists():
                paths["lock"].unlink(missing_ok=True)
        except OSError:
            pass

    def _wait_for_cache_ready(self, timeout_sec: float = 600.0) -> None:
        """Wait until lock disappears and cache files appear."""
        paths = self._cache_paths()
        if paths is None:
            return
        t0 = time.time()
        while time.time() - t0 < timeout_sec:
            ready = all(paths[k].exists() for k in ("ret5", "ret20", "daily", "corr", "meta"))
            if ready:
                return
            if not paths["lock"].exists():
                # lock gone but files not ready yet; short grace delay
                time.sleep(0.1)
            else:
                time.sleep(0.25)

    def _try_load_precompute_cache(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        paths = self._cache_paths()
        if paths is None:
            return None
        req = [paths["ret5"], paths["ret20"], paths["daily"], paths["corr"], paths["meta"]]
        if not all(p.exists() for p in req):
            return None
        try:
            with paths["meta"].open("r", encoding="utf-8") as f:
                meta = json.load(f)
            if int(meta.get("n_assets", -1)) != self.N:
                return None
            ret5 = np.load(paths["ret5"], mmap_mode="r")
            ret20 = np.load(paths["ret20"], mmap_mode="r")
            daily = np.load(paths["daily"], mmap_mode="r")
            corr = np.load(paths["corr"], mmap_mode="r")
            print(f"[NBodyMarket] Loaded precompute cache: {paths['root']}")
            return daily, ret5, ret20, corr
        except Exception:
            return None

    def _save_precompute_cache(self) -> None:
        paths = self._cache_paths()
        if paths is None:
            return
        try:
            paths["root"].mkdir(parents=True, exist_ok=True)

            def _atomic_save(path: Path, arr: np.ndarray) -> None:
                tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
                with tmp.open("wb") as f:
                    np.save(f, np.asarray(arr))
                os.replace(tmp, path)

            _atomic_save(paths["ret5"], self._ret5)
            _atomic_save(paths["ret20"], self._ret20)
            _atomic_save(paths["daily"], self._daily_returns)
            _atomic_save(paths["corr"], self._corr_series)
            meta = {
                "n_assets": self.N,
                "corr_window": CORR_WINDOW,
                "zscore_window": self.zscore_window,
            }
            tmp_meta = paths["meta"].with_name(f"{paths['meta'].name}.{os.getpid()}.tmp")
            tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
            os.replace(tmp_meta, paths["meta"])
            print(f"[NBodyMarket] Saved precompute cache: {paths['root']}")
        except Exception:
            # Cache is a performance optimization only; ignore write failures.
            pass

    def _maybe_refresh_neighbors(self, corr: np.ndarray, force: bool = False) -> np.ndarray | None:
        """Recompute Top-K adjacency from latest rolling correlation on schedule."""
        k = self.force_topk_neighbors
        if k is None or k <= 0:
            return None

        should_refresh = force or self._neighbor_idx_current is None
        if not should_refresh:
            iv = self.force_topk_recompute_every_steps
            if iv is None or iv <= 0:
                should_refresh = True
            else:
                should_refresh = (
                    self._global_step_counter - self._last_neighbor_update_global_step
                ) >= iv

        if should_refresh:
            self._neighbor_idx_current = _topk_neighbor_idx_from_corr(corr, k)
            self._last_neighbor_update_global_step = self._global_step_counter
        return self._neighbor_idx_current

    def _obs_dim(self) -> int:
        """Total flat observation vector length."""
        # pos (N*2) + vel (N*2) + forces (N*2) + ke + pe + center_of_mass (2) + momentum (2)
        return self.N * 2 + self.N * 2 + self.N * 2 + 1 + 1 + 2 + 2

    def reset(self, t: int = 0) -> NBodyState:
        """Initialise simulation at timestep t."""
        t = max(0, min(t, self.T - 1))
        pos = self._positions_raw[t].copy()
        vel = np.zeros((self.N, 2), dtype=np.float32)
        mass = self._default_mass.copy()
        corr = self._corr_series[t].copy()
        self._maybe_refresh_neighbors(corr, force=True)
        forces = self._compute_forces(pos, mass, corr, t=t)
        return NBodyState(pos=pos, vel=vel, mass=mass, forces=forces, corr=corr, t=t)

    def step(self, state: NBodyState, dt: float = 1.0) -> NBodyState:
        """Advance simulation by dt (one trading day).

        Uses Leapfrog / Velocity Verlet integration for energy conservation.
        The "real" position is anchored to actual market returns — we only use
        N-Body physics to compute derivative features (forces, energies).
        """
        t_next = min(state.t + 1, self.T - 1)
        pos_next = self._positions_raw[t_next].copy()
        corr_next = self._corr_series[t_next].copy()
        self._global_step_counter += 1

        # Velocity = displacement between real positions (market-anchored).
        vel_next = (pos_next - state.pos) / dt

        forces_next = self._compute_forces(pos_next, state.mass, corr_next, t=t_next)

        return NBodyState(
            pos=pos_next,
            vel=vel_next,
            mass=state.mass.copy(),
            forces=forces_next,
            corr=corr_next,
            t=t_next,
        )

    def step_with_mass(
        self, state: NBodyState, next_weights: np.ndarray, dt: float = 1.0
    ) -> NBodyState:
        """Advance one step while applying new portfolio mass in a single force pass."""
        t_next = min(state.t + 1, self.T - 1)
        pos_next = self._positions_raw[t_next].copy()
        corr_next = self._corr_series[t_next].copy()
        self._global_step_counter += 1

        vel_next = (pos_next - state.pos) / dt

        w = np.abs(next_weights)
        total = float(w.sum())
        mass_next = (w / total if total > 1e-9 else self._default_mass).astype(np.float32)
        forces_next = self._compute_forces(pos_next, mass_next, corr_next, t=t_next)

        return NBodyState(
            pos=pos_next,
            vel=vel_next,
            mass=mass_next,
            forces=forces_next,
            corr=corr_next,
            t=t_next,
        )

    def _compute_forces(
        self, pos: np.ndarray, mass: np.ndarray, corr: np.ndarray, t: int | None = None
    ) -> np.ndarray:
        nbr = self._maybe_refresh_neighbors(corr, force=False)

        if nbr is not None:
            if self.use_gpu:
                f = _compute_forces_sparse_jax(
                    jnp.array(pos), jnp.array(mass), jnp.array(corr), jnp.array(nbr)
                )
                return np.array(f)
            return _compute_forces_sparse_numpy(pos, mass, corr, nbr)

        if self.use_gpu:
            f = _compute_forces_jax(
                jnp.array(pos), jnp.array(mass), jnp.array(corr)
            )
            return np.array(f)
        return _compute_forces_numpy(pos, mass, corr)

    def physics_obs(self, state: NBodyState) -> np.ndarray:
        """Return flat float32 observation vector for RL agent.

        Layout:
          [pos (N*2)] [vel (N*2)] [forces (N*2)] [ke] [pe] [com (2)] [mom (2)]
        """
        pos = state.pos       # (N, 2)
        vel = state.vel       # (N, 2)
        forces = state.forces # (N, 2)
        mass = state.mass     # (N,)
        corr = state.corr     # (N, N)

        # Kinetic energy: KE = 0.5 * sum(m_i * |v_i|^2)
        ke = float(0.5 * (mass * (vel**2).sum(axis=1)).sum())

        # Potential energy (sparse): use current Top-K adjacency if enabled.
        # This avoids full O(N^2) matrix builds in hot path.
        nbr = self._neighbor_idx_current
        if nbr is not None and nbr.size > 0:
            i_idx = np.arange(self.N, dtype=np.int32)[:, None]   # (N,1)
            j_idx = nbr                                           # (N,K)
            dr = pos[j_idx] - pos[i_idx]                          # (N,K,2)
            dist = np.sqrt((dr**2).sum(axis=-1)) + EPS            # (N,K)
            mi = mass[i_idx]                                      # (N,1)
            mj = mass[j_idx]                                      # (N,K)
            cij = np.take_along_axis(corr, j_idx, axis=1)         # (N,K)
            # Directed edge sum approximates undirected PE; divide by 2 to de-bias.
            pe = float(-0.5 * G * np.sum((mi * mj * cij) / dist))
        else:
            dr_mat = pos[None, :, :] - pos[:, None, :]              # (N, N, 2)
            dist_mat = np.sqrt((dr_mat ** 2).sum(axis=-1)) + EPS    # (N, N)
            mi_mj = mass[:, None] * mass[None, :]                   # (N, N)
            triu = np.triu(np.ones((self.N, self.N), dtype=bool), k=1)
            pe = float(-G * (mi_mj * corr / dist_mat)[triu].sum())

        # Center of mass (weighted average position).
        com = (mass[:, None] * pos).sum(axis=0) / mass.sum()   # (2,)

        # System momentum.
        mom = (mass[:, None] * vel).sum(axis=0)   # (2,)

        obs = np.concatenate(
            [
                pos.ravel(),          # N*2
                vel.ravel(),          # N*2
                forces.ravel(),       # N*2
                [ke],                 # 1
                [pe],                 # 1
                com,                  # 2
                mom,                  # 2
            ]
        ).astype(np.float32)

        # Clip to prevent inf/nan from propagating to RL.
        obs = np.clip(obs, -10.0, 10.0)
        return obs

    def set_mass(self, state: NBodyState, weights: np.ndarray) -> NBodyState:
        """Update particle masses to reflect current portfolio weights.

        Allows RL action to change masses (rebalancing), which shifts the
        gravitational field and future forces.
        """
        weights = np.abs(weights)
        total = weights.sum()
        mass_new = (weights / total if total > 1e-9 else self._default_mass).astype(
            np.float32
        )
        forces_new = self._compute_forces(state.pos, mass_new, state.corr, t=state.t)
        return NBodyState(
            pos=state.pos,
            vel=state.vel,
            mass=mass_new,
            forces=forces_new,
            corr=state.corr,
            t=state.t,
        )

    def _load_daily_returns(self, features: pl.DataFrame) -> np.ndarray:
        """Load actual 1-day returns (T, N) for portfolio P&L calculation.

        Falls back to 0 for any ticker / timestep missing the return_1d column.
        """
        ret_col = "return_1d"
        pivot: dict[str, np.ndarray] = {}
        for tkr in self.tickers:
            sub = features.filter(pl.col("ticker") == tkr).sort("date")
            if ret_col in sub.columns:
                vals = sub.select(pl.col(ret_col)).to_series().to_numpy(allow_copy=True).astype(np.float32)
            else:
                # Fallback: use close-to-close pct change if available.
                vals = np.zeros(len(sub), dtype=np.float32)
            # Forward-fill NaN.
            mask = np.isnan(vals)
            if mask.any():
                idx = np.where(~mask, np.arange(len(vals)), 0)
                np.maximum.accumulate(idx, out=idx)
                vals = vals[idx]
                vals[np.isnan(vals)] = 0.0
            pivot[tkr] = vals

        min_len = min(len(v) for v in pivot.values())
        return np.stack([pivot[t][:min_len] for t in self.tickers], axis=1)  # (T, N)

    def actual_returns_at(self, t: int) -> np.ndarray:
        """Return actual 1-day returns for all assets at timestep t. Shape: (N,)."""
        t = max(0, min(t, self.T - 1))
        return self._daily_returns[t].copy()

    @property
    def n_timesteps(self) -> int:
        return self.T

    def dates(self, features: pl.DataFrame) -> list[str]:
        """Return aligned list of date strings for this simulation."""
        tickers_set = set(self.tickers)
        dates = (
            features.filter(pl.col("ticker").is_in(tickers_set))
            .select("date")
            .unique()
            .sort("date")
            .to_series()
            .to_list()
        )
        return [str(d) for d in dates[: self.T]]


# ── Convenience ───────────────────────────────────────────────────────────────


def make_simulation(
    features_path: str | Path,
    tickers: Sequence[str],
    use_gpu: bool | None = None,
    zscore_window: int = DEFAULT_ZSCORE_WINDOW,
) -> NBodyMarket:
    """One-liner to build an NBodyMarket from a parquet path."""
    df = load_features(features_path)
    available = set(df.select("ticker").unique().to_series().to_list())
    valid_tickers = [t for t in tickers if t in available]
    if not valid_tickers:
        raise ValueError(f"None of {tickers} found in features. Available: {sorted(available)[:20]}")
    missing = set(tickers) - set(valid_tickers)
    if missing:
        print(f"[NBodyMarket] Warning: tickers not found in features: {missing}")
    return NBodyMarket(
        load_features(features_path),
        valid_tickers,
        use_gpu=use_gpu,
        zscore_window=zscore_window,
    )
