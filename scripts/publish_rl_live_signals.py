"""Build RL live signals parquet and optionally upload to GCS.

This script runs one deterministic inference snapshot from a frozen RL model,
maps portfolio weights to BUY/WATCH/AVOID labels, writes a parquet compatible
with stock-tracker's run_paper_bot_job.py, and can publish it to GCS.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def _pick_algo(cfg: dict, explicit: str | None) -> str:
    if explicit:
        v = explicit.strip().lower()
        if v in {"sac", "ppo"}:
            return v
    algo = str(cfg.get("algorithm") or "sac").strip().lower()
    return "ppo" if algo == "ppo" else "sac"


def _load_model(model_path: Path, algo: str, env):
    from agents.sac_agent import load_sac
    from agents.ppo_agent import load_ppo

    if algo == "ppo":
        return load_ppo(model_path, env)
    return load_sac(model_path, env)


def _snapshot(env, model, buy_n: int, watch_n: int) -> dict:
    start_t = int(getattr(env, "_start_t_hi", 0))
    obs, _ = env.reset(options={"start_t": start_t})
    action, _ = model.predict(obs, deterministic=True)

    # Train env normalizes action internally in step(). We mimic that here.
    import numpy as np

    a = np.asarray(action, dtype=np.float64).reshape(-1)
    a = np.clip(a, 0.0, None)
    s = float(a.sum())
    w = (a / s) if s > 1e-12 else np.ones_like(a) / max(len(a), 1)

    tickers = list(env.sim.tickers)
    t_idx = max(0, min(start_t, int(env.sim.T) - 1))
    date_val = None
    ds = getattr(env.sim, "_date_strs", None)
    if isinstance(ds, list) and ds:
        date_val = str(ds[t_idx])[:10]
    if not date_val:
        date_val = datetime.now(timezone.utc).date().isoformat()

    rows = []
    ranked = sorted(range(len(tickers)), key=lambda i: float(w[i]), reverse=True)
    buy_set = set(ranked[: max(0, buy_n)])
    watch_set = set(ranked[max(0, buy_n) : max(0, buy_n + watch_n)])
    for i, t in enumerate(tickers):
        sig = "AVOID"
        if i in buy_set:
            sig = "BUY"
        elif i in watch_set:
            sig = "WATCH"
        rows.append(
            {
                "date": date_val,
                "ticker": str(t),
                "signal": sig,
                "watchlist_signal": sig,
                "score": float(w[i]),
                "allocation_weight": float(w[i]),
                "source": "rl_live",
            }
        )
    return {"date": date_val, "rows": rows}


def _upload_to_gcs(local_file: Path, gcs_uri: str) -> dict:
    gcloud_bin = shutil.which("gcloud.cmd") or shutil.which("gcloud")
    if not gcloud_bin:
        return {
            "ok": False,
            "cmd": "gcloud storage cp",
            "stderr": "gcloud_not_found_in_path",
        }
    cmd = [gcloud_bin, "storage", "cp", str(local_file), gcs_uri]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        ok = p.returncode == 0
        return {
            "ok": ok,
            "cmd": " ".join(cmd),
            "stdout": (p.stdout or "").strip()[:400],
            "stderr": (p.stderr or "").strip()[:400],
        }
    except Exception as exc:
        return {"ok": False, "cmd": " ".join(cmd), "stderr": str(exc)}


def _resolve_prices_path(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        p = p if p.is_absolute() else ROOT / p
        return p
    candidates = [
        ROOT / "../stock-tracker/data/analytics/stock_prices.parquet",
        ROOT / "data/analytics/stock_prices.parquet",
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def _latest_prices_map(prices_path: Path) -> dict[str, float]:
    if not prices_path.exists():
        return {}
    try:
        px = pl.read_parquet(prices_path)
    except Exception:
        return {}
    need = {"ticker", "date", "price"}
    if not need.issubset(set(px.columns)):
        return {}
    latest = (
        px.select(
            [
                pl.col("ticker").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("ticker"),
                pl.col("date"),
                pl.col("price").cast(pl.Float64).alias("price"),
            ]
        )
        .drop_nulls(["ticker", "date", "price"])
        .sort(["ticker", "date"])
        .group_by("ticker")
        .tail(1)
    )
    out: dict[str, float] = {}
    for r in latest.to_dicts():
        t = str(r.get("ticker", "")).strip().upper()
        if not t:
            continue
        try:
            v = float(r.get("price"))
        except Exception:
            continue
        if v > 0:
            out[t] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Publish RL live signals parquet for stock-tracker")
    ap.add_argument("--model", required=True, help="Path to RL model zip")
    ap.add_argument("--env-config", default="configs/env_config_race_aggressive.yaml")
    ap.add_argument("--algo", default=None, help="sac|ppo (optional)")
    ap.add_argument("--frozen-config", default="experiments/frozen/v4_rl_production_candidate.yaml")
    ap.add_argument("--buy-n", type=int, default=5)
    ap.add_argument("--watch-n", type=int, default=10)
    ap.add_argument("--output", default="data/operational/rl_live_signals.parquet")
    ap.add_argument(
        "--gcs-uri",
        default="gs://stock-tracker-data/data/operational/rl_live_signals.parquet",
    )
    ap.add_argument(
        "--prices-path",
        default=None,
        help="Optional stock_prices parquet for latest per-ticker price enrichment",
    )
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()

    model_path = Path(args.model) if Path(args.model).is_absolute() else ROOT / args.model
    env_cfg = Path(args.env_config) if Path(args.env_config).is_absolute() else ROOT / args.env_config
    out_path = Path(args.output) if Path(args.output).is_absolute() else ROOT / args.output
    frozen_cfg = Path(args.frozen_config) if Path(args.frozen_config).is_absolute() else ROOT / args.frozen_config

    fc = _load_yaml(frozen_cfg)
    algo = _pick_algo(fc, args.algo)

    from envs.portfolio_gym import PortfolioEnv

    env = PortfolioEnv.from_config(str(env_cfg), episode_region="test")
    try:
        model = _load_model(model_path, algo, env)
        snap = _snapshot(env, model, buy_n=max(0, args.buy_n), watch_n=max(0, args.watch_n))
    finally:
        try:
            env.close()
        except Exception:
            pass

    df = pl.DataFrame(snap["rows"])
    prices_path = _resolve_prices_path(args.prices_path)
    prices = _latest_prices_map(prices_path) if prices_path is not None else {}
    if prices:
        df = df.with_columns(
            pl.col("ticker")
            .cast(pl.Utf8)
            .str.strip_chars()
            .str.to_uppercase()
            .map_elements(lambda t: float(prices.get(str(t), 0.0)), return_dtype=pl.Float64)
            .alias("price")
        )
        df = df.with_columns(
            pl.when(pl.col("price") <= 0.0).then(None).otherwise(pl.col("price")).alias("price")
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path)

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "algo": algo,
        "env_config": str(env_cfg),
        "signal_date": snap["date"],
        "rows": int(df.height),
        "buy_count": int(df.filter(pl.col("signal") == "BUY").height),
        "watch_count": int(df.filter(pl.col("signal") == "WATCH").height),
        "avoid_count": int(df.filter(pl.col("signal") == "AVOID").height),
        "output": str(out_path),
        "prices_path": str(prices_path) if prices_path is not None else None,
        "price_coverage": round(
            float(df.filter(pl.col("price").is_not_null()).height) / max(float(df.height), 1.0), 4
        )
        if "price" in df.columns
        else 0.0,
    }

    upload = {"ok": False, "skipped": True}
    if not args.no_upload:
        upload = _upload_to_gcs(out_path, args.gcs_uri)
    meta["upload"] = upload

    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

