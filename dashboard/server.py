"""Lightweight dashboard server for RL training monitor.

Usage (from project root):
    python dashboard/server.py          # default port 7860

Pages
-----
    /                     — detail telemetry for one run
    /leaderboard.html    — Live Race: vital-sign cards + overlay chart + standings
    /compare_legacy.html — RL vs stock-tracker ML comparison

API
----
    GET /api/status?run=…                — one run eval stream (+ parallel_envs if logged)
    GET /api/runs                         — discovered train_log.jsonl paths
    GET /api/leaderboard?limit=20&sort=best|live — ranked rows (live = latest Calmar first)
    GET /api/compare?metric=…&x_axis=pct|steps&sort=… — multi-run series for chart
    GET /api/gpu                          — nvidia-smi
    GET /api/legacy-compare?limit=20      — merged RL + legacy ML ranking
    GET /api/interaction?run=...&topk=8   — top-weight ticker correlation heatmap payload
    GET /api/reality-check                — reality panel payload
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = Path(__file__).resolve().parent
TRAIN_LOG = ROOT / "experiments" / "train_log.jsonl"
RUNS_DIR = ROOT / "experiments" / "runs"
EXPERIMENTS_LOG = ROOT / "experiments" / "experiments.jsonl"
ML_VLAB_LOG = ROOT.parent / "stock-tracker" / "data" / "sandbox" / "ml_vlab" / "experiments.jsonl"
STOCK_PRICES = ROOT / "data" / "analytics" / "stock_prices.parquet"


def _first_existing(paths: list[Path]) -> Path:
    for p in paths:
        if p.exists():
            return p
    return paths[0]


RECOVERY_V_SUMMARY = _first_existing(
    [
        ROOT.parent / "stock-tracker" / "docs" / "reports" / "recovery" / "v1_103_reconstructed_summary.csv",
        ROOT / "docs" / "reports" / "recovery" / "v1_103_reconstructed_summary.csv",
        ROOT / "backup" / "backups_recovery_reports_20260428_181941_v1_103_reconstructed_summary.csv",
        ROOT.parent / "docs" / "reports" / "recovery" / "v1_103_reconstructed_summary.csv",
    ]
)
RECOVERY_OPTUNA_SUMMARY = _first_existing(
    [
        ROOT.parent / "stock-tracker" / "docs" / "reports" / "recovery" / "ml_optuna_reconstructed_summary.csv",
        ROOT / "docs" / "reports" / "recovery" / "ml_optuna_reconstructed_summary.csv",
        ROOT / "backup" / "backups_recovery_reports_20260428_181941_ml_optuna_reconstructed_summary.csv",
        ROOT.parent / "docs" / "reports" / "recovery" / "ml_optuna_reconstructed_summary.csv",
    ]
)

BASELINE = {
    "id": "T00006",
    "algo": "LightGBM",
    "calmar": 1.2829,
    "cagr": 0.138,
    "max_dd": -0.107,
    "win_rate": 0.473,
}

TARGETS = {
    "calmar": 1.40,
    "cagr": 0.18,
    "max_dd": -0.15,
}

COMPARE_METRICS = frozenset(
    {
        "mean_calmar",
        "mean_cagr",
        "mean_maxdd",
        "best_calmar",
        "mean_reward",
    }
)


def _safe_float(v):
    try:
        if v is None:
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def _load_version_catalog() -> list[str]:
    """
    Build a catalog of known V-ids from stock-tracker research config.
    Falls back to empty list if file is unavailable.
    """
    cfg = ROOT.parent / "stock-tracker" / "configs" / "research_versions.yaml"
    if not cfg.exists():
        return []
    try:
        text = cfg.read_text(encoding="utf-8")
    except OSError:
        return []
    # Keep order, unique, and only V-numeric ids.
    seen: set[str] = set()
    out: list[str] = []
    for token in text.replace("\r", "\n").split("\n"):
        line = token.strip()
        if not line.startswith("- V"):
            continue
        v = line[2:].strip()
        if v.startswith("V") and v[1:].isdigit() and v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records: list[dict] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return records
    for line in text.splitlines():
        line = line.strip()
        if line:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return records


def _read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def _oos_scalar(eval_record: dict, metric: str):
    """Scalar from OOS eval for chart/table (supports nested eval_test)."""
    if metric == "best_calmar":
        return eval_record.get("best_calmar")
    et = eval_record.get("eval_test") or {}
    if metric in et:
        return et.get(metric)
    return eval_record.get(metric)


def _steps_per_sec(records: list[dict]) -> float | None:
    evals = [r for r in records if r.get("event") == "eval"]
    if len(evals) < 2:
        return None
    a, b = evals[-2], evals[-1]
    ds = float(b.get("step") or 0) - float(a.get("step") or 0)
    dt = float(b.get("elapsed_sec") or 0) - float(a.get("elapsed_sec") or 0)
    if dt <= 1e-6 or ds <= 0:
        return None
    return round(ds / dt, 2)


def _health_from_eval(ev: dict) -> str:
    """Telemetry-style signal: green / yellow / red from latest OOS snapshot."""
    cm = _oos_scalar(ev, "mean_calmar")
    dd = _oos_scalar(ev, "mean_maxdd")
    if cm is None:
        return "yellow"
    cm = float(cm)
    dd = float(dd) if dd is not None else -0.99
    bl = float(BASELINE["calmar"])
    if cm >= bl and dd >= -0.22:
        return "green"
    if cm >= bl * 0.72 or (cm >= bl * 0.45 and dd >= -0.35):
        return "yellow"
    return "red"


def _dominant_position(ev: dict) -> tuple[str | None, float | None]:
    et = ev.get("eval_test") or {}
    w = et.get("mean_weights") or []
    t = et.get("tickers") or []
    if len(w) != len(t) or not w:
        return None, None
    j = max(range(len(w)), key=lambda i: float(w[i]))
    return str(t[j]), float(w[j])


def _gpu_metrics() -> dict:
    try:
        kwargs: dict = {
            "args": [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            "capture_output": True,
            "text": True,
            "timeout": 4,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
        r = subprocess.run(**kwargs)
        if r.returncode != 0 or not (r.stdout or "").strip():
            return {"available": False, "reason": "nvidia-smi failed"}
        parts = [p.strip() for p in r.stdout.strip().split(",")]
        if len(parts) < 4:
            return {"available": False, "reason": "unexpected output"}
        return {
            "available": True,
            "temp_c": float(parts[0]),
            "memory_used_mb": float(parts[1]),
            "memory_total_mb": float(parts[2]),
            "utilization_pct": float(parts[3]),
        }
    except FileNotFoundError:
        return {"available": False, "reason": "nvidia-smi not found"}
    except Exception as exc:
        return {"available": False, "reason": str(exc)}


def _discover_run_logs() -> list[tuple[str, Path, float]]:
    """Return (run_id, path, mtime) sorted by mtime descending."""
    found: list[tuple[str, Path, float]] = []
    if RUNS_DIR.exists():
        for d in RUNS_DIR.iterdir():
            if not d.is_dir():
                continue
            p = d / "train_log.jsonl"
            if p.exists() and p.stat().st_size > 0:
                found.append((d.name, p, p.stat().st_mtime))
    if TRAIN_LOG.exists() and TRAIN_LOG.stat().st_size > 0:
        found.append(("_legacy", TRAIN_LOG, TRAIN_LOG.stat().st_mtime))
    found.sort(key=lambda x: x[2], reverse=True)
    return found


def _resolve_log_path(run_spec: str | None) -> Path | None:
    """run_spec: run folder name, 'latest', 'legacy', or empty."""
    spec = (run_spec or "latest").strip().lower()
    logs = _discover_run_logs()
    if not logs:
        return None
    if spec in ("latest", ""):
        return logs[0][1]
    if spec in ("legacy", "_legacy"):
        for rid, p, _ in logs:
            if rid == "_legacy":
                return p
        return None
    for rid, p, _ in logs:
        if rid == spec:
            return p
    return RUNS_DIR / spec / "train_log.jsonl" if (RUNS_DIR / spec / "train_log.jsonl").exists() else None


def _build_status(records: list[dict]) -> dict:
    eval_records = [r for r in records if r.get("event") == "eval"]
    start_record = next((r for r in records if r.get("event") == "start"), None)
    end_record = next((r for r in records if r.get("event") == "end"), None)

    latest = eval_records[-1] if eval_records else {}
    training_active = bool(start_record) and not bool(end_record)
    run_id = None
    for r in records:
        if r.get("run_id"):
            run_id = r["run_id"]
            break

    return {
        "training_active": training_active,
        "n_evals": len(eval_records),
        "latest": latest,
        "baseline": BASELINE,
        "targets": TARGETS,
        "eval_records": eval_records,
        "run_id": run_id,
    }


def _summarize_run(log_path: Path, run_id: str) -> dict | None:
    records = _read_jsonl(log_path)
    if not records:
        return None
    evals = [r for r in records if r.get("event") == "eval"]
    start_record = next((r for r in records if r.get("event") == "start"), None)
    end_record = next((r for r in records if r.get("event") == "end"), None)
    active = bool(start_record) and not bool(end_record)

    algo = None
    if start_record:
        algo = start_record.get("algo")
    for r in evals:
        algo = algo or r.get("algo")
        break
    rid = run_id
    for r in records:
        if r.get("run_id"):
            rid = r["run_id"]
            break

    best_calmar = -1e9
    latest_calmar = None
    latest_pct = 0.0
    total_steps = None
    if evals:
        for r in evals:
            bc = r.get("best_calmar")
            if bc is not None:
                best_calmar = max(best_calmar, float(bc))
            mc = _oos_scalar(r, "mean_calmar")
            if mc is not None:
                latest_calmar = float(mc)
            latest_pct = float(r.get("pct_complete") or latest_pct)
            total_steps = r.get("total_steps") or total_steps
        if best_calmar < -1e8:
            best_calmar = None
    else:
        best_calmar = None

    latest_eval = evals[-1] if evals else {}
    dom_t, dom_w = _dominant_position(latest_eval)
    health = _health_from_eval(latest_eval) if evals else "yellow"
    sps = _steps_per_sec(records)
    parallel_envs = int(latest_eval.get("parallel_envs") or 1)
    latest_step = latest_eval.get("step")

    return {
        "run_id": rid,
        "algo": algo or "?",
        "training_active": active,
        "pct_complete": round(latest_pct, 2),
        "best_calmar": best_calmar,
        "latest_calmar": latest_calmar,
        "n_evals": len(evals),
        "total_steps": total_steps,
        "log_path": str(log_path.relative_to(ROOT)),
        "log_mtime": log_path.stat().st_mtime if log_path.exists() else 0,
        "health": health,
        "dominant_ticker": dom_t,
        "dominant_weight": dom_w,
        "steps_per_sec": sps,
        "parallel_envs": parallel_envs,
        "latest_step": latest_step,
    }


def _leaderboard_rows(limit: int = 20, sort_mode: str = "best", run_prefix: str | None = None) -> list[dict]:
    rows: list[dict] = []
    seen: set[str] = set()
    rp = (run_prefix or "").strip()
    for run_id, path, _ in _discover_run_logs():
        summary = _summarize_run(path, run_id)
        if not summary:
            continue
        key = summary["run_id"]
        if rp and not str(key).startswith(rp):
            continue
        if key in seen:
            continue
        seen.add(key)
        rows.append(summary)

    sort_mode = (sort_mode or "best").strip().lower()
    if sort_mode == "live":
        rows.sort(
            key=lambda r: (
                -(r["latest_calmar"] if r["latest_calmar"] is not None else -1e9),
                -(r["best_calmar"] if r["best_calmar"] is not None else -1e9),
                r["log_mtime"],
            )
        )
    else:
        rows.sort(
            key=lambda r: (
                -(r["best_calmar"] if r["best_calmar"] is not None else -1e9),
                -(r["latest_calmar"] if r["latest_calmar"] is not None else -1e9),
                r["log_mtime"],
            )
        )
    return rows[:limit]


def _compare_payload(
    limit: int,
    metric: str,
    x_axis: str = "pct",
    sort_mode: str = "best",
    run_prefix: str | None = None,
) -> dict:
    metric = metric if metric in COMPARE_METRICS else "mean_calmar"
    x_axis = x_axis if x_axis in ("pct", "steps") else "pct"
    rows = _leaderboard_rows(limit=max(limit, 1), sort_mode=sort_mode, run_prefix=run_prefix)
    series: list[dict] = []
    for row in rows[:limit]:
        rid = row["run_id"]
        lp = row.get("log_path")
        path = ROOT / lp if lp else _resolve_log_path(rid)
        if not path or not path.exists():
            continue
        records = _read_jsonl(path)
        evals = [r for r in records if r.get("event") == "eval"]
        pts = []
        for r in evals:
            if x_axis == "steps":
                xv = float(r.get("step") or 0.0)
            else:
                xv = float(r.get("pct_complete") or 0.0)
            y = _oos_scalar(r, metric)
            if y is None and metric == "mean_maxdd":
                et = r.get("eval_test") or {}
                y = et.get("mean_maxdd")
            if y is None:
                continue
            pts.append({"x": round(xv, 4), "y": float(y)})
        series.append(
            {
                "run_id": rid,
                "algo": row.get("algo"),
                "training_active": row.get("training_active"),
                "points": pts,
                "best_calmar": row.get("best_calmar"),
            }
        )
    return {
        "metric": metric,
        "x_axis": x_axis,
        "sort_mode": sort_mode,
        "run_prefix": run_prefix or "",
        "baseline": BASELINE,
        "series": series,
    }


def _ml_calmar(r: dict) -> float | None:
    c = _safe_float(r.get("wf_calmar"))
    if c is not None:
        return c
    cagr = _safe_float(r.get("wf_cagr"))
    mdd = _safe_float(r.get("wf_max_dd"))
    if cagr is None or mdd is None or abs(mdd) < 1e-9:
        return None
    return cagr / abs(mdd)


def _latest_eval_for_run(run_id: str) -> dict | None:
    log_path = _resolve_log_path(run_id)
    if not log_path or not log_path.exists():
        return None
    records = _read_jsonl(log_path)
    evals = [r for r in records if r.get("event") == "eval"]
    if not evals:
        return None
    return evals[-1]


def _interaction_payload(run_spec: str | None = "latest", topk: int = 8, lookback_days: int = 252) -> dict:
    topk = max(3, min(int(topk), 20))
    lookback_days = max(60, min(int(lookback_days), 1000))
    log_path = _resolve_log_path(run_spec)
    if not log_path or not log_path.exists():
        return {"ok": False, "reason": "no_run_log"}

    records = _read_jsonl(log_path)
    evals = [r for r in records if r.get("event") == "eval"]
    if not evals:
        return {"ok": False, "reason": "no_eval_records"}
    ev = evals[-1]
    et = ev.get("eval_test") or {}
    tickers = et.get("tickers") or []
    weights = et.get("mean_weights") or []
    if not tickers or not weights or len(tickers) != len(weights):
        return {"ok": False, "reason": "missing_weights_or_tickers"}

    ranked_idx = sorted(range(len(tickers)), key=lambda i: abs(float(weights[i])), reverse=True)[:topk]
    sel_tickers = [str(tickers[i]) for i in ranked_idx]
    sel_weights = [float(weights[i]) for i in ranked_idx]

    if not STOCK_PRICES.exists():
        return {
            "ok": False,
            "reason": "stock_prices_not_found",
            "tickers": sel_tickers,
            "weights": sel_weights,
        }

    try:
        import polars as pl  # local import: dashboard can still run without polars in other endpoints

        df = (
            pl.scan_parquet(STOCK_PRICES)
            .filter(pl.col("ticker").is_in(sel_tickers))
            .select(["date", "ticker", "price"])
            .collect()
        )
        if df.is_empty():
            return {"ok": False, "reason": "no_price_rows", "tickers": sel_tickers, "weights": sel_weights}
        if "date" not in df.columns or "ticker" not in df.columns or "price" not in df.columns:
            return {"ok": False, "reason": "invalid_price_schema", "tickers": sel_tickers, "weights": sel_weights}

        df = df.sort(["ticker", "date"]).with_columns(
            (pl.col("price") / pl.col("price").shift(1) - 1.0).over("ticker").alias("ret")
        )
        df = df.drop_nulls(["ret"])
        if df.is_empty():
            return {"ok": False, "reason": "no_returns", "tickers": sel_tickers, "weights": sel_weights}

        piv = (
            df.select(["date", "ticker", "ret"])
            .pivot(index="date", columns="ticker", values="ret")
            .sort("date")
            .tail(lookback_days)
            .fill_null(0.0)
        )
        cols = [c for c in piv.columns if c != "date" and c in sel_tickers]
        if len(cols) < 2:
            return {"ok": False, "reason": "not_enough_tickers", "tickers": cols, "weights": sel_weights}
        mat = piv.select(cols).to_numpy()
        if mat.shape[0] < 5:
            return {"ok": False, "reason": "not_enough_rows", "tickers": cols, "weights": sel_weights}
        corr = np.corrcoef(mat, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)

        w_map = {t: w for t, w in zip(sel_tickers, sel_weights)}
        return {
            "ok": True,
            "run_id": ev.get("run_id"),
            "step": ev.get("step"),
            "tickers": cols,
            "weights": [float(w_map.get(t, 0.0)) for t in cols],
            "corr": corr.round(4).tolist(),
        }
    except Exception as exc:
        return {"ok": False, "reason": f"interaction_error: {exc}"}


def _series_metrics_from_returns(ret: np.ndarray) -> dict:
    if ret.size == 0:
        return {"cagr": None, "max_dd": None, "calmar": None}
    eq = np.cumprod(1.0 + ret, dtype=np.float64)
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / np.maximum(peak, 1e-9)
    max_dd = float(np.min(dd)) if dd.size else 0.0
    n = ret.size
    cagr = float((eq[-1] ** (252.0 / max(n, 1))) - 1.0)
    calmar = float(cagr / max(abs(max_dd), 1e-6)) if max_dd < 0 else 0.0
    return {"cagr": cagr, "max_dd": max_dd, "calmar": calmar}


def _extract_profile_seed(run_id: str) -> tuple[str, int | None]:
    rid = str(run_id or "")
    m = re.match(r"^(race_(safe|balanced|aggressive))(?:_s(\d+))?$", rid)
    if not m:
        return rid, None
    prof = m.group(1)
    seed = int(m.group(3)) if m.group(3) else None
    return prof, seed


def _reality_check_payload(limit: int = 200) -> dict:
    rows = _leaderboard_rows(limit=max(10, min(limit, 500)), sort_mode="best")
    rl_rows = [r for r in rows if str(r.get("run_id", "")).startswith("race_")]
    if not rl_rows:
        return {"ok": False, "reason": "no_race_rows"}

    # Champion RL based on best calmar (to align with "Merged Ranking: best first"),
    # then fallback to latest calmar when best is missing.
    def _champion_score(row: dict) -> float:
        bc = _safe_float(row.get("best_calmar"))
        if bc is not None:
            return float(bc)
        lc = _safe_float(row.get("latest_calmar"))
        if lc is not None:
            return float(lc)
        return -1e9

    rl_champ = sorted(
        rl_rows,
        key=_champion_score,
        reverse=True,
    )[0]
    rid = str(rl_champ.get("run_id") or "")
    ev = _latest_eval_for_run(rid) or {}
    et = ev.get("eval_test") or {}
    tickers = list(et.get("tickers") or [])
    weights = np.asarray(et.get("mean_weights") or [], dtype=np.float64)
    top_weight = float(np.max(np.abs(weights))) if weights.size else None

    ml_payload = _legacy_compare_payload(limit=200, ml_id_family="v")
    ml_rows = [r for r in ml_payload.get("rows", []) if r.get("source") == "ML"]
    ml_best = sorted(ml_rows, key=lambda x: float(x.get("calmar") or -1e9), reverse=True)[0] if ml_rows else None

    spy_metrics = {"cagr": None, "max_dd": None, "calmar": None}
    ew_metrics = {"cagr": None, "max_dd": None, "calmar": None}
    if STOCK_PRICES.exists():
        try:
            import polars as pl

            if tickers:
                px = (
                    pl.scan_parquet(STOCK_PRICES)
                    .filter(pl.col("ticker").is_in(tickers + ["SPY"]))
                    .select(["date", "ticker", "price"])
                    .collect()
                )
                if not px.is_empty():
                    r = px.sort(["ticker", "date"]).with_columns(
                        (pl.col("price") / pl.col("price").shift(1) - 1.0).over("ticker").alias("ret")
                    ).drop_nulls(["ret"])
                    if not r.is_empty():
                        spy = r.filter(pl.col("ticker") == "SPY").select("ret").to_series().to_numpy()
                        if spy.size:
                            spy_metrics = _series_metrics_from_returns(spy)
                        ew = (
                            r.filter(pl.col("ticker").is_in(tickers))
                            .group_by("date")
                            .agg(pl.col("ret").mean().alias("ret"))
                            .sort("date")
                            .select("ret")
                            .to_series()
                            .to_numpy()
                        )
                        if ew.size:
                            ew_metrics = _series_metrics_from_returns(ew)
        except Exception:
            pass

    # Seed dispersion: rows that follow race_*_sNN naming.
    disp: dict[str, dict] = {}
    by_prof: dict[str, list[dict]] = {}
    for r in rows:
        prof, seed = _extract_profile_seed(str(r.get("run_id") or ""))
        if seed is None:
            continue
        by_prof.setdefault(prof, []).append(r)
    for prof, rr in by_prof.items():
        cm = np.asarray([float(x.get("latest_calmar") or np.nan) for x in rr], dtype=np.float64)
        cg = np.asarray([float(((_latest_eval_for_run(str(x.get("run_id") or "")) or {}).get("eval_test") or {}).get("mean_cagr") or np.nan) for x in rr], dtype=np.float64)
        dd = np.asarray([float(((_latest_eval_for_run(str(x.get("run_id") or "")) or {}).get("eval_test") or {}).get("mean_maxdd") or np.nan) for x in rr], dtype=np.float64)
        disp[prof] = {
            "n": len(rr),
            "mean_calmar": float(np.nanmean(cm)) if cm.size else None,
            "std_calmar": float(np.nanstd(cm)) if cm.size else None,
            "mean_cagr": float(np.nanmean(cg)) if cg.size else None,
            "std_cagr": float(np.nanstd(cg)) if cg.size else None,
            "mean_maxdd": float(np.nanmean(dd)) if dd.size else None,
            "std_maxdd": float(np.nanstd(dd)) if dd.size else None,
        }

    # Cost sensitivity from run_id tags like *_tc5bps, *_tc10bps ...
    cost_points = []
    for r in rows:
        rid = str(r.get("run_id") or "")
        m = re.search(r"_tc(\d+)bps", rid)
        if not m:
            continue
        cost_points.append({"run_id": rid, "cost_bps": int(m.group(1)), "latest_calmar": r.get("latest_calmar")})
    cost_points.sort(key=lambda x: (x["cost_bps"], str(x["run_id"])))

    return {
        "ok": True,
        "champion_rl": {
            "run_id": rid,
            "latest_calmar": _safe_float(rl_champ.get("latest_calmar")) if _safe_float(rl_champ.get("latest_calmar")) is not None else _safe_float(rl_champ.get("best_calmar")),
            "best_calmar": rl_champ.get("best_calmar"),
            "cagr": et.get("mean_cagr"),
            "max_dd": et.get("mean_maxdd"),
            "turnover": et.get("mean_step_turnover"),
            "top_weight": top_weight,
        },
        "best_ml": ml_best,
        "benchmarks": {"spy": spy_metrics, "equal_weight": ew_metrics},
        "seed_dispersion": disp,
        "cost_sensitivity": cost_points,
    }


def _legacy_compare_payload(limit: int = 20, ml_id_family: str = "v") -> dict:
    lim = max(1, min(limit, 100))
    family = (ml_id_family or "v").strip().lower()
    if family not in {"v", "t", "all"}:
        family = "v"

    def _family_ok(version: str) -> bool:
        is_v = version.startswith("V")
        is_t = version.startswith("T")
        if family == "v":
            return is_v
        if family == "t":
            return is_t
        return is_v or is_t

    # Merge ML rows from multiple sources with deterministic priority:
    # recovery_v > recovery_optuna > raw_jsonl
    merged_ml: dict[str, dict] = {}

    def _upsert_ml(row: dict, priority: int) -> None:
        key = str(row.get("id") or "")
        if not key:
            return
        prev = merged_ml.get(key)
        if prev is None:
            row["_priority"] = priority
            merged_ml[key] = row
            return
        prev_p = int(prev.get("_priority", 0))
        if priority > prev_p:
            row["_priority"] = priority
            merged_ml[key] = row
            return
        if priority == prev_p:
            # Tie-break by timestamp when available.
            prev_ts = str(prev.get("as_of") or "")
            now_ts = str(row.get("as_of") or "")
            if now_ts > prev_ts:
                row["_priority"] = priority
                merged_ml[key] = row

    # Source A: reconstructed V1..V103 summary
    for r in _read_csv_rows(RECOVERY_V_SUMMARY):
        version = str(r.get("ID") or "")
        if not _family_ok(version):
            continue
        _upsert_ml(
            {
                "source": "ML",
                "id": version,
                "name": str(r.get("Name") or version),
                "calmar": _safe_float(r.get("Calmar")),
                "cagr": _safe_float(r.get("CAGR")),
                "max_dd": _safe_float(r.get("Max DD")),
                "sharpe": _safe_float(r.get("Sharpe")),
                "as_of": None,
                "meta": {"origin": "recovery_v1_103", "source": r.get("Source")},
            },
            priority=30,
        )

    # Source B: reconstructed Optuna summary (mostly Txxxx + run info)
    for r in _read_csv_rows(RECOVERY_OPTUNA_SUMMARY):
        version = str(r.get("ID") or "")
        if not _family_ok(version):
            continue
        _upsert_ml(
            {
                "source": "ML",
                "id": version,
                "name": str(r.get("Name") or version),
                "calmar": _safe_float(r.get("Calmar")),
                "cagr": _safe_float(r.get("CAGR")),
                "max_dd": _safe_float(r.get("Max DD")),
                "sharpe": _safe_float(r.get("Sharpe")),
                "as_of": r.get("Generated At"),
                "meta": {
                    "origin": "recovery_optuna",
                    "status": r.get("Status"),
                    "run_id": r.get("Run ID"),
                    "lane": r.get("Lane"),
                    "owner": r.get("Owner"),
                },
            },
            priority=20,
        )

    # Source C: raw experiments.jsonl fallback
    for r in _read_jsonl(ML_VLAB_LOG):
        if (r.get("status") or "ok") != "ok":
            continue
        version = str(r.get("version") or "")
        if not _family_ok(version):
            continue
        _upsert_ml(
            {
                "source": "ML",
                "id": str(version or r.get("name") or "unknown"),
                "name": str(r.get("name") or ""),
                "calmar": _ml_calmar(r),
                "cagr": _safe_float(r.get("wf_cagr")),
                "max_dd": _safe_float(r.get("wf_max_dd")),
                "sharpe": _safe_float(r.get("wf_sharpe")),
                "as_of": r.get("generated_at"),
                "meta": {
                    "origin": "ml_vlab_jsonl",
                    "windows": r.get("windows"),
                    "lane": r.get("lane"),
                    "owner": r.get("owner"),
                },
            },
            priority=10,
        )

    ml_rows_full = list(merged_ml.values())
    ml_rows_full.sort(
        key=lambda x: (
            -(x["calmar"] if x["calmar"] is not None else -1e9),
            str(x["id"]),
        )
    )
    ml_rows = ml_rows_full[:lim]
    missing_versions: list[str] = []
    catalog_versions: list[str] = []
    if family in {"v", "all"}:
        catalog_versions = _load_version_catalog()
        present_v = {str(x["id"]) for x in ml_rows_full if str(x["id"]).startswith("V")}
        missing_versions = [v for v in catalog_versions if v not in present_v]

    rl_rows: list[dict] = []
    for r in _leaderboard_rows(limit=lim, sort_mode="best"):
        rid = str(r.get("run_id") or "")
        latest = _latest_eval_for_run(rid)
        et = (latest or {}).get("eval_test") or {}
        cagr_rl = _safe_float(et.get("mean_cagr"))
        mdd_rl = _safe_float(et.get("mean_maxdd"))
        sharpe_rl = _safe_float(et.get("mean_sharpe_tick_rolling"))
        sharpe_source = "tick_rolling"
        if sharpe_rl is None:
            sharpe_rl = _safe_float(et.get("mean_sharpe_episode"))
            sharpe_source = "episode" if sharpe_rl is not None else "missing"
        rl_rows.append(
            {
                "source": "RL",
                "id": rid,
                "name": str(r.get("algo") or "RL"),
                "calmar": _safe_float(r.get("best_calmar")),
                "cagr": cagr_rl,
                "max_dd": mdd_rl,
                "sharpe": sharpe_rl,
                "as_of": (latest or {}).get("ts"),
                "meta": {
                    "latest_calmar": _safe_float(r.get("latest_calmar")),
                    "n_evals": r.get("n_evals"),
                    "training_active": bool(r.get("training_active")),
                    "sharpe_source": sharpe_source,
                },
            }
        )

    rows = sorted(
        ml_rows + rl_rows,
        key=lambda x: (-(x["calmar"] if x["calmar"] is not None else -1e9), x["source"], x["id"]),
    )[: lim * 2]

    best_ml = max((x["calmar"] for x in ml_rows if x["calmar"] is not None), default=None)
    best_rl = max((x["calmar"] for x in rl_rows if x["calmar"] is not None), default=None)
    v76 = next((x for x in ml_rows_full if str(x.get("id")) == "V76"), None)
    v76_calmar = _safe_float((v76 or {}).get("calmar"))
    benchmark_calmar = v76_calmar if v76_calmar is not None else best_ml

    return {
        "baseline": BASELINE,
        "ml_log_path": str(ML_VLAB_LOG),
        "ml_available": ML_VLAB_LOG.exists(),
        "recovery_files": {
            "v1_103_summary": str(RECOVERY_V_SUMMARY),
            "v1_103_available": RECOVERY_V_SUMMARY.exists(),
            "optuna_summary": str(RECOVERY_OPTUNA_SUMMARY),
            "optuna_available": RECOVERY_OPTUNA_SUMMARY.exists(),
        },
        "ml_id_family": family,
        "limit": lim,
        "totals": {"ml": len(ml_rows), "rl": len(rl_rows)},
        "best": {"ml_calmar": best_ml, "rl_calmar": best_rl},
        "benchmarks": {
            "t00006_calmar": _safe_float(BASELINE.get("calmar")),
            "v76_calmar": v76_calmar,
            "best_ml_calmar": best_ml,
            "reference_calmar": benchmark_calmar,
            "reference_label": "V76" if v76_calmar is not None else "Best ML",
        },
        "coverage": {
            "v_catalog_count": len(catalog_versions),
            "v_present_count": len(catalog_versions) - len(missing_versions) if catalog_versions else None,
            "v_missing_count": len(missing_versions),
            "v_missing_examples": missing_versions[:20],
        },
        "rows": rows,
    }


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            self._serve_file(DASHBOARD_DIR / "index.html", "text/html; charset=utf-8")

        elif path == "/leaderboard.html":
            self._serve_file(DASHBOARD_DIR / "leaderboard.html", "text/html; charset=utf-8")

        elif path == "/btc.html":
            self._serve_file(DASHBOARD_DIR / "btc.html", "text/html; charset=utf-8")

        elif path == "/compare_legacy.html":
            self._serve_file(DASHBOARD_DIR / "compare_legacy.html", "text/html; charset=utf-8")

        elif path == "/api/logs":
            self._serve_json(_read_jsonl(TRAIN_LOG))

        elif path == "/api/status":
            run_spec = (qs.get("run") or ["latest"])[0]
            log_path = _resolve_log_path(run_spec)
            if log_path is None:
                self._serve_json(
                    {
                        "training_active": False,
                        "n_evals": 0,
                        "latest": {},
                        "baseline": BASELINE,
                        "targets": TARGETS,
                        "eval_records": [],
                        "run_id": None,
                        "error": "no_run_logs",
                        "hint": "Start training (experiments/runs/<run_id>/train_log.jsonl)",
                    }
                )
                return
            records = _read_jsonl(log_path)
            status = _build_status(records)
            status["log_file"] = str(log_path.relative_to(ROOT))
            self._serve_json(status)

        elif path == "/api/runs":
            run_prefix = (qs.get("run_prefix") or [""])[0]
            payload = []
            for run_id, path, mtime in _discover_run_logs():
                if run_prefix and not str(run_id).startswith(run_prefix):
                    continue
                payload.append(
                    {
                        "run_id": run_id,
                        "path": str(path.relative_to(ROOT)),
                        "mtime": mtime,
                    }
                )
            self._serve_json({"runs": payload})

        elif path == "/api/leaderboard":
            lim = int((qs.get("limit") or ["20"])[0])
            lim = max(1, min(lim, 50))
            sort_mode = (qs.get("sort") or ["best"])[0]
            run_prefix = (qs.get("run_prefix") or [""])[0]
            rows = _leaderboard_rows(limit=lim, sort_mode=sort_mode, run_prefix=run_prefix)
            self._serve_json(
                {"baseline": BASELINE, "targets": TARGETS, "runs": rows, "sort_mode": sort_mode, "run_prefix": run_prefix}
            )

        elif path == "/api/compare":
            lim = int((qs.get("limit") or ["20"])[0])
            lim = max(1, min(lim, 30))
            metric = (qs.get("metric") or ["mean_calmar"])[0]
            x_axis = (qs.get("x_axis") or ["pct"])[0]
            sort_mode = (qs.get("sort") or ["best"])[0]
            run_prefix = (qs.get("run_prefix") or [""])[0]
            self._serve_json(
                _compare_payload(limit=lim, metric=metric, x_axis=x_axis, sort_mode=sort_mode, run_prefix=run_prefix)
            )

        elif path == "/api/gpu":
            self._serve_json(_gpu_metrics())

        elif path == "/api/legacy-compare":
            lim = int((qs.get("limit") or ["20"])[0])
            family = (qs.get("ml_id_family") or ["v"])[0]
            self._serve_json(_legacy_compare_payload(limit=lim, ml_id_family=family))

        elif path == "/api/interaction":
            run_spec = (qs.get("run") or ["latest"])[0]
            topk = int((qs.get("topk") or ["8"])[0])
            lookback = int((qs.get("lookback_days") or ["252"])[0])
            self._serve_json(_interaction_payload(run_spec=run_spec, topk=topk, lookback_days=lookback))

        elif path == "/api/reality-check":
            lim = int((qs.get("limit") or ["200"])[0])
            self._serve_json(_reality_check_payload(limit=lim))

        else:
            self.send_response(404)
            self.end_headers()

    def _serve_json(self, data):
        body = json.dumps(data, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, path: Path, content_type: str):
        if not path.exists():
            self.send_response(404)
            self.end_headers()
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description="RL Training Dashboard Server")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", default="localhost")
    args = parser.parse_args()

    os.chdir(ROOT)

    server = HTTPServer((args.host, args.port), DashboardHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Dashboard running at  {url}")
    print(f"  Single run     {url}/")
    print(f"  Leaderboard    {url}/leaderboard.html")
    print(f"  BTC Board      {url}/btc.html")
    print(f"  RL vs ML       {url}/compare_legacy.html")
    print(f"Run logs under    {RUNS_DIR.relative_to(ROOT)}/")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")


if __name__ == "__main__":
    main()
