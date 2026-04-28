"""Walk-forward evaluation for RL agent vs T00006 baseline.

Mirrors the same evaluation methodology used in stock-tracker's ml_vlab:
- Splits data into sequential folds (train / test)
- Evaluates agent on each test fold using deterministic policy
- Computes CAGR, MaxDD, Calmar, Win Rate across all folds
- Compares aggregate metrics against T00006 baseline

Usage
-----
# Evaluate a trained model
python scripts/evaluate.py --model experiments/checkpoints/best/model.zip

# With custom config
python scripts/evaluate.py \
    --model experiments/checkpoints/best/model.zip \
    --env-config configs/env_config.yaml \
    --folds 8 \
    --test-months 3

Output
------
Prints a comparison table vs T00006 baseline.
Writes evaluation record to experiments/experiments.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from envs.portfolio_gym import PortfolioEnv
from envs.nbody_market import load_features


# ── T00006 baseline (from stock-tracker research) ─────────────────────────────

T00006_BASELINE = {
    "cagr": 0.1376,
    "max_drawdown": -0.1072,
    "calmar": 1.2829,
    "win_rate": 0.473,
    "sharpe": 1.1039,
}

TARGET = {
    "cagr": 0.18,
    "max_drawdown": -0.15,
    "calmar": 1.40,
}


# ── Walk-forward splitter ─────────────────────────────────────────────────────


def walk_forward_splits(
    total_steps: int,
    train_steps: int = 252,
    test_steps: int = 63,   # ~3 months
    step_size: int = 63,
) -> list[tuple[int, int, int, int]]:
    """Generate (train_start, train_end, test_start, test_end) index tuples."""
    splits = []
    t = 0
    while t + train_steps + test_steps <= total_steps:
        train_start = t
        train_end = t + train_steps
        test_start = train_end
        test_end = test_start + test_steps
        splits.append((train_start, train_end, test_start, test_end))
        t += step_size
    return splits


# ── Per-fold evaluation ───────────────────────────────────────────────────────


def evaluate_fold(
    agent,
    env: PortfolioEnv,
    test_start: int,
    test_steps: int,
) -> dict:
    """Run one test fold, return per-trade-like metrics."""
    obs, _ = env.reset(options={"start_t": test_start})
    portfolio_value = 1.0
    peak = 1.0
    max_dd = 0.0
    step_returns = []
    n_positive = 0
    steps = 0

    done = False
    while not done and steps < test_steps:
        action, _ = agent.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        step_ret = info.get("step_return", 0.0)
        step_returns.append(step_ret)
        if step_ret > 0:
            n_positive += 1
        portfolio_value = info.get("portfolio_value", portfolio_value)
        max_dd = min(max_dd, info.get("max_drawdown", 0.0))
        done = terminated or truncated
        steps += 1

    if steps == 0:
        return {"cagr": 0.0, "max_dd": 0.0, "calmar": 0.0, "win_rate": 0.0, "steps": 0}

    # Annualise return.
    total_return = portfolio_value - 1.0
    cagr = (1.0 + total_return) ** (252.0 / steps) - 1.0
    calmar = cagr / max(abs(max_dd), 1e-6) if max_dd < 0 else max(cagr, 0.0)
    win_rate = n_positive / steps

    return {
        "cagr": cagr,
        "max_dd": max_dd,
        "calmar": calmar,
        "win_rate": win_rate,
        "steps": steps,
        "total_return": total_return,
    }


# ── Main evaluation ───────────────────────────────────────────────────────────


def evaluate(
    model_path: str,
    env_config: str = "configs/env_config.yaml",
    n_folds: int | None = None,
    test_months: int = 3,
    train_months: int = 12,
) -> dict:
    """Run full walk-forward evaluation and print comparison vs T00006."""

    # Load agent.
    algo_guess = "sac"
    if "ppo" in str(model_path).lower():
        algo_guess = "ppo"

    # Episodes live in the held-out test calendar (same as training's eval callback).
    env = PortfolioEnv.from_config(env_config, episode_region="test")

    if algo_guess == "ppo":
        from agents.ppo_agent import load_ppo
        agent = load_ppo(model_path, env)
    else:
        from agents.sac_agent import load_sac
        agent = load_sac(model_path, env)

    print(f"\nEvaluating: {model_path}")
    print(f"Assets ({env.N}): {env.sim.tickers}")

    trading_days_per_month = 21
    train_steps = train_months * trading_days_per_month
    test_steps = test_months * trading_days_per_month

    splits = walk_forward_splits(
        total_steps=env.sim.T,
        train_steps=train_steps,
        test_steps=test_steps,
        step_size=test_steps,
    )

    cfg_path = Path(env_config)
    ecfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    wf = ecfg.get("walk_forward") if isinstance(ecfg, dict) else None
    if wf and wf.get("enabled", True):
        oos_lo = env._start_t_lo
        n0 = len(splits)
        splits = [s for s in splits if s[2] >= oos_lo]
        print(f"\n[OOS] kept {len(splits)}/{n0} folds (test_start index >= {oos_lo})")
        if not splits:
            print("No folds fall in the configured test window. "
                  "Try smaller --train-months or adjust walk_forward dates in env_config.yaml.")
            return {"error": "no_oos_folds", "splits_before_filter": n0}

    if n_folds is not None:
        splits = splits[-n_folds:]   # use most recent folds

    print(f"\nWalk-forward: {len(splits)} folds "
          f"(train={train_months}m, test={test_months}m)")
    print("-" * 60)

    fold_results = []
    for i, (_, _, test_start, test_end) in enumerate(splits):
        result = evaluate_fold(agent, env, test_start, test_steps)
        fold_results.append(result)
        print(
            f"  Fold {i + 1:2d} | CAGR {result['cagr'] * 100:+6.1f}% | "
            f"MaxDD {result['max_dd'] * 100:6.1f}% | "
            f"Calmar {result['calmar']:5.3f} | "
            f"Win {result['win_rate'] * 100:.0f}%"
        )

    # Aggregate metrics.
    agg_cagr = float(np.mean([r["cagr"] for r in fold_results]))
    agg_maxdd = float(np.min([r["max_dd"] for r in fold_results]))   # worst fold DD
    agg_calmar = float(np.mean([r["calmar"] for r in fold_results]))
    agg_win_rate = float(np.mean([r["win_rate"] for r in fold_results]))
    dd_gate_pass_rate = sum(1 for r in fold_results if r["max_dd"] >= -0.20) / len(fold_results)

    # Comparison table.
    b = T00006_BASELINE
    _pct = lambda v: f"{v * 100:+.1f}%"
    _delta = lambda a, b_val: f"{'▲' if a >= b_val else '▼'} {abs(a - b_val) * 100:.1f}pp"

    print(f"\n{'=' * 65}")
    print("WALK-FORWARD RESULTS vs T00006 BASELINE")
    print(f"{'=' * 65}")
    print(f"{'Metric':<25} {'RL Agent':>12} {'T00006':>12} {'Delta':>12}")
    print("-" * 65)
    print(f"{'CAGR (mean folds)':<25} {_pct(agg_cagr):>12} {_pct(b['cagr']):>12} {_delta(agg_cagr, b['cagr']):>12}")
    print(f"{'Max DD (worst fold)':<25} {_pct(agg_maxdd):>12} {_pct(b['max_drawdown']):>12}")
    print(f"{'Calmar (mean)':<25} {agg_calmar:>12.4f} {b['calmar']:>12.4f} {'▲' if agg_calmar >= b['calmar'] else '▼'} {abs(agg_calmar - b['calmar']):.4f}")
    print(f"{'Win Rate (mean)':<25} {_pct(agg_win_rate):>12} {_pct(b['win_rate']):>12}")
    print(f"{'DD-gate pass (DD>-20%)':<25} {dd_gate_pass_rate * 100:>11.0f}%")
    print("-" * 65)

    # Verdict.
    beats_calmar = agg_calmar >= TARGET["calmar"]
    beats_cagr = agg_cagr >= TARGET["cagr"]
    beats_dd = agg_maxdd >= TARGET["max_drawdown"]
    verdict = "BEATS T00006" if (beats_calmar and beats_cagr) else "Not yet better than T00006"
    print(f"\n  VERDICT: {verdict}")
    if beats_calmar and beats_cagr:
        print("  → Run scripts/freeze_best.py to export this model to stock-tracker.")
    else:
        gaps = []
        if not beats_calmar:
            gaps.append(f"Calmar {agg_calmar:.3f} (need {TARGET['calmar']})")
        if not beats_cagr:
            gaps.append(f"CAGR {agg_cagr * 100:.1f}% (need {TARGET['cagr'] * 100:.0f}%)")
        print(f"  → Gap: {', '.join(gaps)}")
    print(f"{'=' * 65}\n")

    # Log.
    run_id = f"eval_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    record = {
        "run_id": run_id,
        "model_path": model_path,
        "n_folds": len(fold_results),
        "agg_cagr": agg_cagr,
        "agg_maxdd": agg_maxdd,
        "agg_calmar": agg_calmar,
        "agg_win_rate": agg_win_rate,
        "dd_gate_pass_rate": dd_gate_pass_rate,
        "beats_t00006": beats_calmar and beats_cagr,
        "fold_results": fold_results,
        "baseline": T00006_BASELINE,
        "logged_at": datetime.now(timezone.utc).isoformat(),
        "source": "rl_nbody_eval",
    }
    log_path = ROOT / "experiments" / "experiments.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return record


# ── CLI ───────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward evaluation for RL portfolio agent")
    parser.add_argument("--model", required=True, help="Path to saved model (.zip)")
    parser.add_argument("--env-config", default="configs/env_config.yaml")
    parser.add_argument("--folds", type=int, default=None, help="Number of most-recent folds to use")
    parser.add_argument("--test-months", type=int, default=3)
    parser.add_argument("--train-months", type=int, default=12)
    args = parser.parse_args()

    evaluate(
        model_path=args.model,
        env_config=args.env_config,
        n_folds=args.folds,
        test_months=args.test_months,
        train_months=args.train_months,
    )


if __name__ == "__main__":
    main()
