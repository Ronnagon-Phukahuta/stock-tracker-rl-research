"""Export the best RL model as a frozen config for stock-tracker production.

When the RL agent beats T00006 (Calmar > 1.40, CAGR > 18%), this script:
1. Reads the model's evaluation record from experiments.jsonl.
2. Packages metadata into a YAML config mirroring stock-tracker's
   v4_production_candidate.yaml format.
3. Copies the .zip model weights alongside the config.
4. Optionally writes directly to stock-tracker's sandbox/ml_vlab/configs/.

Usage
-----
# Write to stock-rl-research output dir only
python scripts/freeze_best.py --model experiments/checkpoints/best/model.zip

# Write directly into stock-tracker repo
python scripts/freeze_best.py \
    --model experiments/checkpoints/best/model.zip \
    --output ../stock-tracker/sandbox/ml_vlab/configs/v4_rl_production_candidate.yaml
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EXPERIMENTS_LOG = ROOT / "experiments" / "experiments.jsonl"
DEFAULT_OUTPUT = ROOT / "experiments" / "frozen" / "v4_rl_production_candidate.yaml"


T00006_BASELINE = {
    "cagr": 0.1376,
    "max_drawdown": -0.1072,
    "calmar": 1.2829,
    "win_rate": 0.473,
    "sharpe": 1.1039,
}


def _load_best_eval(model_path: str) -> dict | None:
    """Find the most recent eval record for this model in experiments.jsonl."""
    if not EXPERIMENTS_LOG.exists():
        return None
    target_path = str(Path(model_path).resolve())
    target_posix = target_path.replace("\\", "/")
    best = None
    for line in EXPERIMENTS_LOG.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if rec.get("source") != "rl_nbody_eval":
            continue
        rec_model = str(rec.get("model_path") or "").strip()
        if not rec_model:
            continue
        rec_abs = str((ROOT / rec_model).resolve()) if not Path(rec_model).is_absolute() else str(Path(rec_model).resolve())
        rec_posix = rec_abs.replace("\\", "/")
        if rec_abs == target_path or rec_posix == target_posix:
            if best is None or rec.get("agg_calmar", 0) > best.get("agg_calmar", 0):
                best = rec
    return best


def freeze(
    model_path: str,
    output_path: str | None = None,
    env_config: str = "configs/env_config.yaml",
    label: str | None = None,
) -> Path:
    model_path = str(Path(model_path).resolve())
    output_path = Path(output_path) if output_path else DEFAULT_OUTPUT

    # Load eval record.
    eval_rec = _load_best_eval(model_path)
    if eval_rec is None:
        print("No eval record found. Run scripts/evaluate.py first.")
        print("Proceeding with minimal metadata only.")
        eval_rec = {}

    agg_calmar = eval_rec.get("agg_calmar", 0.0)
    agg_cagr = eval_rec.get("agg_cagr", 0.0)
    agg_maxdd = eval_rec.get("agg_maxdd", 0.0)

    # Sanity check: warn if not actually better than T00006.
    beats = eval_rec.get("beats_t00006", False)
    if not beats:
        print(f"[WARN] Model has not beaten T00006 baseline yet:")
        print(f"       Calmar {agg_calmar:.4f} (need 1.40) | CAGR {agg_cagr * 100:.1f}% (need 18%)")
        print(f"       Freezing anyway (you may want to continue training).")
    else:
        print(f"[OK] Model BEATS T00006: Calmar {agg_calmar:.4f} > 1.40, CAGR {agg_cagr * 100:.1f}% > 18%")

    # Load env config for tickers etc.
    env_cfg = {}
    env_cfg_path = ROOT / env_config
    if env_cfg_path.exists():
        env_cfg = yaml.safe_load(env_cfg_path.read_text(encoding="utf-8")) or {}

    run_id = eval_rec.get("run_id", "unknown")
    locked_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    label = label or f"rl_nbody_{locked_date}"

    frozen_cfg = {
        "# Frozen RL + N-Body production candidate": None,
        "# Locked": locked_date,
        "# To plug into stock-tracker:": None,
        "#   cp this file to stock-tracker/sandbox/ml_vlab/configs/v4_rl_production_candidate.yaml": None,
        "meta": {
            "source_type": "rl_nbody",
            "source_run_id": run_id,
            "source_model_path": model_path,
            "locked_date": locked_date,
            "label": label,
        },
        "algorithm": eval_rec.get("algorithm", "sac"),
        "tickers": env_cfg.get("tickers", []),
        "n_assets": eval_rec.get("n_assets", len(env_cfg.get("tickers", []))),
        "performance": {
            "wf_calmar": round(agg_calmar, 4),
            "wf_cagr": round(agg_cagr, 4),
            "wf_maxdd": round(agg_maxdd, 4),
            "wf_win_rate": round(eval_rec.get("agg_win_rate", 0.0), 4),
            "n_folds": eval_rec.get("n_folds", 0),
            "dd_gate_pass_rate": round(eval_rec.get("dd_gate_pass_rate", 0.0), 3),
        },
        "baseline_t00006": T00006_BASELINE,
        "beats_baseline": beats,
        "inference": {
            "features_path": env_cfg.get("features_path", "data/features/ml_features.parquet"),
            "episode_length": env_cfg.get("episode_length", 252),
            "lambda_dd": env_cfg.get("lambda_dd", 2.0),
            "max_drawdown_hard": env_cfg.get("max_drawdown_hard", -0.25),
            "transaction_cost": env_cfg.get("transaction_cost", 0.0005),
        },
        "model": {
            "path": model_path,
            "framework": "stable-baselines3",
        },
    }

    # Write frozen YAML.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Remove None-keyed entries (used as comments above).
    clean_cfg = {k: v for k, v in frozen_cfg.items() if v is not None and not k.startswith("#")}

    output_path.write_text(
        f"# Frozen RL + N-Body production candidate\n"
        f"# Locked: {locked_date}\n"
        f"# Calmar: {agg_calmar:.4f}  CAGR: {agg_cagr * 100:.1f}%  MaxDD: {agg_maxdd * 100:.1f}%\n"
        f"# Run: python scripts/evaluate.py --model {model_path}\n\n"
        + yaml.dump(clean_cfg, sort_keys=False, allow_unicode=True, default_flow_style=False),
        encoding="utf-8",
    )

    # Copy model weights alongside the config.
    model_zip = Path(model_path)
    if model_zip.suffix != ".zip":
        model_zip = Path(str(model_path) + ".zip")
    if model_zip.exists():
        dest_model = output_path.parent / model_zip.name
        shutil.copy2(str(model_zip), str(dest_model))
        print(f"Model weights copied to: {dest_model}")

    print(f"\nFrozen config written to: {output_path}")
    print("\nTo integrate into stock-tracker:")
    print(f"  cp {output_path} ../stock-tracker/sandbox/ml_vlab/configs/v4_rl_production_candidate.yaml")
    print(f"  cp {output_path.parent}/{model_zip.name} ../stock-tracker/data/models/rl/")
    print("\nThen update paper_bot_weekday.yml:")
    print("  PAPER_BOT_STRATEGY_PREFERRED_VERSION: RL_v1")

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze best RL model for stock-tracker production")
    parser.add_argument("--model", required=True, help="Path to trained model .zip")
    parser.add_argument("--output", default=None, help="Output YAML path (default: experiments/frozen/)")
    parser.add_argument("--env-config", default="configs/env_config.yaml")
    parser.add_argument("--label", default=None, help="Human label for this frozen version")
    args = parser.parse_args()

    freeze(
        model_path=args.model,
        output_path=args.output,
        env_config=args.env_config,
        label=args.label,
    )


if __name__ == "__main__":
    main()
