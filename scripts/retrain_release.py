"""One-command retrain release pipeline for RL production handoff.

This wrapper runs the common post-training steps in order:
1) sync latest data from GCS
2) walk-forward evaluate
3) backfill Sharpe
4) freeze candidate config
5) publish rl_live_signals.parquet (optional GCS upload)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def _resolve_model_path(run_id: str, override: str | None) -> Path:
    if override:
        p = Path(override)
        return p if p.is_absolute() else ROOT / p
    p = ROOT / "experiments" / "checkpoints" / run_id / "final.zip"
    if p.exists():
        return p
    raise FileNotFoundError(f"Model not found: {p}")


def _resolve_env_config(run_id: str, override: str | None) -> Path:
    if override:
        p = Path(override)
        return p if p.is_absolute() else ROOT / p
    rid = run_id.lower()
    if "race_aggressive" in rid:
        return ROOT / "configs" / "env_config_race_aggressive.yaml"
    if "race_balanced" in rid:
        return ROOT / "configs" / "env_config_race_balanced.yaml"
    if "race_safe" in rid:
        return ROOT / "configs" / "env_config_race_safe.yaml"
    return ROOT / "configs" / "env_config.yaml"


def _run(cmd: list[str], dry_run: bool) -> None:
    print("\n$ " + " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run sync->evaluate->backfill->freeze->publish pipeline")
    ap.add_argument("--run-id", required=True, help="Run id, e.g. race_aggressive_s11_200k")
    ap.add_argument("--model", default=None, help="Override model zip path")
    ap.add_argument("--env-config", default=None, help="Override env config path")
    ap.add_argument("--backfill-episodes", type=int, default=300)
    ap.add_argument("--label", default=None, help="Freeze label (default: <run-id>_release_<date>)")
    ap.add_argument("--frozen-output", default=None, help="Frozen yaml output path")
    ap.add_argument(
        "--gcs-uri",
        default="gs://stock-tracker-data/data/operational/rl_live_signals.parquet",
    )
    ap.add_argument("--publish-no-upload", action="store_true")
    ap.add_argument("--skip-sync", action="store_true", help="Skip scripts/sync_data.py pre-step")
    ap.add_argument("--skip-evaluate", action="store_true")
    ap.add_argument("--skip-backfill", action="store_true")
    ap.add_argument("--skip-freeze", action="store_true")
    ap.add_argument("--skip-publish", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    run_id = str(args.run_id).strip()
    if not run_id:
        raise ValueError("--run-id is required")

    model = _resolve_model_path(run_id, args.model)
    env_cfg = _resolve_env_config(run_id, args.env_config)
    if not env_cfg.exists():
        raise FileNotFoundError(f"Env config not found: {env_cfg}")

    today = datetime.now(timezone.utc).strftime("%Y%m%d")
    label = args.label or f"{run_id}_release_{today}"
    frozen_output = (
        Path(args.frozen_output)
        if args.frozen_output
        else ROOT / "experiments" / "frozen" / f"v4_{run_id}.yaml"
    )
    if not frozen_output.is_absolute():
        frozen_output = ROOT / frozen_output

    if not args.skip_sync:
        _run(
            [
                PY,
                "scripts/sync_data.py",
            ],
            dry_run=args.dry_run,
        )

    if not args.skip_evaluate:
        _run(
            [
                PY,
                "scripts/evaluate.py",
                "--model",
                str(model),
                "--env-config",
                str(env_cfg),
            ],
            dry_run=args.dry_run,
        )

    if not args.skip_backfill:
        _run(
            [
                PY,
                "scripts/backfill_sharpe.py",
                "--runs",
                run_id,
                "--episodes",
                str(max(1, int(args.backfill_episodes))),
                "--env-config",
                str(env_cfg),
            ],
            dry_run=args.dry_run,
        )

    if not args.skip_freeze:
        _run(
            [
                PY,
                "scripts/freeze_best.py",
                "--model",
                str(model),
                "--env-config",
                str(env_cfg),
                "--label",
                label,
                "--output",
                str(frozen_output),
            ],
            dry_run=args.dry_run,
        )

    if not args.skip_publish:
        cmd = [
            PY,
            "scripts/publish_rl_live_signals.py",
            "--model",
            str(model),
            "--env-config",
            str(env_cfg),
            "--frozen-config",
            str(frozen_output),
            "--gcs-uri",
            str(args.gcs_uri),
        ]
        if args.publish_no_upload:
            cmd.append("--no-upload")
        _run(cmd, dry_run=args.dry_run)

    print("\n[DONE] Retrain release pipeline completed.")


if __name__ == "__main__":
    main()

