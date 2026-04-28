"""Launch helper for multi-seed and transaction-cost stress runs.

Examples
--------
# Dry run commands only
python scripts/reality_batch.py --profiles aggressive --seeds 11,22,33,44,55 --dry-run

# Run sequentially (recommended to avoid resource contention)
python scripts/reality_batch.py --profiles all --seeds 11,22,33,44,55 --mode sequential

# Add cost sweep (bps) on aggressive profile
python scripts/reality_batch.py --profiles aggressive --seeds 11,22 --cost-bps 5,10,20,30 --mode sequential
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

PROFILE_MAP = {
    "safe": ("configs/rl_config_race_safe.yaml", "configs/env_config_race_safe.yaml"),
    "balanced": ("configs/rl_config_race_balanced.yaml", "configs/env_config_race_balanced.yaml"),
    "aggressive": ("configs/rl_config_race_aggressive.yaml", "configs/env_config_race_aggressive.yaml"),
}


def _parse_csv_ints(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _build_jobs(profiles: list[str], seeds: list[int], cost_bps: list[int]) -> list[dict]:
    jobs: list[dict] = []
    for p in profiles:
        rl_cfg, env_cfg = PROFILE_MAP[p]
        for sd in seeds:
            jobs.append(
                {
                    "profile": p,
                    "seed": sd,
                    "cost_bps": None,
                    "run_id": f"race_{p}_s{sd}",
                    "rl_config": rl_cfg,
                    "env_config": env_cfg,
                }
            )
            for bps in cost_bps:
                jobs.append(
                    {
                        "profile": p,
                        "seed": sd,
                        "cost_bps": bps,
                        "run_id": f"race_{p}_s{sd}_tc{bps}bps",
                        "rl_config": rl_cfg,
                        "env_config": env_cfg,
                    }
                )
    return jobs


def _cmd_for_job(job: dict) -> tuple[list[str], Path | None]:
    rl_path = ROOT / job["rl_config"]
    env_path = ROOT / job["env_config"]
    env_override_path: Path | None = None
    if job["cost_bps"] is not None:
        cfg = _load_yaml(env_path)
        cfg["transaction_cost"] = float(job["cost_bps"]) / 10_000.0
        tf = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=f"_{job['run_id']}.yaml",
            delete=False,
            encoding="utf-8",
        )
        with tf:
            yaml.safe_dump(cfg, tf, sort_keys=False, allow_unicode=False)
        env_override_path = Path(tf.name)
        env_path = env_override_path

    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train.py"),
        "--config",
        str(rl_path),
        "--env-config",
        str(env_path),
        "--run-id",
        str(job["run_id"]),
    ]
    return cmd, env_override_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch multi-seed + cost sweep runs")
    ap.add_argument("--profiles", default="aggressive", help="aggressive|safe|balanced|all")
    ap.add_argument("--seeds", default="11,22,33,44,55")
    ap.add_argument("--cost-bps", default="", help="comma list, e.g. 5,10,20,30")
    ap.add_argument("--mode", choices=["sequential", "print"], default="print")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    profiles = ["safe", "balanced", "aggressive"] if args.profiles == "all" else [x.strip() for x in args.profiles.split(",") if x.strip()]
    seeds = _parse_csv_ints(args.seeds)
    cost_bps = _parse_csv_ints(args.cost_bps) if args.cost_bps else []
    jobs = _build_jobs(profiles, seeds, cost_bps)
    print(f"Prepared {len(jobs)} jobs.")

    temp_files: list[Path] = []
    for i, job in enumerate(jobs, start=1):
        cmd, tmp = _cmd_for_job(job)
        if tmp is not None:
            temp_files.append(tmp)
        print(f"[{i:02d}] {job['run_id']} :: {' '.join(cmd)}")
        if args.mode == "sequential" and not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, check=False)

    for p in temp_files:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    main()

