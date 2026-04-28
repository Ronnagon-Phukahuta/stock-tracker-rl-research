# RL Retrain Release Playbook

This runbook is for low-frequency RL retrain cycles (monthly or every 2 months).
It assumes the live trading side already consumes `rl_live_signals.parquet` from GCS.

## Recommended cadence

- Retrain frequency: every 1-2 months
- Live signal publish frequency: daily (or before each bot run)

## Daily auto-publish (owned by stock-tracker)

Daily RL signal publish is owned by `stock-tracker` workflow:

- `stock-tracker/.github/workflows/rl_live_signal_publish.yml`

This keeps production secrets and scheduling in one place.

## 1) Train and pick candidate

Run your normal training flow (single run or multi-seed).  
Pick the candidate run id to release (example: `race_aggressive_s11_200k`).

## 2) One-command release pipeline

From `stock-rl-research`:

```powershell
python scripts/retrain_release.py --run-id race_aggressive_s11_200k --backfill-episodes 300
```

What this does:

1. `scripts/sync_data.py`
2. `scripts/evaluate.py`
3. `scripts/backfill_sharpe.py`
4. `scripts/freeze_best.py`
5. `scripts/publish_rl_live_signals.py` (upload to GCS)

## 3) Optional flags

- Dry-run command preview:

```powershell
python scripts/retrain_release.py --run-id race_aggressive_s11_200k --dry-run
```

- Skip upload (local signal only):

```powershell
python scripts/retrain_release.py --run-id race_aggressive_s11_200k --publish-no-upload
```

- Override env config:

```powershell
python scripts/retrain_release.py --run-id race_aggressive_s11_200k --env-config configs/env_config_race_aggressive.yaml
```

- Skip data sync (only when you already synced data):

```powershell
python scripts/retrain_release.py --run-id race_aggressive_s11_200k --skip-sync
```

## 4) Validate in stock-tracker

From `stock-tracker`:

```powershell
$env:SIGNAL_SOURCE="rl_live"
$env:RL_LIVE_SIGNALS_GCS_URI="gs://stock-tracker-data/data/operational/rl_live_signals.parquet"
python scripts/run_paper_bot_job.py --dry-run --max-orders 5
```

Expected:

- `ok: true`
- `signal_source: rl_live`
- `gcs_sync_ok: true`
- `order_count > 0`

## 5) Go live

Once dry-run looks good, run paper execution mode as usual:

```powershell
python scripts/run_paper_bot_job.py --max-orders 5 --broker-mode ibkr_paper
```

## Operational notes

- Daily pipeline date is used as freshness reference for RL live signals.
- Retrain is low-frequency; daily operation should focus on stable signal publish + bot execution.
- Keep one rollback candidate model and frozen config ready.

