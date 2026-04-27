# stock-rl-research

GPU-accelerated portfolio research using **Reinforcement Learning** + **N-Body Simulation**.

Research sandbox that consumes data from `stock-tracker` and, when a model beats the T00006 baseline,
exports a frozen config back into `stock-tracker`'s production pipeline.

## Concept

Each stock/asset is modelled as a **particle** in return-space:

| Physics | Finance |
|---|---|
| Mass | Relative position size / market weight |
| Position (2D) | `[return_5d, return_20d]` |
| Velocity | Rate of change of returns (momentum) |
| Gravitational force | Rolling correlation between assets |
| Kinetic energy | Portfolio-level volatility |
| Potential energy | Correlation tension in universe |
| Center of mass | Weighted average market return |

An RL agent (PPO/SAC) observes the N-Body physics state + portfolio state, then decides
how to rebalance each period to maximise **Calmar ratio** (CAGR / |MaxDD|).

## Baseline to beat

| Metric | T00006 (LightGBM) | Target |
|---|---|---|
| CAGR | 13.8% | > 18% |
| Max DD | -10.7% | < -15% |
| Calmar | 1.28 | > 1.40 |

## Setup

```bash
# 1. Create venv
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/Mac

# 2. Install CPU dependencies first
pip install -r requirements.txt

# 3. JAX with CUDA (RTX 4060 / CUDA 12)
pip install "jax[cuda12]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html

# 4. Sync data from stock-tracker GCS
python scripts/sync_data.py
```

## Quick Start

```bash
# Train RL agent (uses GPU if available)
python scripts/train.py --config configs/rl_config.yaml

# Walk-forward evaluation vs T00006 baseline
python scripts/evaluate.py --model experiments/best_model/

# When model beats T00006: export frozen config back to stock-tracker
python scripts/freeze_best.py --model experiments/best_model/ \
    --output ../stock-tracker/sandbox/ml_vlab/configs/v4_rl_production_candidate.yaml
```

## Project Structure

```
stock-rl-research/
├── envs/
│   ├── nbody_market.py        # JAX N-Body simulation (GPU)
│   └── portfolio_gym.py       # Gymnasium env wrapper
├── agents/
│   ├── ppo_agent.py           # PPO setup (stable-baselines3)
│   └── sac_agent.py           # SAC setup (stable-baselines3)
├── configs/
│   ├── env_config.yaml        # N-Body environment params
│   └── rl_config.yaml         # RL training hyperparams
├── scripts/
│   ├── sync_data.py           # Pull features parquet from GCS
│   ├── train.py               # Main GPU training loop
│   ├── evaluate.py            # Walk-forward eval vs T00006
│   └── freeze_best.py         # Export frozen config → stock-tracker
├── experiments/               # Training runs, checkpoints, metrics
│   └── experiments.jsonl      # Same format as stock-tracker ml_vlab
└── data/                      # Local mirror of GCS data
    ├── features/ml_features.parquet
    └── analytics/stock_prices.parquet
```

## Research Loop

```
sync data → train N episodes → evaluate walk-forward → compare vs T00006
     ↑                                                          |
     └──────────── adjust configs / reward fn ─────────────────┘
                   (until Calmar > 1.40)
```

## Connection to stock-tracker

Data flows one-way from `stock-tracker` GCS bucket, research flows back as a frozen config:

```
stock-tracker (production)
  └── GCS: stock-tracker-data/
        └── data/features/ml_features.parquet  ──► stock-rl-research
                                                        └── train RL
                                                        └── freeze_best.py
                                                              └── v4_rl_production_candidate.yaml
                                                                    └──► stock-tracker production
```
