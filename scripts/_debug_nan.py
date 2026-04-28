"""Debug NaN issue in env step."""
import sys
import numpy as np
sys.path.insert(0, ".")

import polars as pl
from envs.nbody_market import compute_return_matrix, NBodyMarket, load_features

features = load_features("data/features/ml_features.parquet")
tickers = ["AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "JPM", "V", "GS", "LLY", "COST", "XOM"]

# Check raw momentum_5d values
print("=== momentum_5d sample for AAPL ===")
aapl = features.filter(pl.col("ticker") == "AAPL").sort("date")
vals = aapl.select("momentum_5d").to_series().to_numpy()
print(f"  count={len(vals)}, nan={np.isnan(vals).sum()}, min={np.nanmin(vals):.4f}, max={np.nanmax(vals):.4f}, mean={np.nanmean(vals):.4f}")

# Check return matrix
print("\n=== Return matrix (window=5) ===")
ret5 = compute_return_matrix(features, tickers, window=5)
print(f"  shape={ret5.shape}")
print(f"  nan count={np.isnan(ret5).sum()}")
print(f"  min={np.nanmin(ret5):.4f}, max={np.nanmax(ret5):.4f}")

# Check positions_raw in sim
print("\n=== NBodyMarket positions_raw ===")
sim = NBodyMarket(features, tickers, use_gpu=False)
print(f"  shape={sim._positions_raw.shape}")
print(f"  nan count={np.isnan(sim._positions_raw).sum()}")
print(f"  min={np.nanmin(sim._positions_raw):.4f}, max={np.nanmax(sim._positions_raw):.4f}")

# Simulate one step manually
state0 = sim.reset(t=100)
state1 = sim.step(state0, dt=1.0)
pos_diff = state1.pos - state0.pos
print(f"\n=== Position diff (t=100->101) ===")
print(f"  pos_diff shape={pos_diff.shape}")
print(f"  nan count={np.isnan(pos_diff).sum()}")
print(f"  values dim0 (ret_5d):", pos_diff[:, 0])
