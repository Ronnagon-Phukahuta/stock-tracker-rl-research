"""Quick benchmark: env steps/sec before vs after vectorization."""
import sys, time
sys.path.insert(0, ".")
from envs.portfolio_gym import PortfolioEnv

env = PortfolioEnv.from_config("configs/env_config.yaml")
obs, _ = env.reset(seed=0)

N = 500
t0 = time.perf_counter()
for _ in range(N):
    action = env.action_space.sample()
    obs, reward, term, trunc, info = env.step(action)
    if term or trunc:
        obs, _ = env.reset()
elapsed = time.perf_counter() - t0

fps = N / elapsed
print(f"Steps: {N}  Elapsed: {elapsed:.2f}s  FPS: {fps:.0f} steps/sec")
eta_1m = 1_000_000 / fps / 60
print(f"ETA for 1M steps: ~{eta_1m:.0f} min")
print(f"First eval (5k steps): ~{5000/fps:.0f} sec")
