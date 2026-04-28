"""Quick smoke test — run from project root with venv active."""
import sys
import numpy as np
sys.path.insert(0, ".")

from envs.portfolio_gym import PortfolioEnv

print("Loading env...")
env = PortfolioEnv.from_config("configs/env_config.yaml")
print(f"N assets      : {env.N}")
print(f"Obs dim       : {env.observation_space.shape[0]}")
print(f"Action dim    : {env.action_space.shape[0]}")
print(f"Sim timesteps : {env.sim.T}")
print(f"Tickers       : {env.sim.tickers}")

print()
print("Running full episode (252 steps, random policy)...")
obs, info = env.reset(seed=42)
total_reward = 0.0
rewards = []
for i in range(252):
    action = env.action_space.sample()
    obs, reward, term, trunc, info = env.step(action)
    total_reward += reward
    rewards.append(reward)
    assert not np.isnan(obs).any(), f"NaN in obs at step {i}"
    assert not np.isnan(reward), f"NaN reward at step {i}"
    if term or trunc:
        print(f"Episode ended early at step {i+1}")
        break

pv = info["portfolio_value"]
calmar = info["calmar"]
maxdd = info["max_drawdown"]
cagr = info["cagr"]
print(f"Final portfolio value : {pv:.4f}")
print(f"CAGR                  : {cagr*100:.2f}%")
print(f"Max drawdown          : {maxdd*100:.2f}%")
print(f"Calmar                : {calmar:.4f}")
print(f"Total reward          : {total_reward:.4f}")
print(f"Reward std            : {np.std(rewards):.4f}")
print()
print("Smoke test PASSED — env is stable over a full episode!")
