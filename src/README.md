# Grid2D agent — short summary and recent findings

This small project implements a tabular Q-learning agent for a simple 5x5 grid environment with four fixed goals (the four corners). Below is a compact summary of what the code does, how it was trained, important fixes made during debugging, and results from recent batch experiments comparing a randomized planner vs the learned Q-table policy.

What the agent / code does
- Environment: a 5x5 discrete grid (rows and columns 0..4). The agent may move Up, Down, Left or Right.
- Goals: four corner cells: (0,0), (0,4), (4,0), (4,4). Reaching any goal ends the episode.
- Observations: the environment returns the agent position as a normalized float pair in [0, 1] (internally the env stores integer indices 0..4). Training and inference code convert those normalized observations back into integer grid indices before indexing the Q-table (multiply by 4, round, clip).
- Reward shaping: per-step reward is a small negative shaped value proportional to Manhattan distance to the nearest goal; reaching a goal gives a positive terminal reward. Episode length is capped (default 50 steps).

How it was trained
- Algorithm: tabular Q-learning (discrete states = 5x5 grid, discrete actions = 4).
- Training script: `training.py` performs episodes of interaction and updates a Q-table (shape 5x5x4). After training a Q-table is saved to `q_learning_q_table.npy`.

Key fixes and implementation notes
- Observation / state consistency: the environment returns normalized floats but stores integer indices internally. Training/inference convert observations back to integer indices (state = np.clip(np.round(obs * 4.0).astype(int), 0, 4)). This avoids off-by-one and indexing errors.
- Reward shaping: removed an earlier initial-distance terminal bonus that biased the agent to a specific corner. The environment now uses per-step Manhattan-distance shaping plus a fixed positive terminal reward when a goal is reached.
- Inference tie-breaking: the Q-table policy uses random tie-breaking among argmax ties to avoid deterministic cycles. To make the planner comparable in stochasticity, the planner chooses uniformly at random among Manhattan-distance-reducing moves when there are multiple equally-good directions.
- Tests: a small test (`test_env_reset_consistency.py`) was added to assert that `env.reset()` returns a normalized state matching the env's internal integer `state / 4.0` over many resets.

Quick experiment summary (selected runs)
- qtable_random (Q-table with random tie-breaking), 1,000 episodes:
	- Successes: 1000 / 1000
	- Steps (success): mean ≈ 1.85, median = 2
	- Distribution (success counts): 1:412, 2:362, 3:190, 4:36

- planner (randomized among Manhattan-reducing moves), 1,000 episodes:
	- Successes: 1000 / 1000
	- Steps (success): mean ≈ 1.90, median = 2
	- Distribution (success counts): 1:388, 2:376, 3:184, 4:52

Interpretation: both policies reliably reach a corner from any start in these tests. The learned Q-table showed a slightly better mean step count in the sampled runs (1.85 vs 1.90), but the difference is small — run larger experiments (10k episodes) to get a stable estimate.

How to run (commands)
- Train the agent (produces `q_learning_q_table.npy`):

```powershell
python training.py
```


- Run a quick demo (`main.py` uses the learned Q-table policy with random tie-breaking):

```powershell
python main.py
```

- Run many episodes and print a compact summary (default 100). Use `--mode` to choose policy: `planner`, `qtable`, `qtable_random`.

```powershell
python run_episodes_summary.py --mode qtable_random --episodes 1000
```

- Recommended: for stable comparisons, run both policies with 10,000 episodes and quiet mode (avoid huge logs). Example:

```powershell
python run_episodes_summary.py --mode planner --episodes 10000
python run_episodes_summary.py --mode qtable_random --episodes 10000
```

Files of interest
- `env.py` — the Gym environment implementation (Grid2DEnv). Defines goals, observation/action spaces, reward shaping and rendering.
- `training.py` — Q-learning training loop. Produces `q_learning_q_table.npy`.
- `main.py` — demo / test runner (uses the learned Q-table policy with random tie-breaking).
- `run_episodes_summary.py` — utility to run many episodes and print a compact summary of steps-to-goal; supports `--mode` and `--episodes`.
- `test_env_reset_consistency.py` — small test to assert reset() consistency between returned normalized state and internal integer state.
