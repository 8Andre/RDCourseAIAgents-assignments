import argparse
import numpy as np
import gymnasium as gym
import setup
import sys
import io
import contextlib


def run_episodes(env, mode: str, episodes: int, q_table=None, verbose: bool = False):
    results = []  # list of (success:bool, steps:int)

    @contextlib.contextmanager
    def _maybe_mute():
        if verbose:
            yield
        else:
            old = sys.stdout
            sys.stdout = io.StringIO()
            try:
                yield
            finally:
                sys.stdout = old

    for ep in range(1, episodes + 1):
        state_norm, _ = env.reset()
        state = np.clip(np.round(state_norm * 4.0).astype(int), 0, 4)
        done = False
        steps = 0

        # run episode; mute environment prints unless verbose=True
        with _maybe_mute():
            while not done and steps < env.unwrapped.max_steps:
                row, col = int(state[0]), int(state[1])

                if mode == "planner":
                    # shortest-path actions that reduce Manhattan distance to nearest goal.
                    # If both vertical and horizontal moves reduce the distance, choose randomly
                    # among them to introduce stochasticity that matches qtable_random.
                    goals = env.unwrapped.goal_positions
                    distances = [abs(row - int(g[0])) + abs(col - int(g[1])) for g in goals]
                    nearest_idx = int(np.argmin(distances))
                    goal_r, goal_c = int(goals[nearest_idx][0]), int(goals[nearest_idx][1])

                    candidates = []
                    # vertical moves
                    if row > goal_r:
                        candidates.append(0)  # up
                    elif row < goal_r:
                        candidates.append(1)  # down
                    # horizontal moves
                    if col > goal_c:
                        candidates.append(2)  # left
                    elif col < goal_c:
                        candidates.append(3)  # right

                    if len(candidates) == 0:
                        action = 0
                    else:
                        # randomize among reducing moves (even if only one)
                        action = int(np.random.choice(candidates))

                elif mode.startswith("qtable"):
                    # Use learned Q-table. If `q_table_random` then tie-breaking is randomized.
                    q_vals = q_table[row, col, :]
                    max_val = q_vals.max()
                    candidates = np.flatnonzero(q_vals == max_val)
                    # For deterministic qtable mode, pick the first; for qtable_random, randomize ties
                    if mode == "qtable_random" and candidates.size > 1:
                        action = int(np.random.choice(candidates))
                    else:
                        action = int(candidates[0])

                else:
                    raise ValueError(f"Unknown mode: {mode}")

                next_state_norm, reward, terminated, truncated, info = env.step(action)
                next_state = np.clip(np.round(next_state_norm * 4.0).astype(int), 0, 4)
                state = next_state
                steps += 1
                done = terminated or truncated

        success = terminated is True
        results.append((success, steps))

    # Summarize
    num_success = sum(1 for s, _ in results if s)
    num_fail = len(results) - num_success
    steps_success = [st for s, st in results if s]
    steps_fail = [st for s, st in results if not s]

    print(f"Summary for mode='{mode}' over {episodes} episodes")
    print("-----------------------------------")
    print(f"Successes: {num_success}  Failures: {num_fail}")
    if num_success:
        print(f"Steps (success)   : mean={np.mean(steps_success):.2f}, median={np.median(steps_success):.1f}")
        unique, counts = np.unique(steps_success, return_counts=True)
        print("Success step counts:")
        print(", ".join(f"{u}:{c}" for u, c in zip(unique, counts)))
    if num_fail:
        print(f"Steps (fail)      : mean={np.mean(steps_fail):.2f} (truncated at max_steps={env.unwrapped.max_steps})")

    print("-----------------------------------")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["planner", "qtable", "qtable_random"], default="planner",
                        help="Which policy to evaluate: planner (shortest path), qtable (learned policy), or qtable_random (learned with randomized tie-breaks)")
    parser.add_argument("--episodes", type=int, default=100, help="Number of episodes to run")
    parser.add_argument("--verbose", action="store_true", help="Show per-episode prints from the environment (slower).")
    args = parser.parse_args()

    env = gym.make("Grid2DEnv-v0")
    q_table = None
    if args.mode.startswith("qtable"):
        q_table = np.load("q_learning_q_table.npy")

    run_episodes(env, args.mode, args.episodes, q_table=q_table, verbose=args.verbose)
    env.close()


if __name__ == "__main__":
    main()
