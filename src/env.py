import gymnasium as gym
from gymnasium import spaces
import numpy as np

class Grid2DEnv(gym.Env):
    def __init__(self):
        super(Grid2DEnv, self).__init__()

        # Define action and observation space
        # Actions: 0 = move up, 1 = move down, 2 = move left, 3 = move right
        self.action_space = spaces.Discrete(4)
        print("----------------------------")
        print("ACTION SPACE")
        print("0 (up) 1 (down) 2 (left) 3 (right)")
        print("----------------------------") 

        # Observations: the current position on the grid (row, column)
        self.observation_space = spaces.Box(low=0, high=4, shape=(2,), dtype=np.float32)
        print("----------------------------")
        print("OBSERVATION SPACE (Indexes)")
        for i in range(5):
            print(" ".join(f"{i},{j}" for j in range(5)))
        print("----------------------------") 

        # Set multiple goal positions (all four corners)
        self.goal_positions = [
            np.array([0, 0], dtype=np.int32),  # Top-left corner
            np.array([0, 4], dtype=np.int32),  # Top-right corner
            np.array([4, 0], dtype=np.int32),  # Bottom-left corner
            np.array([4, 4], dtype=np.int32)   # Bottom-right corner
        ]

        # Limit episode length
        self.max_steps = 50 

        # Initialize the state
        self.state = None
        self.episode_counter = 0
        self.step_counter = 0
        self.prev_min_distance = None

    def _normalize_state(self, state):
        """Normalize state for SB3: Convert grid position to range [0,1]."""
        return state.astype(np.float32) / 4.0  # Divide by grid max index

    def step(self, action):
        # Increment step counter
        self.step_counter += 1

        # Use np.clip() for boundary control
        new_state = self.state + np.array([[-1, 0], [1, 0], [0, -1], [0, 1]][action], dtype=np.int32)
        self.state = np.clip(new_state, 0, 4)

        # Implement logic for taking a step in the environment
        # row, col = self.state
        # if action == 0 and row > 0:
        #     row -= 1
        # elif action == 1 and row < 4:
        #     row += 1
        # elif action == 2 and col > 0:
        #     col -= 1
        # elif action == 3 and col < 4:
        #     col += 1

        # self.state = np.array([row, col], dtype=np.int32)

        # Logging each step
        action_text = ["up", "down", "left", "right"][action]
        goals_str = " | ".join([f"({g[0]},{g[1]})" for g in self.goal_positions])
        print(f"Step: {self.step_counter} ---> Action: {action}={action_text}, State: {self.state}, Goals: {goals_str}")

        # Check if agent reached any goal
        goal_reached = any(np.array_equal(self.state, goal) for goal in self.goal_positions)

        # Calculate distance to closest goal for reward shaping
        distances = [abs(self.state[0] - goal[0]) + abs(self.state[1] - goal[1])
                    for goal in self.goal_positions]
        min_distance = min(distances)

        # Calculate reward
        if goal_reached:
            # Fixed reward for reaching any goal (no initial-distance bonus)
            reward = 1.0
            terminated = True
            truncated = False
            print(f"✅ Goal reached in {self.step_counter} steps!")
        elif self.step_counter >= self.max_steps:
            reward = -1.0  # Mild penalty for running out of time
            terminated = False
            truncated = True
            print(f"❌ Max steps ({self.max_steps}) reached. Ending episode.")
        else:
            # Per-step shaping: negative proportional to Manhattan distance to the nearest goal
            # Normalize by max possible distance (8) so rewards stay in a sensible range
            distance_reward = -0.01 - (min_distance / 8.0)
            reward = distance_reward
            terminated = False
            truncated = False

        # Update previous distance tracker (useful for diagnostics or alternative shaping)
        self.prev_min_distance = min_distance

        info = {}
        return self._normalize_state(self.state), reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        # Reset the state of the environment to an initial state
        super().reset(seed=seed)  # Initialize the random number generator with the seed

        # Increment episode counter
        self.episode_counter += 1

        # Reset step counter
        self.step_counter = 0  
        
        # Randomly initialize the agent's position, avoiding all goal positions
        while True:
            self.state = np.random.randint(0, 5, size=(2,), dtype=np.int32)
            if not any(np.array_equal(self.state, goal) for goal in self.goal_positions):
                break
        
        # Store initial state for reward calculation
        self._initial_state = self.state.copy()

        print("-------------------------------------------")
        print(f"🌟 Starting Episode {self.episode_counter}")
        print("-------------------------------------------")
        print("INITIAL STATE")
        # Render uses integer indices; ensure we pass ints
        self.render()
        # Print the integer starting position (grid indices) and the normalized state returned to callers
        print("Starting position (grid indices):", self.state)
        print("Returned normalized state:", self._normalize_state(self.state))
        goals_str = " | ".join([f"({g[0]},{g[1]})" for g in self.goal_positions])
        print("Goal positions:", goals_str)
        print("----------------------------")                             

        info = {}
        return self._normalize_state(self.state), info

    def render(self, mode="human"):
        # Render the environment (optional)
        grid = [["-"] * 5 for _ in range(5)]
        # Cast to int to guard against float/normalized values
        row = int(self.state[0])
        col = int(self.state[1])
        grid[row][col] = "A"  # Agent's position
        
        # Mark all goal positions
        for i, (gr, gc) in enumerate(self.goal_positions):
            if grid[gr][gc] == "A":  # If agent is on a goal
                grid[gr][gc] = "★"  # Star to show agent on goal
            else:
                grid[gr][gc] = f"G{i+1}"  # Number the goals G1, G2, G3, G4
        
        for row_cells in grid:
            print(" ".join(f"{cell:>2}" for cell in row_cells))
        print()

    def close(self):
        # Cleanup any resources used by the environment (optional)
        pass
