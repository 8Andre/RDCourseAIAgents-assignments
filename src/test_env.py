import numpy as np
import gymnasium as gym
import setup

# Create environment
env = gym.make("Grid2DEnv-v0")

print("Testing the modified environment with multiple goals...")
print("=" * 60)

# Test a few episodes to see how the environment behaves
for episode in range(3):
    state, _ = env.reset()
    state = state.astype(int)
    
    done = False
    step_count = 0
    
    while not done and step_count < 10:  # Limit steps for testing
        action = env.action_space.sample()  # Random action
        state, reward, terminated, truncated, _ = env.step(action)
        state = state.astype(int)
        done = terminated or truncated
        step_count += 1
        
        if done:
            break
    
    print(f"Episode {episode + 1} completed in {step_count} steps")
    print("-" * 40)

env.close()