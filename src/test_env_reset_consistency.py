import numpy as np
import gymnasium as gym
import setup


def run_reset_consistency_checks(trials=50):
    env = gym.make("Grid2DEnv-v0")
    mismatches = []

    for i in range(trials):
        returned, _ = env.reset()
        # returned should be normalized floats in [0,1]
        # env.state is stored as integer grid indices [0..4]
        # Gym may wrap the environment in safety wrappers (OrderEnforcing, TimeLimit, etc.)
        # so access the inner env via .unwrapped to read the internal state attribute.
        inner = getattr(env, "unwrapped", env)
        internal = getattr(inner, "state", None)
        if internal is None:
            # If the inner env doesn't expose `state`, try common alternatives or fail.
            raise RuntimeError("Underlying environment does not expose `state` attribute")

        # Convert internal to normalized floats and compare
        internal_normalized = internal.astype(np.float32) / 4.0

        if not np.allclose(returned, internal_normalized, atol=1e-6):
            mismatches.append((i, internal, returned, internal_normalized))

    env.close()

    if mismatches:
        print(f"Found {len(mismatches)} mismatches (showing up to 5):")
        for m in mismatches[:5]:
            print(m)
        raise AssertionError("reset() returned a state inconsistent with env.state")

    print(f"All {trials} reset() calls returned consistent normalized states.")


if __name__ == '__main__':
    run_reset_consistency_checks(100)
