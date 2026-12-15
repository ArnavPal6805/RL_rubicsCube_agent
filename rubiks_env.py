"""
Gymnasium environment for the 3x3x3 cube, built on the verified simulator in cube.py.

Not used by train.py (DAVI is model-based and needs all 18 successor states at once),
but handy for experimenting with model-free RL or for rolling out the trained agent:

    env = RubiksEnv(scramble_depth=10)
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

Reward: -1 per move, 0 on the move that solves the cube (so return = -moves used).
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import cube


class RubiksEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, scramble_depth: int = 20, max_steps: int = 100):
        super().__init__()
        self.action_space = spaces.Discrete(cube.NUM_MOVES)
        self.observation_space = spaces.Box(0, 1, shape=(54 * 6,), dtype=np.float32)
        self.scramble_depth = scramble_depth
        self.max_steps = max_steps
        self.state = cube.solved()
        self.steps = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        depth = (options or {}).get("scramble_depth", self.scramble_depth)
        scramble = cube.random_scramble(depth, self.np_random)
        self.state = cube.apply_moves(cube.solved(), scramble)
        self.steps = 0
        return self._obs(), {"scramble": scramble}

    def step(self, action):
        self.state = cube.apply_move(self.state, int(action))
        self.steps += 1
        terminated = cube.is_solved(self.state)
        truncated = not terminated and self.steps >= self.max_steps
        reward = 0.0 if terminated else -1.0
        return self._obs(), reward, terminated, truncated, {}

    def _obs(self):
        obs = np.zeros((54, 6), dtype=np.float32)
        obs[np.arange(54), self.state] = 1.0
        return obs.ravel()

    def render(self):
        return cube.to_facelet_string(self.state)
