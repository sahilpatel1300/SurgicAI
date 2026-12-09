"""
Pure-numpy surrogate of SRC_place (RL/subtask_env.py + Place_env.py). No ROS / AMBF.

The "robot" is just a 7-vector  cur = [x, y, z, roll, pitch, yaw, jaw]  in raw units
(metres / radians).  Each step:  cur += clip(action, -1, 1) * step_size.

Observation format is identical to subtask_env.normalize_observation:
    observation   (21) = [cur, goal, goal - cur]  with xyz entries x100 (cm), angles in rad
    achieved_goal (7)  = cur  with xyz x100
    desired_goal  (7)  = goal with xyz x100
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Same step sizes the SurgicAI Place env uses: 1 mm, 3 deg, 0.05 jaw per unit action
STEP_SIZE = np.array([1e-3] * 3 + [np.deg2rad(3)] * 3 + [0.05], dtype=np.float64)

# Start and goal poses of the real Place task, taken from the pretrained model's own
# training data (raw metres / rad)
ANCHOR_START = np.array([-0.03307, -0.00543, -0.10552, -3.994, 0.129, 0.837, 0.0], dtype=np.float64)
ANCHOR_GOAL = np.array([-0.06236, 0.00708, -0.11902, -4.002, -0.037, 3.12, 0.0], dtype=np.float64)

# Scaling copied from subtask_env.normalize_observation
OBS_SCALE = np.ones(21, dtype=np.float64)
OBS_SCALE[[0, 1, 2, 7, 8, 9, 14, 15, 16]] = 100.0
GOAL_SCALE = np.array([100, 100, 100, 1, 1, 1, 1], dtype=np.float64)

THRESHOLD_CM = 0.5
THRESHOLD_RAD = np.deg2rad(30)


class SurrogatePlaceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, pos_jitter=0.01, ang_jitter=np.deg2rad(10), max_episode_steps=300):
        """
        start = ANCHOR_START + jitter,  goal = ANCHOR_GOAL + jitter  (independent draws)
        pos_jitter: uniform +-pos_jitter on each of x, y, z      (metres)
        ang_jitter: uniform +-ang_jitter on each of r, p, y      (radians)
        Jaw is not jittered (stays 0).
        """
        super().__init__()
        self.pos_jitter = float(pos_jitter)
        self.ang_jitter = float(ang_jitter)
        self.max_episode_steps = int(max_episode_steps)

        self.action_space = spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(-np.inf, np.inf, shape=(21,), dtype=np.float32),
            "achieved_goal": spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32),
            "desired_goal": spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32),
        })
        self.cur = np.zeros(7)
        self.goal = np.zeros(7)
        self.t = 0

    # ------------------------------------------------------------------ helpers
    def _get_obs(self):
        obs = np.concatenate([self.cur, self.goal, self.goal - self.cur]) * OBS_SCALE
        return {
            "observation": obs.astype(np.float32),
            "achieved_goal": (self.cur * GOAL_SCALE).astype(np.float32),
            "desired_goal": (self.goal * GOAL_SCALE).astype(np.float32),
        }

    @staticmethod
    def distances(achieved_goal, desired_goal):
        """Position error (cm) and angle error norm (rad) on *normalized* goals. Vectorized."""
        a = np.asarray(achieved_goal, dtype=np.float64).reshape(-1, 7)
        d = np.asarray(desired_goal, dtype=np.float64).reshape(-1, 7)
        d_pos = np.linalg.norm(a[:, :3] - d[:, :3], axis=1)
        d_ang = np.linalg.norm(a[:, 3:6] - d[:, 3:6], axis=1)
        return d_pos, d_ang

    def compute_reward(self, achieved_goal, desired_goal, info):
        """Sparse: 0 on success, -1 otherwise. Works on single goals and on batches (HER)."""
        d_pos, d_ang = self.distances(achieved_goal, desired_goal)
        reward = np.where((d_pos <= THRESHOLD_CM) & (d_ang <= THRESHOLD_RAD), 0.0, -1.0)
        if np.ndim(achieved_goal) == 1:
            return float(reward[0])
        return reward.astype(np.float32)

    def _jittered(self, anchor, rng):
        pose = anchor.copy()
        pose[:3] += rng.uniform(-self.pos_jitter, self.pos_jitter, 3)
        pose[3:6] += rng.uniform(-self.ang_jitter, self.ang_jitter, 3)
        return pose

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        """options may contain raw 7-vectors 'goal' and/or 'start' to force a specific episode."""
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random

        # Always draw both (fixed RNG usage), then let options override
        self.cur = self._jittered(ANCHOR_START, rng)
        self.goal = self._jittered(ANCHOR_GOAL, rng)
        if "start" in options:
            self.cur = np.asarray(options["start"], dtype=np.float64).copy()
        if "goal" in options:
            self.goal = np.asarray(options["goal"], dtype=np.float64).copy()

        self.t = 0
        obs = self._get_obs()
        return obs, {"is_success": False}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.cur = self.cur + action * STEP_SIZE  # no angle wrapping, like the real env
        self.t += 1

        obs = self._get_obs()
        reward = self.compute_reward(obs["achieved_goal"], obs["desired_goal"], None)
        success = reward == 0.0
        d_pos, d_ang = self.distances(obs["achieved_goal"], obs["desired_goal"])
        info = {"is_success": bool(success), "dist_cm": float(d_pos[0]), "dist_rad": float(d_ang[0])}

        terminated = bool(success)
        truncated = (not terminated) and self.t >= self.max_episode_steps
        return obs, reward, terminated, truncated, info
