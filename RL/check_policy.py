"""
Test the pretrained Place policy on states from ITS OWN training distribution
(not the Expert_traj demos, whose goals don't match). Run from SurgicAI/RL:
    python check_policy.py
Uses the last real observation stored inside final_model.zip as the anchor,
then perturbs the start pose around it.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from RL_algo.td3_BC import TD3_BC

MODEL = os.path.join(HERE, "Evaluation_model", "Place", "TD3_HER_BC", "final_model.zip")
CUSTOM = {"lr_schedule": lambda _: 2e-4, "learning_rate": 2e-4, "replay_buffer_class": None,
          "replay_buffer_kwargs": {}, "buffer_size": 1, "action_noise": None, "demo_data": None,
          "tensorboard_log": None}
model = TD3_BC.load(MODEL, device="cpu", custom_objects=CUSTOM)

STEP = np.array([1e-3] * 3 + [np.deg2rad(3)] * 3 + [0.05], dtype=np.float32)
SCALE_OBS = np.ones(21, np.float32); SCALE_OBS[[0, 1, 2, 7, 8, 9, 14, 15, 16]] = 100
SCALE_GOAL = np.array([100, 100, 100, 1, 1, 1, 1], np.float32)

# Last real obs saved in the zip (normalized: cm / rad) -> raw metres / rad
LAST_ACH = np.array([-3.307, -0.543, -10.552, -3.994, 0.129, 0.837, 0.0], np.float32) / SCALE_GOAL
LAST_GOAL = np.array([-6.236, 0.708, -11.902, -4.002, -0.037, 3.12, 0.0], np.float32) / SCALE_GOAL

def obs(cur, goal):
    o = np.concatenate([cur, goal, goal - cur]) * SCALE_OBS
    return {"observation": o.astype(np.float32), "achieved_goal": (cur * SCALE_GOAL).astype(np.float32),
            "desired_goal": (goal * SCALE_GOAL).astype(np.float32)}

def run(cur, goal, thresh_cm=0.5, thresh_rad=np.deg2rad(30), T=300):
    cur = cur.copy()
    for t in range(T):
        a, _ = model.predict(obs(cur, goal), deterministic=True)
        cur = cur + np.clip(a, -1, 1) * STEP
        dc = np.linalg.norm((goal[:3] - cur[:3]) * 100); da = np.linalg.norm(goal[3:6] - cur[3:6])
        if dc <= thresh_cm and da <= thresh_rad:
            return True, t + 1, dc, da
    return False, T, dc, da

print("Anchor (exact stored state):", run(LAST_ACH, LAST_GOAL))

rng = np.random.default_rng(0)
for name, dp, dr in [("small: +-1 cm, +-10 deg", 0.01, np.deg2rad(10)),
                     ("medium: +-3 cm, +-30 deg", 0.03, np.deg2rad(30)),
                     ("stored start, goal jitter +-1 cm", None, None)]:
    res = []
    for _ in range(50):
        if dp is None:
            goal = LAST_GOAL + np.r_[rng.uniform(-0.01, 0.01, 3), 0, 0, 0, 0].astype(np.float32)
            start = LAST_ACH
        else:
            goal = LAST_GOAL
            start = LAST_GOAL + np.r_[rng.uniform(-dp, dp, 3), rng.uniform(-dr, dr, 3), 0].astype(np.float32)
        res.append(run(start, goal))
    succ = [r for r in res if r[0]]
    print(f"{name:34s} success {len(succ)}/50"
          + (f", mean {np.mean([r[1] for r in succ]):.0f} steps" if succ else "")
          + f" | median end error {np.median([r[2] for r in res]):.2f} cm, "
            f"{np.rad2deg(np.median([r[3] for r in res])):.1f} deg")