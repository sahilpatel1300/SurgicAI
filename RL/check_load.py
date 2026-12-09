"""
Smoke test for the SurgicAI pretrained Place policy -- no ROS / AMBF needed.
Put this file in SurgicAI/RL/ and run from there:   python check_load.py

Checks:
  1. Package versions
  2. The pretrained TD3_HER_BC Place model loads (custom TD3_BC first, stock SB3 TD3 as fallback)
  3. Observation / action spaces match SRC_place (21/7/7 dict obs, 7-dim action)
  4. Expert demos load; policy actions vs demo actions (does the policy behave like it should?)
  5. Kinematic rollout: pose += action*step_size from demo start states -> does it reach the goal?
     (this is the core of the surrogate env you'll build next)
"""
import os, sys, pickle, platform
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODEL = os.path.join(HERE, "Evaluation_model", "Place", "TD3_HER_BC", "final_model.zip")
DEMOS = os.path.join(HERE, "Expert_traj", "Place", "all_episodes_merged.pkl")
STEP = np.array([1e-3] * 3 + [np.deg2rad(3)] * 3 + [0.05], dtype=np.float32)
THRESH_CM, THRESH_RAD = 0.5, np.deg2rad(30)   # Place translation threshold from Env_info; angle = class default

def ok(msg):   print(f"[ OK ] {msg}")
def warn(msg): print(f"[WARN] {msg}")
def fail(msg): print(f"[FAIL] {msg}"); sys.exit(1)

# ---------------------------------------------------------------- 1. versions
print("== 1. Versions")
import torch, gymnasium, stable_baselines3
print(f"  Python {platform.python_version()} | numpy {np.__version__} | torch {torch.__version__} | "
      f"SB3 {stable_baselines3.__version__} | gymnasium {gymnasium.__version__} | {platform.system()}")
print("  (model was saved with Python 3.8.10, numpy 1.23.1, torch 2.1.0, SB3 2.2.1, gymnasium 0.29.1)")
if int(np.__version__.split(".")[0]) >= 2:
    warn("numpy >= 2: pickles reference numpy.core and may fail. Use: pip install \"numpy<2\"")
if not stable_baselines3.__version__.startswith("2."):
    warn("SB3 major version differs from 2.x; loading may fail")

# ---------------------------------------------------------------- 2. load model
print("\n== 2. Load pretrained model")
if not os.path.exists(MODEL):
    fail(f"model not found at {MODEL} (are you in SurgicAI/RL? did git-lfs / clone finish?)")

# Skip pickled objects that are not needed for inference and often break across
# Python versions / OSes (cloudpickled lambdas, custom replay buffer, 1M-slot buffer).
CUSTOM = {
    "lr_schedule": lambda _: 2e-4,
    "learning_rate": 2e-4,
    "replay_buffer_class": None,
    "replay_buffer_kwargs": {},
    "buffer_size": 1,
    "action_noise": None,
    "demo_data": None,
    "tensorboard_log": None,
}
model = None
try:
    from RL_algo.td3_BC import TD3_BC
    model = TD3_BC.load(MODEL, device="cpu", custom_objects=CUSTOM)
    ok("loaded with RL_algo.td3_BC.TD3_BC")
except Exception as e:
    warn(f"TD3_BC.load failed: {type(e).__name__}: {e}")
    try:
        from stable_baselines3 import TD3
        model = TD3.load(MODEL, device="cpu", custom_objects=CUSTOM)
        ok("loaded with stock stable_baselines3.TD3 (fine for inference: same MultiInputPolicy)")
    except Exception as e2:
        fail(f"stock TD3.load also failed: {type(e2).__name__}: {e2}")

# ---------------------------------------------------------------- 3. spaces
print("\n== 3. Spaces")
obs_sp, act_sp = model.observation_space, model.action_space
print(f"  observation_space: { {k: v.shape for k, v in obs_sp.spaces.items()} }")
print(f"  action_space: {act_sp.shape}, low {act_sp.low.min()}, high {act_sp.high.max()}")
expect = {"observation": (21,), "achieved_goal": (7,), "desired_goal": (7,)}
if {k: v.shape for k, v in obs_sp.spaces.items()} == expect and act_sp.shape == (7,):
    ok("spaces match SRC_place")
else:
    warn("spaces differ from SRC_place -- check before building the surrogate")

# ---------------------------------------------------------------- helpers (mirror subtask_env.py)
SCALE_OBS = np.ones(21, dtype=np.float32); SCALE_OBS[[0, 1, 2, 7, 8, 9, 14, 15, 16]] = 100
SCALE_GOAL = np.array([100, 100, 100, 1, 1, 1, 1], dtype=np.float32)

def make_obs(cur, goal):
    """cur, goal: raw 7-vectors in metres/rad (like psm_goal_list). Returns normalized obs dict."""
    cur, goal = cur.astype(np.float32), goal.astype(np.float32)
    o = np.concatenate([cur, goal, goal - cur]) * SCALE_OBS
    return {"observation": o.astype(np.float32),
            "achieved_goal": (cur * SCALE_GOAL).astype(np.float32),
            "desired_goal": (goal * SCALE_GOAL).astype(np.float32)}

def dist(cur, goal):
    d_cm = np.linalg.norm((goal[:3] - cur[:3]) * 100)
    d_ang = np.linalg.norm(goal[3:6] - cur[3:6])
    return d_cm, d_ang

# ---------------------------------------------------------------- 4. demos
print("\n== 4. Expert demos")
demos = None
if os.path.exists(DEMOS):
    with open(DEMOS, "rb") as f:
        demos = pickle.load(f)   # file from the SurgicAI repo
    print(f"  {len(demos)} transitions; keys of first: {list(demos[0].keys())}")
    print(f"  obs keys: {list(demos[0]['obs'].keys())}")
    obs_batch = {k: np.stack([t["obs"][k] for t in demos]).astype(np.float32) for k in demos[0]["obs"]}
    demo_act = np.stack([t["action"] for t in demos]).astype(np.float32)
    pol_act, _ = model.predict(obs_batch, deterministic=True)
    mae = np.abs(pol_act - demo_act).mean()
    cos = np.sum(pol_act[:, :3] * demo_act[:, :3], 1) / (
        np.linalg.norm(pol_act[:, :3], axis=1) * np.linalg.norm(demo_act[:, :3], axis=1) + 1e-8)
    print(f"  policy vs demo action: mean |diff| = {mae:.3f} (actions in [-1,1]), "
          f"translation-direction cosine = {np.mean(cos):.2f}")
    ok("policy roughly imitates demos") if np.mean(cos) > 0.5 else warn("policy disagrees with demos -- obs format/scaling may be off")
    ag = obs_batch["achieved_goal"]; dg = obs_batch["desired_goal"]
    print("  achieved_goal range (cm / rad): min", np.round(ag.min(0), 2), "max", np.round(ag.max(0), 2))
    print("  desired_goal  range (cm / rad): min", np.round(dg.min(0), 2), "max", np.round(dg.max(0), 2))
    print("  ^ use these ranges for the surrogate env's reset distribution")
else:
    warn(f"demo file not found at {DEMOS}; skipping 4 and using a synthetic start in 5")

# ---------------------------------------------------------------- 5. kinematic rollout
print("\n== 5. Kinematic rollout (surrogate preview)")
rng = np.random.default_rng(0)
starts = []
if demos is not None:
    # episode starts = first transition and any transition after a 'done'
    idx = [0] + [i + 1 for i, t in enumerate(demos[:-1]) if t.get("done") or t.get("terminated")]
    for i in rng.choice(idx, size=min(20, len(idx)), replace=False):
        o = demos[i]["obs"]
        starts.append((np.asarray(o["achieved_goal"], np.float32) / SCALE_GOAL,
                       np.asarray(o["desired_goal"], np.float32) / SCALE_GOAL))
else:
    init = np.array([-0.03721037, 0.01213105, -0.08036895, -2.7039163, 0.07693613, 2.0361109, 0.0], np.float32)
    for _ in range(20):
        goal = init + np.r_[rng.uniform(-0.02, 0.02, 3), rng.uniform(-0.3, 0.3, 3), 0].astype(np.float32)
        starts.append((init.copy(), goal))

succ, steps = 0, []
for cur, goal in starts:
    cur = cur.copy()
    d0 = dist(cur, goal)
    for t in range(300):
        a, _ = model.predict(make_obs(cur, goal), deterministic=True)
        cur = cur + np.clip(a, -1, 1) * STEP
        dc, da = dist(cur, goal)
        if dc <= THRESH_CM and da <= THRESH_RAD:
            succ += 1; steps.append(t + 1); break
    print(f"  start {d0[0]:6.2f} cm / {np.rad2deg(d0[1]):5.1f} deg -> end {dc:6.2f} cm / {np.rad2deg(da):5.1f} deg")
rate = succ / len(starts)
print(f"  kinematic success: {succ}/{len(starts)} = {rate:.0%}"
      + (f", mean {np.mean(steps):.0f} steps" if steps else ""))
if rate >= 0.8:
    ok("policy reaches goals under pure kinematics -> surrogate plan is viable")
else:
    warn("low kinematic success: check angle wrapping (roll near +-pi), thresholds, or start distribution "
         "before trusting a surrogate")

print("\nAll checks done.")