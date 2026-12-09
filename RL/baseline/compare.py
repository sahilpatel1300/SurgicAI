"""
Compare the pretrained SurgicAI Place model (TD3_HER_BC) with the retrained TD3+HER models
on the surrogate env.

    uv run compare.py

Sweeps the reset jitter (applied to both start and goal around the real Place anchors):
    (0, 0.5, 1, 1.5, 2) cm  paired with  (0, 5, 10, 15, 20) deg
100 deterministic episodes per model per level, same eval seed for every model -> identical episodes.
(Retrained models were trained at 1.5 cm / 15 deg.)

Outputs in results/:
    comparison.csv            success rate + mean steps-to-success per jitter level
    success_vs_jitter.png     line chart: pretrained + each of the 3 retrained seeds
    traj_pretrained.png       distance to goal over time from one 1 cm / 10 deg episode
    traj_retrained_seed1.png  same episode, retrained seed-1 model
"""
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import TD3

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # SurgicAI/RL, so RL_algo is importable
from RL_algo.td3_BC import TD3_BC  # noqa: E402

from surrogate_place_env import THRESHOLD_CM, THRESHOLD_RAD, SurrogatePlaceEnv  # noqa: E402

PRETRAINED = os.path.join(HERE, "..", "Evaluation_model", "Place", "TD3_HER_BC", "final_model.zip")
SEEDS = [1, 2, 3]
JITTERS = [(0.0, 0), (0.5, 5), (1.0, 10), (1.5, 15), (2.0, 20)]  # (cm, deg)
TRAJ_JITTER = (1.0, 10)
N_EPISODES = 100
EVAL_SEED = 42
OUT = os.path.join(HERE, "results")   # overridden by --out
RUNS = os.path.join(HERE, "runs")     # overridden by --runs


def load_models():
    custom = {"lr_schedule": lambda _: 2e-4, "learning_rate": 2e-4, "replay_buffer_class": None,
              "replay_buffer_kwargs": {}, "buffer_size": 1, "action_noise": None, "demo_data": None}
    models = {"pretrained": TD3_BC.load(PRETRAINED, device="cpu", custom_objects=custom)}
    for s in SEEDS:
        path = os.path.join(RUNS, f"seed{s}", "final_model.zip")
        if not os.path.exists(path):
            sys.exit(f"missing {path} -- run `uv run train.py` first")
        models[f"seed{s}"] = TD3.load(path, device="cpu", custom_objects={"replay_buffer_class": None,
                                                                          "replay_buffer_kwargs": {}})
    return models


def make_env(jitter):
    cm, deg = jitter
    return SurrogatePlaceEnv(pos_jitter=cm / 100.0, ang_jitter=np.deg2rad(deg))


def run_episode(model, env, reset_kwargs):
    """Returns (success, steps, list of (dist_cm, dist_deg) including the start)."""
    obs, _ = env.reset(**reset_kwargs)
    d_pos, d_ang = env.distances(obs["achieved_goal"], obs["desired_goal"])
    trace = [(d_pos[0], np.rad2deg(d_ang[0]))]
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        trace.append((info["dist_cm"], np.rad2deg(info["dist_rad"])))
        if terminated or truncated:
            return info["is_success"], env.t, trace


def evaluate(model, jitter):
    env = make_env(jitter)
    env.reset(seed=EVAL_SEED)  # seeds the env RNG -> same 100 starts/goals for every model
    succ, steps = [], []
    for _ in range(N_EPISODES):
        ok, t, _ = run_episode(model, env, {})
        succ.append(ok)
        if ok:
            steps.append(t)
    return float(np.mean(succ)), (float(np.mean(steps)) if steps else float("nan"))


def main():
    global OUT, RUNS
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs", help="folder with seed<N>/final_model.zip")
    p.add_argument("--out", default="results", help="output folder")
    a = p.parse_args()
    RUNS, OUT = os.path.join(HERE, a.runs), os.path.join(HERE, a.out)
    os.makedirs(OUT, exist_ok=True)
    models = load_models()

    # ---------------------------------------------------------------- evaluation
    res = {name: {} for name in models}  # res[name][jitter] = (success_rate, mean_steps)
    for r in JITTERS:
        for name, m in models.items():
            res[name][r] = evaluate(m, r)
            print(f"jitter {r[0]} cm / {r[1]} deg  {name:10s}  success {res[name][r][0]:.2f}  "
                  f"mean steps {res[name][r][1]:.1f}")

    # ---------------------------------------------------------------- CSV
    rows = []
    for r in JITTERS:
        seed_sr = np.array([res[f"seed{s}"][r][0] for s in SEEDS])
        seed_st = np.array([res[f"seed{s}"][r][1] for s in SEEDS])
        row = {
            "jitter_cm": r[0],
            "jitter_deg": r[1],
            "pretrained_success_rate": res["pretrained"][r][0],
            "pretrained_mean_steps": res["pretrained"][r][1],
            "retrained_success_rate_mean": seed_sr.mean(),
            "retrained_success_rate_std": seed_sr.std(ddof=1),
            # steps: averaged over seeds that had at least one success
            "retrained_mean_steps_mean": np.nanmean(seed_st) if np.isfinite(seed_st).any() else np.nan,
            "retrained_mean_steps_std": np.nanstd(seed_st, ddof=1) if np.isfinite(seed_st).sum() > 1 else np.nan,
        }
        for s in SEEDS:
            row[f"seed{s}_success_rate"] = res[f"seed{s}"][r][0]
            row[f"seed{s}_mean_steps"] = res[f"seed{s}"][r][1]
        rows.append(row)
    csv_path = os.path.join(OUT, "comparison.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for row in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    print(f"saved {csv_path}")

    # ---------------------------------------------------------------- success-rate chart
    x = [cm for cm, _ in JITTERS]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(x, [res["pretrained"][r][0] for r in JITTERS], "o-", color="#1f77b4", lw=2.2,
            label="Pretrained TD3_HER_BC")
    # small sideways/vertical offsets so seeds with identical scores don't hide each other
    for i, (s, color) in enumerate(zip(SEEDS, ["#d62728", "#e377c2", "#ff7f0e"])):
        off = (i - 1) * 0.012
        ax.plot([v + off * 3 for v in x], [res[f"seed{s}"][r][0] + off for r in JITTERS], "s--",
                color=color, lw=1.4, ms=5,
                label=f"Retrained TD3+HER, seed {s}")
    ax.axvline(1.5, color="grey", ls=":", lw=1)
    ax.text(1.52, 0.02, "training jitter", color="grey", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"\u00b1{cm:g} cm\n\u00b1{deg}\u00b0" for cm, deg in JITTERS])
    ax.set_xlabel("Reset jitter on start and goal (position / angle)")
    ax.set_ylabel("Success rate")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", frameon=False, fontsize=8)
    ax.set_title(f"Surrogate Place: success vs jitter ({N_EPISODES} eps each)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "success_vs_jitter.png"), dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- example trajectories (same episode)
    env = make_env(TRAJ_JITTER)
    env.reset(seed=EVAL_SEED)
    start_opts = {"options": {"start": env.cur.copy(), "goal": env.goal.copy()}}
    for name, label in [("pretrained", "Pretrained TD3_HER_BC"), ("seed1", "Retrained TD3+HER (seed 1)")]:
        ok, t, trace = run_episode(models[name], make_env(TRAJ_JITTER), start_opts)
        trace = np.array(trace)
        fig, ax1 = plt.subplots(figsize=(6, 4))
        ax1.plot(trace[:, 0], color="#1f77b4", label="position error (cm)")
        ax1.axhline(THRESHOLD_CM, color="#1f77b4", ls="--", lw=1, label=f"{THRESHOLD_CM} cm threshold")
        ax1.set_xlabel("Step")
        ax1.set_ylabel("Position error (cm)", color="#1f77b4")
        ax2 = ax1.twinx()
        ax2.plot(trace[:, 1], color="#ff7f0e", label="angle error (deg)")
        ax2.axhline(np.rad2deg(THRESHOLD_RAD), color="#ff7f0e", ls="--", lw=1, label="30\u00b0 threshold")
        ax2.set_ylabel("Angle error norm (deg)", color="#ff7f0e")
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False, fontsize=8)
        ax1.set_title(f"{label}: {'success' if ok else 'fail'} in {t} steps", fontsize=10)
        fig.tight_layout()
        fname = "traj_pretrained.png" if name == "pretrained" else "traj_retrained_seed1.png"
        fig.savefig(os.path.join(OUT, fname), dpi=150)
        plt.close(fig)
        print(f"{label}: {'success' if ok else 'fail'} in {t} steps -> {fname}")


if __name__ == "__main__":
    main()
