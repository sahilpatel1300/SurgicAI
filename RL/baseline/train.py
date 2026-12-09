"""
Retrain a TD3 + HER policy from scratch on the surrogate Place env.

    uv run train.py                      # launches seeds 1, 2, 3 as 3 parallel processes
    uv run train.py --seed 1             # trains a single seed in this process
    uv run train.py --steps 20000        # shorter run (e.g. smoke test)
    uv run train.py --lr 1e-3 --learning-starts 1000 --runs-dir runs_orig   # original spec settings

Outputs (per seed) in <runs-dir>/seed<N>/  (default runs-dir: runs):
    tb/                 TensorBoard logs (rollout/success_rate, eval/success_rate, losses, ...)
    checkpoints/        model every --ckpt-every steps
    final_model.zip     model after training
View with:  uv run tensorboard --logdir runs
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def train_one(seed, steps, ckpt_every, eval_every, lr, noise, learning_starts, runs_dir):
    import numpy as np
    import torch
    from stable_baselines3 import TD3, HerReplayBuffer
    from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.noise import NormalActionNoise

    from surrogate_place_env import SurrogatePlaceEnv

    torch.set_num_threads(1)  # several processes run in parallel; avoid CPU oversubscription
    out = os.path.join(runs_dir, f"seed{seed}")
    os.makedirs(out, exist_ok=True)

    # Training jitter 1.5 cm / 15 deg: a bit more variety than the env default (1 cm / 10 deg)
    jitter = dict(pos_jitter=0.015, ang_jitter=np.deg2rad(15))
    env = Monitor(SurrogatePlaceEnv(**jitter), info_keywords=("is_success",))
    eval_env = Monitor(SurrogatePlaceEnv(**jitter), info_keywords=("is_success",))

    model = TD3(
        "MultiInputPolicy",
        env,
        learning_rate=lr,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
        policy_kwargs=dict(net_arch=[256, 256, 256]),
        gamma=0.98,
        action_noise=NormalActionNoise(mean=np.zeros(7), sigma=noise * np.ones(7)),
        learning_starts=learning_starts,
        tensorboard_log=os.path.join(out, "tb"),
        device="cpu",
        seed=seed,
        verbose=0,
    )

    callbacks = [
        CheckpointCallback(save_freq=ckpt_every, save_path=os.path.join(out, "checkpoints"), name_prefix="td3_her"),
        # Deterministic evaluation -> logs eval/success_rate to TensorBoard
        EvalCallback(eval_env, n_eval_episodes=50, eval_freq=eval_every, deterministic=True,
                     best_model_save_path=out, log_path=os.path.join(out, "eval"), verbose=0),
    ]
    print(f"[seed {seed}] lr={lr} noise={noise} learning_starts={learning_starts}, "
          f"training for {steps} steps -> {out}", flush=True)
    model.learn(total_timesteps=steps, callback=callbacks, tb_log_name="TD3_HER", progress_bar=False)
    model.save(os.path.join(out, "final_model"))
    print(f"[seed {seed}] done", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=None, help="train only this seed (otherwise launch all --seeds)")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--ckpt-every", type=int, default=50_000)
    p.add_argument("--eval-every", type=int, default=10_000)
    p.add_argument("--lr", type=float, default=3e-4,
                   help="learning rate (SB3 default 1e-3 made 2/3 seeds saturate at +-1 and never learn)")
    p.add_argument("--noise", type=float, default=0.1, help="std of Gaussian exploration noise")
    p.add_argument("--learning-starts", type=int, default=10_000, help="random-action steps before learning")
    p.add_argument("--runs-dir", default="runs", help="output folder (relative to this script)")
    a = p.parse_args()
    runs_dir = os.path.join(HERE, a.runs_dir)

    if a.seed is not None:
        train_one(a.seed, a.steps, a.ckpt_every, a.eval_every, a.lr, a.noise, a.learning_starts, runs_dir)
        return

    # Launcher: one child process per seed, all running at the same time
    os.makedirs(runs_dir, exist_ok=True)
    procs = []
    for s in a.seeds:
        log = open(os.path.join(runs_dir, f"seed{s}.log"), "w")
        cmd = [sys.executable, os.path.abspath(__file__), "--seed", str(s), "--steps", str(a.steps),
               "--ckpt-every", str(a.ckpt_every), "--eval-every", str(a.eval_every), "--lr", str(a.lr),
               "--noise", str(a.noise), "--learning-starts", str(a.learning_starts), "--runs-dir", a.runs_dir]
        procs.append((s, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE), log))
        print(f"launched seed {s} (log: {a.runs_dir}/seed{s}.log)", flush=True)
    failed = []
    for s, proc, log in procs:
        proc.wait()
        log.close()
        print(f"seed {s} finished with exit code {proc.returncode}", flush=True)
        if proc.returncode != 0:
            failed.append(s)
    if failed:
        sys.exit(f"seeds failed: {failed} -- see {a.runs_dir}/seed<N>.log")


if __name__ == "__main__":
    main()
