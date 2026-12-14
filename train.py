#!/usr/bin/env python3
"""
Train the PPO agent on the Agar.io simulation.

Usage:
    python train.py                          # default settings
    python train.py --total-steps 5_000_000
    python train.py --n-envs 8 --n-steps 1024
    python train.py --resume checkpoints/latest.pt

The agent is saved every --save-interval steps.
Live metrics are written to logs/ and displayed by the dashboard (python dashboard.py).
"""

import argparse
import os
import sys
import time
import signal
from pathlib import Path

import numpy as np
import torch

# Vectorised envs
import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv

sys.path.insert(0, str(Path(__file__).parent))
from src.env import AgarIOEnv
from src.agents.ppo import PPOAgent, RolloutBuffer
from src.utils.logger import TrainingLogger
from src.env.agario_sim import OBS_DIM, N_ACTIONS


def parse_args():
    p = argparse.ArgumentParser(description="Train Agar.io PPO agent")
    p.add_argument("--total-steps", type=int, default=2_000_000, help="Total env steps")
    p.add_argument("--n-envs", type=int, default=4, help="Parallel envs")
    p.add_argument("--n-steps", type=int, default=512, help="Steps per rollout per env")
    p.add_argument("--batch-size", type=int, default=256, help="PPO mini-batch size")
    p.add_argument("--n-epochs", type=int, default=4, help="PPO epochs per update")
    p.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    p.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    p.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")
    p.add_argument("--clip-coef", type=float, default=0.2, help="PPO clip coefficient")
    p.add_argument("--entropy-coef", type=float, default=0.003, help="Entropy bonus")
    p.add_argument("--hidden-dim", type=int, default=256, help="Network hidden dim")
    p.add_argument("--save-interval", type=int, default=100_000, help="Checkpoint every N steps")
    p.add_argument("--log-interval", type=int, default=10_000, help="Log every N steps")
    p.add_argument("--resume", type=str, default=None, help="Resume from checkpoint path")
    p.add_argument("--map-size", type=int, default=3000, help="Simulation map size")
    p.add_argument("--num-food", type=int, default=400, help="Food pellets per map")
    p.add_argument("--num-bots", type=int, default=8, help="Bot enemies per map")
    p.add_argument("--max-steps", type=int, default=3000, help="Max steps per episode")
    p.add_argument("--device", type=str, default=None, help="cpu / cuda / auto")
    p.add_argument("--sync-envs", action="store_true", help="Use sync vector envs (slower, safer)")
    p.add_argument("--self-play", action="store_true", help="Bots use trained policy (self-play)")
    p.add_argument("--self-play-frac", type=float, default=1.0, help="Fraction of bots using policy")
    return p.parse_args()


def make_env(map_size, num_food, num_bots, max_ep_steps, seed=0,
             self_play_agent=None, self_play_frac=1.0):
    def _thunk():
        env = AgarIOEnv(
            map_size=map_size,
            num_food=num_food,
            num_bots=num_bots,
            max_steps=max_ep_steps,
            self_play_agent=self_play_agent,
            self_play_frac=self_play_frac,
        )
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.reset(seed=seed)
        return env
    return _thunk


def main():
    args = parse_args()

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] device={device}  n_envs={args.n_envs}  total_steps={args.total_steps:,}")

    # --- Self-play agent (loaded before envs so bots can use it) ---
    # We create a frozen copy of the agent for the bots; it stays fixed
    # during each training round (bots don't learn, only the main agent does).
    # The autoloop reloads checkpoints each cycle so bots improve over rounds.
    sp_agent = None
    if args.self_play:
        import os
        from src.agents.ppo import PPOAgent as _PPO
        from pathlib import Path as _Path
        sp_agent = _PPO(obs_dim=OBS_DIM, action_dim=N_ACTIONS)
        # Use pool opponent if provided, otherwise fall back to current checkpoint
        opponent_path = os.environ.get("RL_SELFPLAY_OPPONENT", args.resume or "")
        if opponent_path and _Path(opponent_path).exists():
            sp_agent.load(opponent_path)
            print(f"[train] Self-play ON — opponent: {_Path(opponent_path).name}  "
                  f"{int(args.self_play_frac*100)}% of bots use this policy")
        else:
            if args.resume and _Path(args.resume).exists():
                sp_agent.load(args.resume)
            print(f"[train] Self-play ON — {int(args.self_play_frac*100)}% of bots use trained policy")

    # --- Environments ---
    env_fns = [
        make_env(args.map_size, args.num_food, args.num_bots, args.max_steps, seed=i,
                 self_play_agent=sp_agent, self_play_frac=args.self_play_frac)
        for i in range(args.n_envs)
    ]
    VecEnvClass = SyncVectorEnv if args.sync_envs else SyncVectorEnv  # AsyncVectorEnv can deadlock in some envs
    envs = VecEnvClass(env_fns)

    print(f"[train] obs_dim={OBS_DIM}  action_dim={N_ACTIONS}")

    # --- Agent ---
    agent = PPOAgent(
        obs_dim=OBS_DIM,
        action_dim=N_ACTIONS,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_coef=args.clip_coef,
        entropy_coef=args.entropy_coef,
        n_epochs=args.n_epochs,
        device=device,
    )

    if args.resume:
        print(f"[train] Resuming from {args.resume}")
        agent.load(args.resume)

    # --- Buffer ---
    buffer = RolloutBuffer(
        n_steps=args.n_steps,
        n_envs=args.n_envs,
        obs_dim=OBS_DIM,
        device=torch.device(device),
    )

    # --- Logger ---
    logger = TrainingLogger(log_dir="logs")

    # --- Tracking ---
    n_updates = args.total_steps // (args.n_steps * args.n_envs)
    global_step = 0
    start_time = time.time()
    next_save = args.save_interval
    next_log = args.log_interval

    obs, _ = envs.reset()
    obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
    dones_t = torch.zeros(args.n_envs, device=device)

    # Per-env episode accumulators for tracking
    ep_reward_buf = np.zeros(args.n_envs, dtype=np.float32)
    ep_length_buf = np.zeros(args.n_envs, dtype=np.int32)

    # Graceful shutdown
    _shutdown = False
    def _handler(sig, frame):
        nonlocal _shutdown
        print("\n[train] Interrupt received — finishing current update…")
        _shutdown = True
    signal.signal(signal.SIGINT, _handler)

    print("[train] Starting training loop…")
    for update in range(1, n_updates + 1):
        if _shutdown:
            break

        # --- Collect rollout ---
        buffer.ptr = 0
        ep_infos = []
        for step in range(args.n_steps):
            with torch.no_grad():
                actions, log_probs, values = agent.act(obs_t)

            next_obs, rewards, terminated, truncated, infos = envs.step(actions)
            dones = terminated | truncated

            # Accumulate episode stats manually
            ep_reward_buf += rewards
            ep_length_buf += 1
            for i in range(args.n_envs):
                if dones[i]:
                    ep_infos.append({
                        "r": float(ep_reward_buf[i]),
                        "l": int(ep_length_buf[i]),
                    })
                    ep_reward_buf[i] = 0.0
                    ep_length_buf[i] = 0

            rewards_t = torch.tensor(rewards, dtype=torch.float32, device=device)
            dones_t_step = torch.tensor(dones, dtype=torch.float32, device=device)
            values_t = torch.tensor(values, dtype=torch.float32, device=device).view(args.n_envs)
            lp_t = torch.tensor(log_probs, dtype=torch.float32, device=device)

            buffer.add(obs_t, torch.tensor(actions, device=device), lp_t, rewards_t, values_t, dones_t_step)

            obs_t = torch.tensor(next_obs, dtype=torch.float32, device=device)
            dones_t = dones_t_step
            global_step += args.n_envs

        # Log episode completions
        for ep in ep_infos:
            logger.log_episode(
                reward=float(ep.get("r", 0.0)),
                length=int(ep.get("l", 0)),
                final_mass=float(ep.get("r", 0.0)),
                bots_eaten=0,
            )

        # --- PPO update ---
        progress = update / n_updates
        stats = agent.update(
            buffer,
            last_obs=obs_t,
            last_dones=dones_t,
            batch_size=args.batch_size,
            anneal_lr=True,
            progress=progress,
        )

        # --- Logging ---
        if global_step >= next_log:
            logger.log_update(stats, global_step)
            sps = int(global_step / (time.time() - start_time))
            ep_r = sum(e.get("r", 0) for e in ep_infos) / max(len(ep_infos), 1) if ep_infos else 0.0
            eta_secs = max(0, (args.total_steps - global_step) / max(sps, 1))
            print(
                f"[{global_step:>8,}/{args.total_steps:,}]  "
                f"sps={sps:,}  "
                f"ep_r={ep_r:.2f}  "
                f"pg={stats['policy_loss']:.4f}  "
                f"vf={stats['value_loss']:.4f}  "
                f"ent={stats['entropy']:.4f}  "
                f"kl={stats['approx_kl']:.5f}  "
                f"ETA {eta_secs/60:.1f}m"
            )
            next_log += args.log_interval

        # --- Checkpoints ---
        if global_step >= next_save:
            ckpt_path = f"checkpoints/step_{global_step}.pt"
            agent.save(ckpt_path)
            agent.save("checkpoints/latest.pt")
            print(f"[train] Saved checkpoint → {ckpt_path}")
            next_save += args.save_interval

    # --- Final save ---
    agent.save("checkpoints/latest.pt")
    agent.save("models/final.pt")
    logger.mark_done()
    envs.close()
    print(f"[train] Done! Final model → models/final.pt")


if __name__ == "__main__":
    main()
