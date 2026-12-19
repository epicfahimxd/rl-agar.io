#!/usr/bin/env python3
"""
Play on the real agar.io website using a trained PPO agent.

Usage:
    python play_real.py                            # loads checkpoints/latest.pt
    python play_real.py --model models/final.pt
    python play_real.py --headless                 # no visible browser
    python play_real.py --greedy                   # deterministic (argmax) actions
    python play_real.py --episodes 5               # play N episodes then exit

The browser window will open (by default) so you can watch the bot play.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from src.env.agario_real import AgarIORealEnv
from src.agents.ppo import PPOAgent
from src.env.agario_sim import OBS_DIM, N_ACTIONS


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="checkpoints/latest.pt")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--greedy", action="store_true", help="Argmax instead of sampling")
    p.add_argument("--episodes", type=int, default=0, help="0 = run forever")
    p.add_argument("--step-delay", type=float, default=0.08)
    p.add_argument("--nickname", default="TheBlobOfDoom")
    p.add_argument("--max-steps", type=int, default=10000)
    return p.parse_args()


def run_episode(env: AgarIORealEnv, agent: PPOAgent, greedy: bool):
    obs, _ = env.reset()
    total_reward = 0.0
    step = 0
    peak_mass = 10.0
    start = time.time()

    while True:
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        if greedy:
            action = agent.act_greedy(obs_t)[0]
        else:
            action, _, _ = agent.act(obs_t)
            action = int(action[0]) if hasattr(action, '__len__') else int(action)

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step += 1
        mass = info.get("mass", 0.0)
        peak_mass = max(peak_mass, mass)

        if terminated or truncated:
            break

    elapsed = time.time() - start
    return {
        "total_reward": total_reward,
        "steps": step,
        "peak_mass": peak_mass,
        "elapsed": elapsed,
    }


def main():
    args = parse_args()

    print(f"[play] Loading model: {args.model}")
    agent = PPOAgent(obs_dim=OBS_DIM, action_dim=N_ACTIONS)
    if Path(args.model).exists():
        agent.load(args.model)
        print(f"[play] Model loaded (updates={agent.total_updates})")
    else:
        print(f"[play] WARNING: model not found at {args.model}, using random policy")

    print(f"[play] Opening agar.io ({'headless' if args.headless else 'visible browser'})…")
    env = AgarIORealEnv(
        headless=args.headless,
        step_delay=args.step_delay,
        max_steps=args.max_steps,
        nickname=args.nickname,
    )
    env.old_sight = agent.trained_inputs < OBS_DIM

    ep = 0
    try:
        while True:
            ep += 1
            print(f"\n[play] Episode {ep} starting…")
            result = run_episode(env, agent, args.greedy)
            print(
                f"[play] Episode {ep} done: "
                f"reward={result['total_reward']:.2f}  "
                f"steps={result['steps']}  "
                f"peak_mass={result['peak_mass']:.1f}  "
                f"time={result['elapsed']:.1f}s"
            )
            if args.episodes > 0 and ep >= args.episodes:
                break
    except KeyboardInterrupt:
        print("\n[play] Stopping…")
    finally:
        env.close()


if __name__ == "__main__":
    main()
