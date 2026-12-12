#!/usr/bin/env python3
"""
Autonomous training loop for the agar.io RL bot.

Cycle:
  1. Evaluate the latest model on REAL agar.io for --eval-episodes episodes
  2. Analyse performance (survival steps + peak mass)
  3. Pick training difficulty based on how badly it performed
  4. Train for --train-steps steps
  5. Go to 1

Usage:
    python3 autoloop.py                   # run forever
    python3 autoloop.py --loops 5         # stop after 5 eval→train cycles
    python3 autoloop.py --eval-only       # just evaluate, no training
    python3 autoloop.py --headless        # hide the browser during eval
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from src.env.agario_real import AgarIORealEnv
from src.agents.ppo import PPOAgent
from src.env.agario_sim import OBS_DIM, N_ACTIONS

# ── Difficulty tiers ──────────────────────────────────────────────────────────
# Each tier is what we train the simulation with when the bot does poorly.
# Higher tier = harder sim = (hopefully) tougher real-world agent.
TIERS = [
    # tier 0 – easy warm-up
    dict(label="Easy",      num_bots=5,  num_food=500, map_size=3000, max_steps=2000),
    # tier 1 – default
    dict(label="Normal",    num_bots=8,  num_food=400, map_size=3000, max_steps=2500),
    # tier 2 – more pressure
    dict(label="Hard",      num_bots=12, num_food=350, map_size=2800, max_steps=3000),
    # tier 3 – crowded map
    dict(label="Very Hard", num_bots=16, num_food=300, map_size=2500, max_steps=3000),
    # tier 4 – brutal
    dict(label="Extreme",   num_bots=20, num_food=250, map_size=2000, max_steps=3000),
]

# ── Performance thresholds ────────────────────────────────────────────────────
# avg_steps < INSTANT_DEATH  → bot is dying almost instantly
# avg_steps < STRUGGLING     → bot survives a bit but not well
# avg_steps >= GOOD          → bot is doing well, stay at current tier
INSTANT_DEATH = 150    # steps
STRUGGLING    = 400    # steps
GOOD          = 700    # steps
MASS_GOOD     = 50.0   # peak mass considered "decent"

LOG_FILE = Path("logs/autoloop.jsonl")


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_agent(model_path: str) -> PPOAgent:
    agent = PPOAgent(obs_dim=OBS_DIM, action_dim=N_ACTIONS)
    p = Path(model_path)
    if p.exists():
        agent.load(str(p))
        print(f"[loop] Model loaded: {p} (updates={agent.total_updates})")
    else:
        print(f"[loop] WARNING: {p} not found — using random policy")
    return agent


def run_eval_episode(env: AgarIORealEnv, agent: PPOAgent, greedy: bool) -> dict:
    obs, _ = env.reset()
    total_reward = 0.0
    step = 0
    peak_mass = 10.0

    while True:
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            if greedy:
                action = int(agent.act_greedy(obs_t)[0])
            else:
                a, _, _ = agent.act(obs_t)
                action = int(a[0]) if hasattr(a, "__len__") else int(a)

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step += 1
        peak_mass = max(peak_mass, info.get("mass", 0.0))

        if terminated or truncated:
            break

    return {"steps": step, "peak_mass": peak_mass, "total_reward": total_reward}


def evaluate(model_path: str, n_episodes: int, headless: bool, greedy: bool) -> dict:
    """Run n_episodes on real agar.io and return averaged stats."""
    print(f"\n{'='*60}")
    print(f"[loop] EVALUATING on real agar.io ({n_episodes} episodes)…")
    print(f"{'='*60}")

    agent = load_agent(model_path)
    env = AgarIORealEnv(
        headless=headless,
        step_delay=0.08,
        max_steps=10000,
        nickname="AutoLoopBot",
    )

    results = []
    try:
        for ep in range(1, n_episodes + 1):
            print(f"[loop] Episode {ep}/{n_episodes}…")
            r = run_eval_episode(env, agent, greedy)
            results.append(r)
            print(
                f"[loop]   steps={r['steps']}  "
                f"peak_mass={r['peak_mass']:.1f}  "
                f"reward={r['total_reward']:.2f}"
            )
    finally:
        env.close()

    avg_steps     = float(np.mean([r["steps"]      for r in results]))
    avg_mass      = float(np.mean([r["peak_mass"]  for r in results]))
    avg_reward    = float(np.mean([r["total_reward"] for r in results]))

    summary = {
        "avg_steps":  avg_steps,
        "avg_mass":   avg_mass,
        "avg_reward": avg_reward,
        "episodes":   results,
    }
    print(
        f"\n[loop] Eval summary → "
        f"avg_steps={avg_steps:.0f}  "
        f"avg_peak_mass={avg_mass:.1f}  "
        f"avg_reward={avg_reward:.2f}"
    )
    return summary


def pick_tier(stats: dict, current_tier: int) -> tuple[int, str]:
    """
    Decide which difficulty tier to train at next.
    Returns (tier_index, reason_string).
    """
    avg_steps = stats["avg_steps"]
    avg_mass  = stats["avg_mass"]

    if avg_steps < INSTANT_DEATH:
        # Dying almost immediately — jump up two tiers
        new_tier = min(current_tier + 2, len(TIERS) - 1)
        reason = f"dying instantly (avg {avg_steps:.0f} steps) → jumping to tier {new_tier}"
    elif avg_steps < STRUGGLING:
        # Dying quickly — go up one tier
        new_tier = min(current_tier + 1, len(TIERS) - 1)
        reason = f"struggling (avg {avg_steps:.0f} steps) → moving to tier {new_tier}"
    elif avg_steps >= GOOD and avg_mass >= MASS_GOOD:
        # Doing well — drop one tier (don't over-train on easy settings)
        new_tier = max(current_tier - 1, 0)
        reason = f"doing well (avg {avg_steps:.0f} steps, mass {avg_mass:.1f}) → easing to tier {new_tier}"
    else:
        # Middling — stay at same tier
        new_tier = current_tier
        reason = f"middling (avg {avg_steps:.0f} steps) → keeping tier {new_tier}"

    return new_tier, reason


def train(model_path: str, train_steps: int, tier: int) -> None:
    """Launch train.py as a subprocess with the chosen difficulty tier."""
    cfg = TIERS[tier]
    print(f"\n{'='*60}")
    print(f"[loop] TRAINING — tier {tier} ({cfg['label']})")
    print(f"[loop]   bots={cfg['num_bots']}  food={cfg['num_food']}  "
          f"map={cfg['map_size']}  steps={train_steps:,}")
    print(f"{'='*60}\n")

    cmd = [
        sys.executable, "train.py",
        "--resume",    model_path,
        "--total-steps", str(train_steps),
        "--num-bots",    str(cfg["num_bots"]),
        "--num-food",    str(cfg["num_food"]),
        "--map-size",    str(cfg["map_size"]),
        "--max-steps",   str(cfg["max_steps"]),
    ]
    subprocess.run(cmd, check=True)


def log_cycle(cycle: int, stats: dict, tier: int, reason: str) -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "cycle": cycle,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "avg_steps":  stats["avg_steps"],
        "avg_mass":   stats["avg_mass"],
        "avg_reward": stats["avg_reward"],
        "next_tier":  tier,
        "tier_label": TIERS[tier]["label"],
        "reason":     reason,
    }
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"[loop] Logged → {LOG_FILE}")


# ── Main loop ─────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Autonomous agar.io training loop")
    p.add_argument("--model",         default="checkpoints/latest.pt")
    p.add_argument("--eval-episodes", type=int,   default=3,       help="Episodes per eval")
    p.add_argument("--train-steps",   type=int,   default=500_000, help="Sim steps per training round")
    p.add_argument("--loops",         type=int,   default=0,       help="0 = run forever")
    p.add_argument("--start-tier",    type=int,   default=1,       help="Starting difficulty tier (0-4)")
    p.add_argument("--headless",      action="store_true",         help="Hide browser during eval")
    p.add_argument("--greedy",        action="store_true",         help="Deterministic policy during eval")
    p.add_argument("--eval-only",     action="store_true",         help="Only evaluate, skip training")
    args = p.parse_args()

    tier  = args.start_tier
    cycle = 0

    print(f"\n[loop] Starting autonomous training loop")
    print(f"[loop] Model: {args.model}")
    print(f"[loop] Eval episodes per cycle: {args.eval_episodes}")
    print(f"[loop] Train steps per cycle:   {args.train_steps:,}")
    print(f"[loop] Starting difficulty tier: {tier} ({TIERS[tier]['label']})")
    print(f"[loop] Max cycles: {'∞' if args.loops == 0 else args.loops}\n")

    while True:
        cycle += 1
        print(f"\n{'#'*60}")
        print(f"# CYCLE {cycle}" + (f" / {args.loops}" if args.loops else ""))
        print(f"{'#'*60}")

        # 1. Evaluate
        stats = evaluate(args.model, args.eval_episodes, args.headless, args.greedy)

        if args.eval_only:
            print("[loop] --eval-only set, stopping.")
            break

        # 2. Pick tier
        tier, reason = pick_tier(stats, tier)
        print(f"\n[loop] Decision: {reason}")

        # 3. Log
        log_cycle(cycle, stats, tier, reason)

        # 4. Train
        train(args.model, args.train_steps, tier)

        # 5. Check loop limit
        if args.loops > 0 and cycle >= args.loops:
            print(f"\n[loop] Reached {args.loops} cycles — done!")
            break

        print(f"\n[loop] Cycle {cycle} complete. Starting cycle {cycle + 1}…")
        time.sleep(2)


if __name__ == "__main__":
    main()
