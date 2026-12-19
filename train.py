#!/usr/bin/env python3
"""
Train the PPO agent on the Agar.io simulation.

Usage:
    python train.py                          # default settings
    python train.py --total-steps 5_000_000
    python train.py --n-envs 8 --n-steps 1024
    python train.py --resume checkpoints/latest.pt

The agent is saved every --save-interval steps.
A live view of the agent playing opens in your browser (turn off with --no-viewer).
Live metrics are written to logs/ and displayed by the dashboard (python dashboard.py).
"""

import argparse
import os
import sys
import time
import signal
import socket
import subprocess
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
from src.utils.pool import Pool
from src.env.agario_sim import OBS_DIM, N_ACTIONS, GAME_SPEED, PRACTICE_STEP, PRACTICE_WINS, parse_bots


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
    #== SAMPLING: starts closer to even over all actions, then hands over to the learned choice
    p.add_argument("--even-start", type=float, default=None,
                   help="Share of each choice spread evenly at the start (default 0.5, or 0 with --resume)")
    p.add_argument("--even-until", type=float, default=0.5,
                   help="Fraction of the run by which that share has fallen to 0")
    p.add_argument("--hidden-dim", type=int, default=256, help="Network hidden dim")
    p.add_argument("--dropout", type=float, default=0.0,
                   help="Share of each hidden layer dropped while learning (0.2 keeps 80%%; default off)")
    p.add_argument("--save-interval", type=int, default=100_000, help="Checkpoint every N steps")
    p.add_argument("--log-interval", type=int, default=10_000, help="Log every N steps")
    p.add_argument("--resume", type=str, default=None, help="Resume from checkpoint path")
    p.add_argument("--map-size", type=int, default=5000, help="Simulation map size")
    p.add_argument("--num-food", type=int, default=500, help="Food pellets per map")
    p.add_argument("--num-bots", type=parse_bots, default=10,
                   help="Bot enemies per map: a number, or a range such as 6-12 for a changing crowd")
    p.add_argument("--max-steps", type=int, default=3000, help="Max steps per episode")
    p.add_argument("--device", type=str, default=None, help="cpu / cuda / auto")
    p.add_argument("--sync-envs", action="store_true", help="Run the games one after another (the default)")
    p.add_argument("--async-envs", action="store_true",
                   help="Run each game in its own process: much faster with 6+ bots, needs a core per game")
    p.add_argument("--self-play", action="store_true", help="Bots use trained policy (self-play)")
    p.add_argument("--self-play-frac", type=float, default=1.0, help="Fraction of bots using policy")
    p.add_argument("--opponent-refresh", type=int, default=0,
                   help="With a folder in RL_SELFPLAY_OPPONENT: every N steps, put this agent's model in its "
                        "live/ subfolder and reload the folder, so bots also play as the agents training now")
    p.add_argument("--opponent-name", type=str, default="run", help="This agent's file name in live/")
    p.add_argument("--no-boss", action="store_true", help="Turn the final boss off")
    p.add_argument("--boss-practice", type=float, default=0.0,
                   help="Share of games that start at the boss fight (0 to 1)")
    p.add_argument("--hunt-practice", type=float, default=0.0,
                   help="Share of games that start with prey in splitting range (0 to 1)")
    p.add_argument("--real-games", type=float, default=0.0,
                   help="Share of games with real-game conditions: map edge not visible, actions a little late")
    p.add_argument("--pool", type=str, default=None,
                   help="Folder shared by runs training side by side: the top quarter guides the rest")
    p.add_argument("--pool-name", type=str, default="run", help="This run's name in the pool")
    p.add_argument("--pool-stage", type=str, default="", help="Only runs in the same stage are compared")
    p.add_argument("--pool-every", type=int, default=1_000_000, help="Steps between checks")
    p.add_argument("--no-viewer", action="store_true", help="Don't open the live view")
    args = p.parse_args()
    if args.even_start is None:
        args.even_start = 0.0 if args.resume else 0.5
    if not (0 <= args.even_start < 1 and 0 < args.even_until <= 1):
        p.error("--even-start must be in [0, 1) and --even-until in (0, 1]")
    return args


def even_share(args, progress: float) -> float:
    """Even share of the sampling at this point (0 to 1) of the run: a straight line to 0."""
    return args.even_start * max(0.0, 1.0 - progress / args.even_until)


# The viewer gets its own checkpoint, refreshed far more often than the real saves
LIVE_MODEL = Path("checkpoints/live.pt")
LIVE_EVERY_SECS = 10


def opponent_files(folder: Path):
    """Models bots can play as: the folder's own, then live/, where agents training now keep a copy."""
    return sorted(folder.glob("*.pt")) + sorted((folder / "live").glob("*.pt"))


def share_opponent(folder: Path, name: str, save):
    """Put this agent's current model in live/ for the other agents, whole or not at all."""
    (folder / "live").mkdir(parents=True, exist_ok=True)
    tmp = folder / "live" / f".{name}.{os.getpid()}.tmp"
    save(str(tmp))
    os.replace(tmp, folder / "live" / f"{name}.pt")


def save_live(agent):
    """Write to a temp file first, so the viewer never reads a half-written one."""
    tmp = LIVE_MODEL.with_suffix(".tmp")
    agent.save(str(tmp))
    os.replace(tmp, LIVE_MODEL)


def start_viewer(args):
    """Open the live view in a separate process. Returns None if it can't start."""
    for port in range(7861, 7871):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                break
    else:
        print("[train] No free port for the live view; training without it")
        return None
    try:
        return subprocess.Popen(
            [sys.executable, str(Path(__file__).parent / "viewer.py"), "--open",
             "--port", str(port), "--model", str(LIVE_MODEL),
             "--num-bots", bots_label(args.num_bots), "--num-food", str(args.num_food),
             "--map-size", str(args.map_size), "--logs", "logs"],
            env={**os.environ, "OMP_NUM_THREADS": "1"},  # leave the CPU to training
        )
    except OSError as e:
        print(f"[train] Live view failed to start ({e}); training without it")
        return None



def follow_practice(skill: float, won: bool) -> float:
    """Harder boss practice after a win, easier after a loss. The steps balance out when the
    share of wins is PRACTICE_WINS."""
    change = PRACTICE_STEP * ((1.0 - PRACTICE_WINS) if won else -PRACTICE_WINS)
    return min(1.0, max(0.0, skill + change))


def bots_label(num_bots) -> str:
    return "-".join(map(str, num_bots)) if isinstance(num_bots, tuple) else str(num_bots)


def make_env(map_size, num_food, num_bots, max_ep_steps, seed=0,
             self_play_agent=None, self_play_frac=1.0, boss=True, boss_practice=0.0, hunt_practice=0.0, real_games=0.0, own_process=False):
    def _thunk():
        if own_process:
            # Ctrl+C and the cluster's time limit reach every process. Only the trainer
            # should act on them, so it can still finish its update and save.
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            torch.set_num_threads(1)
        env = AgarIOEnv(
            map_size=map_size,
            num_food=num_food,
            num_bots=num_bots,
            max_steps=max_ep_steps,
            self_play_agent=self_play_agent,
            self_play_frac=self_play_frac,
            boss=boss,
            boss_practice=boss_practice,
            hunt_practice=hunt_practice,
            real_games=real_games,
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
        # Use pool opponent if provided, otherwise fall back to current checkpoint.
        # A folder means every model in it: each bot plays as one of them, drawn at random
        opponent_path = os.environ.get("RL_SELFPLAY_OPPONENT", args.resume or "")
        if opponent_path and _Path(opponent_path).is_dir():
            if args.opponent_refresh and args.resume:   # the others meet this agent from the start
                import shutil
                share_opponent(_Path(opponent_path), args.opponent_name, lambda t: shutil.copyfile(args.resume, t))
            files = opponent_files(_Path(opponent_path))
            if not files:
                raise SystemExit(f"[train] No models in {opponent_path}")
            sp_agent = [_PPO(obs_dim=OBS_DIM, action_dim=N_ACTIONS) for _ in files]
            for bot, file in zip(sp_agent, files):
                bot.load(str(file))
            print(f"[train] Self-play ON — {int(args.self_play_frac*100)}% of bots play as one of "
                  f"{len(files)} models: {', '.join(f.stem for f in files)}")
        elif opponent_path and _Path(opponent_path).exists():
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
                 self_play_agent=sp_agent, self_play_frac=args.self_play_frac,
                 boss=not args.no_boss, boss_practice=args.boss_practice,
                 hunt_practice=args.hunt_practice, real_games=args.real_games, own_process=args.async_envs)
        for i in range(args.n_envs)
    ]
    if args.async_envs:
        envs = AsyncVectorEnv(env_fns, context="spawn")  # forking after torch has started can deadlock
    else:
        envs = SyncVectorEnv(env_fns)

    print(f"[train] obs_dim={OBS_DIM}  action_dim={N_ACTIONS}")

    # --- Agent ---
    agent = PPOAgent(
        obs_dim=OBS_DIM,
        action_dim=N_ACTIONS,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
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

    agent.even_mix = even_share(args, 0.0)

    viewer = None
    if not args.no_viewer:
        save_live(agent)
        viewer = start_viewer(args)
    last_live = time.time()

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
    pool = Pool(args.pool, args.pool_name, args.pool_stage, args.pool_every) if args.pool else None
    next_pool = args.pool_every
    opponents = os.environ.get("RL_SELFPLAY_OPPONENT", "")
    refresh = args.opponent_refresh if args.self_play and opponents and Path(opponents).is_dir() else 0
    next_refresh = refresh

    envs.set_attr("practice_skill", agent.practice_skill)
    obs, _ = envs.reset()
    obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
    dones_t = torch.zeros(args.n_envs, device=device)

    # Per-env episode accumulators for tracking
    ep_reward_buf = np.zeros(args.n_envs, dtype=np.float32)
    ep_length_buf = np.zeros(args.n_envs, dtype=np.int32)
    ep_peak_mass = np.zeros(args.n_envs)
    ep_cells_eaten = np.zeros(args.n_envs, dtype=np.int64)
    ep_splits = {k: np.zeros(args.n_envs, dtype=np.int64) for k in ("split", "split_hit")}
    ep_boss = {k: np.zeros(args.n_envs, dtype=np.int64) for k in ("bots_beaten", "bots_started", "boss", "practice", "hunt", "real")}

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
        agent.even_mix = even_share(args, (update - 1) / n_updates)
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
            if "mass" in infos:  # missing on the step where an env restarts
                ep_peak_mass = np.maximum(ep_peak_mass, infos["mass"])
                ep_cells_eaten += infos["bots_eaten"]
                for k, n in ep_splits.items():
                    n += infos[k]
                for k, best in ep_boss.items():
                    np.maximum(best, infos[k], out=best)
            for i in range(args.n_envs):
                if dones[i]:
                    ep_infos.append({
                        "r": float(ep_reward_buf[i]),
                        "l": int(ep_length_buf[i]),
                        "mass": float(ep_peak_mass[i]),
                        "eaten": int(ep_cells_eaten[i]),
                        "splits": int(ep_splits["split"][i]),
                        "split_hits": int(ep_splits["split_hit"][i]),
                        **{k: int(best[i]) for k, best in ep_boss.items()},
                    })
                    ep_reward_buf[i] = 0.0
                    ep_length_buf[i] = 0
                    ep_peak_mass[i] = 0.0
                    ep_cells_eaten[i] = 0
                    for n in ep_splits.values():
                        n[i] = 0
                    for best in ep_boss.values():
                        best[i] = 0

            rewards_t = torch.tensor(rewards, dtype=torch.float32, device=device)
            dones_t_step = torch.tensor(dones, dtype=torch.float32, device=device)
            values_t = torch.tensor(values, dtype=torch.float32, device=device).view(args.n_envs)
            lp_t = torch.tensor(log_probs, dtype=torch.float32, device=device)

            buffer.add(obs_t, torch.tensor(actions, device=device), lp_t, rewards_t, values_t, dones_t_step)

            obs_t = torch.tensor(next_obs, dtype=torch.float32, device=device)
            dones_t = dones_t_step
            global_step += args.n_envs

        # Log episode completions
        fights = [ep["boss"] == 2 for ep in ep_infos if ep["practice"]]
        for won in fights:
            agent.practice_skill = follow_practice(agent.practice_skill, won)
        if fights:
            envs.set_attr("practice_skill", agent.practice_skill)
        for ep in ep_infos:
            if pool and not (ep["practice"] or ep["hunt"] or ep["real"]):
                pool.add_game(ep["r"])
            logger.log_episode(
                reward=float(ep.get("r", 0.0)),
                length=int(ep.get("l", 0)),
                peak_mass=ep["mass"],
                cells_eaten=ep["eaten"],
                splits=ep["splits"],
                split_hits=ep["split_hits"],
                bots_beaten=ep["bots_beaten"] / max(ep["bots_started"], 1),
                boss=ep["boss"],
                practice=bool(ep["practice"]),
                hunt=bool(ep["hunt"]),
                real=bool(ep["real"]),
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

        if pool:
            pool.fade(agent, global_step)
            if global_step >= next_pool:
                pool.check(agent, global_step)
                next_pool += args.pool_every

        if refresh and global_step >= next_refresh:
            share_opponent(Path(opponents), args.opponent_name, agent.save)
            files = opponent_files(Path(opponents))
            loaded = envs.call("load_opponents", [str(f) for f in files])
            print(f"[train] Opponents reloaded: {min(loaded)} models, including {len(list((Path(opponents) / 'live').glob('*.pt')))} "
                  f"agents training now", flush=True)
            next_refresh += refresh

        if viewer and time.time() - last_live > LIVE_EVERY_SECS:
            save_live(agent)
            last_live = time.time()

        # --- Logging ---
        if global_step >= next_log:
            sps = int(global_step / (time.time() - start_time))
            logger.log_update({**stats, "sps": sps, "total_steps": args.total_steps,
                               "num_bots": bots_label(args.num_bots), "game_speed": GAME_SPEED, "dropout": args.dropout,
                               "practice_level": agent.practice_skill, "even_mix": agent.even_mix}, global_step)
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
                f"even={agent.even_mix:.0%}  "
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
    if viewer:
        viewer.terminate()
        print("[train] Live view closed. To keep watching: python viewer.py")
    print(f"[train] Done! Final model → models/final.pt")


if __name__ == "__main__":
    main()
