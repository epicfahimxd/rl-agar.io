"""Score this run's final model on fixed games and keep the best finished run as best.pt.

    python pick_best.py checkpoints/latest.pt POOL_DIR NAME [GAMES]

Every run plays the same games, so scores can be compared whenever each run finishes.
With TEST_MODELS=folder, it also plays games where half the bots are those models.
With REAL_TEST=1, it also plays games with real-game conditions.
"""
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
BOTS = tuple(int(n) for n in os.environ.get("BEST_BOTS", "16-30").split("-"))
_agent = None
_others = []


def load(model):
    global _agent, _others
    import torch
    from src.agents.ppo import PPOAgent
    from src.env.agario_sim import N_ACTIONS, OBS_DIM
    torch.set_num_threads(1)
    _agent = PPOAgent(OBS_DIM, N_ACTIONS, device="cpu")
    _agent.load(model)
    _others = []
    for path in sorted(Path(os.environ["TEST_MODELS"]).glob("*.pt")) if os.environ.get("TEST_MODELS") else []:
        _others.append(PPOAgent(OBS_DIM, N_ACTIONS, device="cpu"))
        _others[-1].load(str(path))


def play(job):
    """Mean of log peak mass: one lucky huge game should not decide the winner."""
    import math
    import torch
    from src.env.agario_sim import AgarIOEnv
    seed, kind = job
    torch.manual_seed(seed)
    env = AgarIOEnv(num_bots=BOTS, self_play_agent=_others if kind == "models" else None, self_play_frac=0.5,
                    real_games=1.0 if kind == "real" else 0.0)
    obs, _ = env.reset(seed=seed)
    peak, eaten, done = 10.0, 0, False
    while not done:
        obs, _, died, over, info = env.step(int(_agent.act(obs[None])[0][0]))
        peak, done = max(peak, info["mass"]), died or over
        eaten += info["bots_eaten"]
    return math.log(peak), peak, env.step_count, eaten


def replace(path: Path, write):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    write(tmp)
    os.replace(tmp, path)


def main():
    model, folder, name = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    games = int(sys.argv[4]) if len(sys.argv) > 4 else 400
    procs = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", 4)) - 1)
    with mp.get_context("spawn").Pool(procs, load, (model,)) as p:
        played = p.map(play, [(700_000 + i, "") for i in range(games)], chunksize=4)
        extra = {kind: p.map(play, [(start + i, kind) for i in range(games)], chunksize=4)
                 for kind, start, on in (("models", 800_000, "TEST_MODELS"), ("real", 900_000, "REAL_TEST")) if os.environ.get(on)}
    logs = [x[0] for x in played]
    mean = sum(logs) / games
    error = (sum((x - mean) ** 2 for x in logs) / (games - 1) / games) ** 0.5
    folder.mkdir(parents=True, exist_ok=True)
    result = {"from": name, "score": mean, "error": error, "games": games, "time": time.time(),
              "peak_mass": sum(x[1] for x in played) / games, "steps_survived": sum(x[2] for x in played) / games,
              "cells_eaten": sum(x[3] for x in played) / games, "group": os.environ.get("NAME", "")}
    for kind, rows in extra.items():
        result[kind] = {"score": sum(x[0] for x in rows) / games, "peak_mass": sum(x[1] for x in rows) / games,
                        "cells_eaten": sum(x[3] for x in rows) / games}
    if extra:
        log = Path("logs/metrics.jsonl")
        steps = [json.loads(line)["step"] for line in log.read_text().splitlines()] if log.exists() else []
        # The count starts again at each level, so add up where each one ended
        result["trained_steps"] = sum(a for a, b in zip(steps, steps[1:] + [0]) if b < a)
    replace(folder / f"final_{name}.pt", lambda t: shutil.copyfile(model, t))
    replace(folder / f"final_{name}.json", lambda t: t.write_text(json.dumps(result)))
    # Always choose from every finished run. If another finishes meanwhile, choose again.
    chosen = None
    for _ in range(5):
        done = [json.loads(p.read_text()) for p in folder.glob("final_*.json")]
        best = max(done, key=lambda r: r["score"])
        if best["from"] == chosen:
            break
        chosen = best["from"]
        replace(folder / "best.pt", lambda t: shutil.copyfile(folder / f"final_{chosen}.pt", t))
        replace(folder / "best.json", lambda t: t.write_text(json.dumps(best)))
        time.sleep(1)
    print(f"[best] {name}: average peak mass {result['peak_mass']:.0f}, score {mean:.3f} ± {error:.3f}. "
          f"Best of {len(done)} finished: {best['from']} ({best['score']:.3f})", flush=True)


if __name__ == "__main__":
    main()
