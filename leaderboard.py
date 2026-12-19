"""Play every chosen run's newest model in the same games and write down how each did.

Started by dashboard.py, which sends {"bots", "games", "out", "entries": [{"id", "name", "model", "step"}]}
on stdin. Every model gets the same starting positions, so the comparison is fair.
"""
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

FOOD_RULE = "nearest-food"  # a simple rule to compare with: always head for the closest pellet


def play(job):
    entry, model, bots, seed = job
    import torch
    torch.set_num_threads(1)
    from src.agents.ppo import PPOAgent
    from src.env.agario_sim import DIR_VECTORS, N_ACTIONS, OBS_DIM, AgarIOEnv, sight_for
    env = AgarIOEnv(num_bots=bots)
    agent = None
    if model:
        agent = PPOAgent(OBS_DIM, N_ACTIONS, device="cpu")
        agent.load(model)
        env.view_range = sight_for(agent)  # older models saw a fixed circle
        torch.manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    peak = kills = boss = 0
    died = timed_out = False
    while not (died or timed_out):
        if agent:
            action = int(agent.act(obs[None])[0][0])
        else:
            away = env.food[:, :2] - np.array(env.player.centroid())
            action = int((DIR_VECTORS @ away[np.hypot(*away.T).argmin()]).argmax())
        obs, _, died, timed_out, info = env.step(action)
        peak, kills, boss = max(peak, info["mass"]), kills + info["bots_eaten"], max(boss, info["boss"])
    return entry, peak, env.step_count / 12, not died, kills, boss


def main():
    from src.env.agario_sim import parse_bots
    task = json.load(sys.stdin)
    games, out, entries = task["games"], task["out"], task["entries"]
    entries.append({"id": FOOD_RULE, "name": "Nearest-food rule", "model": None, "step": None})
    results = {e["id"]: [] for e in entries}
    state = {"bots": task["bots"], "games": games, "started": time.time(), "running": True,
             "done": 0, "total": games * len(entries), "pid": os.getpid()}

    def save():
        rows = []
        for e in entries:
            r = results[e["id"]]
            if not r:
                continue
            peak = np.array([x[1] for x in r], float)
            rows.append({"id": e["id"], "name": e["name"], "step": e["step"], "games": len(r),
                         "peak": peak.mean(), "error": peak.std(ddof=1) / math.sqrt(len(r)) if len(r) > 1 else None,
                         "secs": float(np.mean([x[2] for x in r])), "survived": float(np.mean([x[3] for x in r])),
                         "kills": float(np.mean([x[4] for x in r])), "boss": sum(x[5] > 0 for x in r),
                         "boss_won": sum(x[5] == 2 for x in r)})
        rows.sort(key=lambda r: -r["peak"])
        with open(out + ".tmp", "w") as f:
            json.dump({**state, "rows": rows}, f)
        os.replace(out + ".tmp", out)

    with tempfile.TemporaryDirectory() as tmp:
        for i, e in enumerate(entries):  # training may replace the file while we play
            if e["model"]:
                e["model"] = shutil.copy(e["model"], os.path.join(tmp, f"{i}.pt"))
        save()
        # Game by game rather than model by model, so the table is comparable from early on
        jobs = [(e["id"], e["model"], parse_bots(task["bots"]), 30000 + g) for g in range(games) for e in entries]
        saved = time.time()
        with mp.get_context("spawn").Pool(max(1, min(6, (os.cpu_count() or 2) // 2))) as pool:
            for r in pool.imap_unordered(play, jobs):
                results[r[0]].append(r)
                state["done"] += 1
                if time.time() - saved > 1.5:
                    save()
                    saved = time.time()
    state["running"] = False
    save()


if __name__ == "__main__":
    main()
