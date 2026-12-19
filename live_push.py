#!/usr/bin/env python3
"""
Feed the public live page (live_page/, on Vercel) from this Mac.

    python live_push.py https://THE-PAGE.vercel.app           # Ctrl+C to stop
    python live_push.py https://THE-PAGE.vercel.app --stats   # only the table of all agents

Every minute it sends the stats of every agent there has been, then plays the newest model of each
agent in training for a minute of game time and sends the recording. hpc/watch.sh has to be running to bring new models here.
The secret that allows sending is in checkpoints/live_secret.txt.
"""
import argparse
import base64
import gzip
import json
import os
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch

import dashboard
import split
from src.agents.ppo import PPOAgent
from src.utils.opponents import MIX, opponent_models
from src.env.agario_sim import AgarIOEnv, PolicyBot, N_ACTIONS, OBS_DIM, camera_zoom, parse_bots, view_half_size

CLIP_SECS = 60
PER_SEC = 12   # decisions per second of game time
KEEP = 2       # record every second decision; the page moves smoothly in between
KEEP_MANY = 4  # with more than 4 agents, or the recording gets too big for the page's storage


_models = {}  # path -> (modified, agent): trained agents playing as bots, shared by every game


def opponents(paths):
    """The agents for these files, loaded again only when a file changes."""
    out = []
    for path in paths:
        try:
            stamp = path.stat().st_mtime
            if _models.get(path, (None,))[0] != stamp:
                agent = PPOAgent(OBS_DIM, N_ACTIONS, device="cpu")
                agent.load(str(path))
                _models[path] = (stamp, agent)
            out.append(_models[path][1])
        except Exception:
            if path in _models:  # mid-copy: keep the older one
                out.append(_models[path][1])
    return out


class Game:
    """One agent's game. It carries on from clip to clip."""

    def __init__(self, folder: Path):
        self.folder, self.bots, self.loaded, self.number = folder, None, None, 0
        self.agent = PPOAgent(OBS_DIM, N_ACTIONS, device="cpu")

    def prepare(self, bots: str):
        model = self.folder / "latest.pt"
        if model.stat().st_mtime != self.loaded:
            stamp = model.stat().st_mtime
            try:
                self.agent.load(str(model))
                self.loaded = stamp
            except Exception:
                if self.loaded is None:
                    raise  # otherwise it is mid-copy: keep playing the older model
        # Agents that train against other trained agents meet them here too. New bots use the
        # newest list; those already in the game keep theirs
        mixed = opponents(opponent_models(self.folder))
        if bots != self.bots:
            self.bots, self.env = bots, AgarIOEnv(num_bots=parse_bots(bots), max_steps=4000)
            self.mix(mixed)
            self.obs, _ = self.env.reset()
            self.number += 1
        self.mix(mixed)

    def mix(self, mixed):
        self.env.self_play_agent, self.env.self_play_frac = mixed or None, MIX if mixed else 1.0

    def clip(self, keep: int):
        frames, food, gone, static = [], {}, [], {}
        for k in range(CLIP_SECS * PER_SEC):
            env = self.env
            obs = torch.tensor(self.obs, dtype=torch.float32)[None]
            with torch.no_grad():
                probs = torch.softmax(self.agent.network.actor(self.agent.network.trunk(obs))[0], -1)
            if k % keep == 0:
                t, g = len(frames), self.number
                if g not in static:
                    static[g] = env.viruses.round().astype(int).tolist()
                half_w, half_h = view_half_size(camera_zoom(env.player_cells))
                cx, cy = env.player.centroid()
                seen = set()
                for x, y in env.food[:, :2]:
                    if abs(x - cx) < half_w * 1.15 and abs(y - cy) < half_h * 1.15:
                        seen.add((g, round(x), round(y)))
                for key in seen:
                    food.setdefault(key, t)
                for key in [f for f in food if f not in seen]:
                    gone.append([key[0], key[1], key[2], food.pop(key), t])
                mass = env._total_player_mass()
                flat = lambda cells, extra=lambda c: []: [v for c in cells for v in (round(c.x), round(c.y), round(c.r), *extra(c))]
                frames.append([g, round(mass), flat(env.player_cells),
                               # 0 prey, 1 threat, 2 even; 3 more for a trained agent
                               [v for b in env.bots for c in b.cells for v in (round(c.x), round(c.y), round(c.r),
                                {"prey": 0, "threat": 1, "even": 2}[env.relation(c)] + 3 * isinstance(b, PolicyBot))],
                               flat(env.boss.cells) if env.boss else [],
                               (probs * 1000).round().int().tolist()])
            action = int(torch.multinomial(probs, 1))
            self.obs, _, died, over, _ = env.step(action)
            if died or over:
                self.obs, _ = env.reset()
                self.number += 1
        gone += [[g, x, y, since, len(frames)] for (g, x, y), since in food.items()]
        return {"frames": frames, "food": gone, "viruses": static}


def history(path: Path, points=160):
    """[steps, peak mass, cells eaten] over the whole run, counting on from level to level."""
    rows, offset, last = [], 0, 0
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r["step"] <= last:
            offset += last
        last = r["step"]
        if "ep_peak_mass_mean" in r:
            rows.append([offset + last, round(r["ep_peak_mass_mean"], 1), round(r["ep_cells_eaten_mean"], 2)])
    keep = sorted(set(np.linspace(0, len(rows) - 1, min(points, len(rows))).astype(int))) if rows else []
    return [rows[i] for i in keep]


def boss_fights(row: dict):
    """[bosses beaten, bosses spawned] behind practice_win_rate, or None if the log does not settle it.
    The log has only the share won of the last 100 practice fights. About 30% of games are such fights,
    so the number of games tells whether there were 100 yet, and which smaller numbers are possible."""
    rate, games = row.get("practice_win_rate"), row.get("episodes", 0)
    if rate is None:
        return None
    mean, spread = 0.3 * games, 4 * (0.21 * games) ** 0.5
    low, high = max(1, min(100, int(mean - spread))), min(100, int(mean + spread) + 1)
    fits = [n for n in range(low, high + 1) if abs(rate * n - round(rate * n)) < 1e-6]
    return [round(rate * fits[0]), fits[0]] if len(fits) == 1 else None


def all_agents():
    """Stats of every run the dashboard knows: training, waiting and ended. Newest first."""
    out = []
    for info, rows in dashboard.find_runs():
        last = info["latest"]
        stat = lambda k, d=2: round(last[k], d) if last.get(k) is not None else None
        points = [[r["step"], round(r["ep_peak_mass_mean"], 1), round(r.get("ep_cells_eaten_mean", 0), 2)]
                  for r in rows if "ep_peak_mass_mean" in r]
        keep = sorted(set(np.linspace(0, len(points) - 1, min(80, len(points))).astype(int))) if points else []
        name = info["name"]
        if info.get("job") and name.startswith("Job "):  # still in the queue: the task number is the agent's number
            name = "agents_" + info["job"].split("_")[-1]
        out.append({
            "id": info["id"], "name": name, "status": info["status"], "cluster": "job" in info,
            "level": info.get("stage"), "bots": last.get("num_bots"), "games": info.get("games"),
            "steps": last["step"], "sps": round(info["speed"]) if info["speed"] else None,
            "peak": stat("ep_peak_mass_mean", 1), "best": max((p[1] for p in points), default=None),
            "secs": round(last["ep_length_mean"] / PER_SEC * last.get("game_speed", 1)) if last.get("ep_length_mean") is not None else None,
            "eaten": stat("ep_cells_eaten_mean"), "splits": stat("ep_splits_mean"), "hits": stat("split_hit_rate", 4),
            "practice": stat("practice_win_rate"), "fights": boss_fights(last), "reward": stat("ep_reward_mean"), "entropy": stat("entropy"),
            "logged": info["modified"] if rows else None,
            "ends": time.time() + info["eta"] if info.get("eta") is not None else None,
            "history": [points[i] for i in keep]})
    return sorted(out, key=lambda a: -(a["logged"] or time.time()))


def send(url: str, secret: str, data: dict) -> str:
    body = base64.b64encode(gzip.compress(json.dumps(data, separators=(",", ":")).encode()))
    request = urllib.request.Request(url, data=body, method="POST",
                                     headers={"authorization": "Bearer " + secret, "content-type": "text/plain"})
    with urllib.request.urlopen(request, timeout=30) as reply:
        return f"{len(body) / 1000:.0f} kB: {reply.status}"


def in_training():
    """Folders of every cluster agent that is training now and has a model to play."""
    folders = [split.CHECKPOINTS / ("hpc_job_" + info["job"]) for info, _ in dashboard.cluster_jobs()
               if info["status"] == "live" and info["model"]]
    return folders or split.agents()[1]  # nothing is training: the newest job's last models


def main():
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("--job", type=int, help="Play only this array job's agents (default: all in training)")
    p.add_argument("--stats", action="store_true", help="Send only the table of all agents, no games")
    p.add_argument("--once", action="store_true", help="Send one clip and stop")
    args = p.parse_args()
    split.JOB = args.job
    secret = (split.CHECKPOINTS / "live_secret.txt").read_text().strip()
    games, number, due = {}, int(time.time()), time.time()
    url = args.url.rstrip("/") + "/api/live"
    while True:
        try:
            table = all_agents()
            size = send(url + "?part=stats", secret, {"time": time.time(), "agents": table})
            print(f"{time.strftime('%H:%M:%S')}  sent stats of {len(table)} agents, {size}", flush=True)
        except Exception as err:
            print(f"{time.strftime('%H:%M:%S')}  stats not sent: {err!r}", flush=True)
        try:
            if args.stats:
                folders = []
            else:
                folders = split.agents()[1] if args.job else in_training()
            out = []
            keep = KEEP if len(folders) <= 4 else KEEP_MANY
            for folder in folders:
                row = split.last_row(folder / "metrics.jsonl")
                about = split.last_row(folder / "job.json")
                game = games.setdefault(folder.name, Game(folder))
                game.prepare(str(row.get("num_bots", "3-6")))
                hist = history(folder / "metrics.jsonl")
                stat = lambda k, d=2: round(row[k], d) if k in row else None
                out.append({
                    "name": split.label(folder), "level": (folder / "stage.txt").read_text().strip(),
                    "bots": row.get("num_bots"), "steps": hist[-1][0] if hist else 0, "sps": row.get("sps"),
                    "peak": stat("ep_peak_mass_mean", 0), "secs": stat("ep_length_mean", 0) and round(row["ep_length_mean"] / PER_SEC),
                    "eaten": stat("ep_cells_eaten_mean"), "practice": stat("practice_win_rate"), "fights": boss_fights(row),
                    "logged": (folder / "metrics.jsonl").stat().st_mtime,
                    "ends": about["started"] + about["hours"] * 3600 if "hours" in about else None,
                    "history": hist, "clip": game.clip(keep)})
            if out:
                number += 1
                size = send(url, secret, {"id": number, "time": time.time(), "fps": PER_SEC / keep, "agents": out})
                print(f"{time.strftime('%H:%M:%S')}  sent games of {len(out)} agents, {size}", flush=True)
        except Exception as err:  # offline or a file mid-copy: try again next minute
            print(f"{time.strftime('%H:%M:%S')}  not sent: {err!r}", flush=True)
        if args.once:
            return
        due = max(due + CLIP_SECS, time.time())
        time.sleep(max(0, due - time.time()))


if __name__ == "__main__":
    main()
