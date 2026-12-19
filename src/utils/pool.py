"""
Runs that train side by side and guide each other.

At fixed points (every million steps of a level) each run saves its score and a copy of its model
in a shared folder, and the copies stay there. A run reaching a point is compared with what the
others were like at that same point, however long ago that was, so machines of different speeds
don't matter. For a run that isn't there yet, its last earlier copy in the level counts.
A run outside the top share then picks a guide from the top share. It keeps its own model and goes
on learning from its own games, but on a share of its samples it is also pulled towards what the
guide would do. The pull fades to nothing by the next check, so a run can always outgrow its guide.
Runs never wait for each other, and a missing or broken file only skips one round.
"""
import json
import os
import random
import time
from pathlib import Path

import torch

POOL_SHARE = 0.25         #== POOL: guides come from this top share of the runs
POOL_MIN_RUNS = 2         #== POOL: fewer comparable runs than this and nobody is guided
POOL_MIN_GAMES = 30       #== POOL: games needed for a score to count
POOL_CLEARLY = 2.0        #== POOL: a guide must score this many standard errors higher, so noise is not followed


class Pool:
    def __init__(self, folder: str, name: str, stage: str, every: int, log_dir: str = "logs"):
        self.folder, self.name, self.stage, self.every = Path(folder), name, stage, every
        self.log_path = Path(log_dir) / "pool.jsonl"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.rewards = []     # normal games since the last check
        self.started = None   # step at which the current guide was picked

    def add_game(self, reward: float):
        self.rewards.append(reward)

    def _comparable(self, point: int):
        """Every run as it was at this point of the stage, or at its last one before, best first."""
        found = {}
        for path in self.folder.glob("saved_*.json"):
            try:
                e = json.loads(path.read_text())
                if e["stage"] == self.stage and e["point"] <= point:
                    if e["name"] not in found or e["point"] > found[e["name"]]["point"]:
                        found[e["name"]] = e
            except (OSError, ValueError, KeyError):
                continue
        return sorted(found.values(), key=lambda e: -e["score"])

    def check(self, agent, step: int):
        """Share our score and model, and pick a guide if a top run is clearly better."""
        n = len(self.rewards)
        if n < POOL_MIN_GAMES:
            return  # keep collecting until the next check
        mean = sum(self.rewards) / n
        error2 = sum((r - mean) ** 2 for r in self.rewards) / (n - 1) / n
        self.rewards = []
        agent.set_guide(None)
        self.started = None
        try:
            point = step // self.every
            saved = f"saved_{self.stage}_{self.name}_{point:04d}"
            write_model(agent, self.folder / f"{saved}.pt")
            write_json(self.folder / f"{saved}.json",
                       {"name": self.name, "stage": self.stage, "point": point, "step": step, "score": mean,
                        "error2": error2, "games": n, "time": time.time(), "model": f"{saved}.pt"})
            ranked = self._comparable(point)
            rank = [e["name"] for e in ranked].index(self.name) + 1
            top = ranked[:max(1, int(len(ranked) * POOL_SHARE))]
            guide = None
            if len(ranked) >= POOL_MIN_RUNS and rank > len(top):
                # Any of the top runs, better ones more often
                pick = random.choices(top, weights=range(len(top), 0, -1))[0]
                if pick["score"] - mean > POOL_CLEARLY * (pick["error2"] + error2) ** 0.5:
                    agent.set_guide(str(self.folder / pick["model"]))
                    guide, self.started = pick["name"], step
                    print(f"[pool] Scored {mean:.2f}, rank {rank} of {len(ranked)}: "
                          f"guided by {guide} ({pick['score']:.2f}), saved at {pick['step'] / 1e6:.1f}M", flush=True)
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"time": time.time(), "stage": self.stage, "step": step, "score": mean,
                                    "rank": rank, "of": len(ranked), "action": "guided" if guide else "kept",
                                    "from": guide, "from_step": pick["step"] if guide else None}) + "\n")
        except Exception as err:  # a shared disk can hiccup: carry on alone
            agent.set_guide(None)
            print(f"[pool] Skipped this check: {err!r}", flush=True)

    def fade(self, agent, step: int):
        """Weaken the guide's pull in a straight line to 0 by the next check."""
        if self.started is not None:
            agent.guide_pull = max(0.0, 1.0 - (step - self.started) / self.every)


# Written aside and renamed, so nobody reads half a file
def write_model(agent, path: Path):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save({"network": agent.network.state_dict()}, tmp)  # all a guide needs
    os.replace(tmp, path)


def write_json(path: Path, data: dict):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)
