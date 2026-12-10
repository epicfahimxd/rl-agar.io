"""
Training logger: writes JSON-line metrics consumed by the web dashboard.
"""
import json
import time
from pathlib import Path
from collections import deque
from typing import Dict, Any


class TrainingLogger:
    def __init__(self, log_dir: str = "logs", window: int = 100):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.log_dir / "metrics.jsonl"
        self.summary_path = self.log_dir / "summary.json"
        self.window = window

        self._ep_rewards = deque(maxlen=window)
        self._ep_lengths = deque(maxlen=window)
        self._ep_masses = deque(maxlen=window)
        self._ep_bots = deque(maxlen=window)
        self._start_time = time.time()
        self.global_step = 0
        self.n_episodes = 0

    def log_episode(self, reward: float, length: int, final_mass: float, bots_eaten: int):
        self._ep_rewards.append(reward)
        self._ep_lengths.append(length)
        self._ep_masses.append(final_mass)
        self._ep_bots.append(bots_eaten)
        self.n_episodes += 1

    def log_update(self, stats: Dict[str, Any], step: int):
        self.global_step = step
        row = {
            "step": step,
            "time": time.time() - self._start_time,
            "episodes": self.n_episodes,
            **stats,
        }
        if self._ep_rewards:
            row.update({
                "ep_reward_mean": float(sum(self._ep_rewards) / len(self._ep_rewards)),
                "ep_reward_max": float(max(self._ep_rewards)),
                "ep_length_mean": float(sum(self._ep_lengths) / len(self._ep_lengths)),
                "ep_mass_mean": float(sum(self._ep_masses) / len(self._ep_masses)),
                "ep_bots_eaten_mean": float(sum(self._ep_bots) / len(self._ep_bots)),
                "n_episodes": self.n_episodes,
            })

        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(row) + "\n")

        self._write_summary(row)

    def _write_summary(self, latest: Dict):
        summary = {
            "latest": latest,
            "running": True,
            "elapsed": time.time() - self._start_time,
        }
        with open(self.summary_path, "w") as f:
            json.dump(summary, f, indent=2)

    def mark_done(self):
        with open(self.summary_path, "r") as f:
            d = json.load(f)
        d["running"] = False
        with open(self.summary_path, "w") as f:
            json.dump(d, f, indent=2)
