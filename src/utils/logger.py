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
        self._ep_eaten = deque(maxlen=window)
        self._ep_splits = deque(maxlen=window)    # (splits, splits that led to a kill)
        self._ep_beaten = deque(maxlen=window)    # share of the starting bots eaten
        self._ep_boss = deque(maxlen=window)      # boss appeared
        self._boss_wins = deque(maxlen=window)    # result of each real boss fight
        self._practice_wins = deque(maxlen=window)
        self._hunt_splits = deque(maxlen=window)  # hunting practice, also kept apart
        self._real_masses = deque(maxlen=window)  # peak mass with real-game conditions
        self._start_time = time.time()
        self.global_step = 0
        self.n_episodes = 0

    def log_episode(self, reward: float, length: int, peak_mass: float, cells_eaten: int,
                    splits: int = 0, split_hits: int = 0, bots_beaten: float = 0.0, boss: int = 0, practice: bool = False,
                    hunt: bool = False, real: bool = False):
        """boss: 0 never appeared, 1 appeared, 2 beaten. Practice fights and games
        with real-game conditions are kept apart, so the other charts stay comparable."""
        self.n_episodes += 1
        if practice:
            self._practice_wins.append(boss == 2)
            return
        if hunt:
            self._hunt_splits.append((splits, split_hits))
            return
        if real:
            self._real_masses.append(peak_mass)
            return
        self._ep_beaten.append(bots_beaten)
        self._ep_boss.append(boss > 0)
        if boss:
            self._boss_wins.append(boss == 2)
        self._ep_rewards.append(reward)
        self._ep_lengths.append(length)
        self._ep_masses.append(peak_mass)
        self._ep_eaten.append(cells_eaten)
        self._ep_splits.append((splits, split_hits))

    def log_update(self, stats: Dict[str, Any], step: int):
        self.global_step = step
        row = {
            "step": step,
            "started": self._start_time,  # tells runs sharing this file apart
            "time": time.time() - self._start_time,
            "episodes": self.n_episodes,
            **stats,
        }
        if self._ep_rewards:
            row.update({
                "ep_reward_mean": float(sum(self._ep_rewards) / len(self._ep_rewards)),
                "ep_reward_max": float(max(self._ep_rewards)),
                "ep_length_mean": float(sum(self._ep_lengths) / len(self._ep_lengths)),
                # Older logs have ep_mass_mean and ep_bots_eaten_mean, which were never real
                "ep_peak_mass_mean": float(sum(self._ep_masses) / len(self._ep_masses)),
                "ep_cells_eaten_mean": float(sum(self._ep_eaten) / len(self._ep_eaten)),
                "ep_splits_mean": sum(s for s, _ in self._ep_splits) / len(self._ep_splits),
                "split_hit_rate": sum(h for _, h in self._ep_splits) / max(sum(s for s, _ in self._ep_splits), 1),
                "ep_bots_beaten_mean": float(sum(self._ep_beaten) / len(self._ep_beaten)),
                "ep_boss_seen_mean": float(sum(self._ep_boss) / len(self._ep_boss)),
                "n_episodes": self.n_episodes,
            })
        for key, wins in (("boss_win_rate", self._boss_wins), ("practice_win_rate", self._practice_wins)):
            if wins:
                row[key] = float(sum(wins) / len(wins))

        if self._real_masses:
            row["real_peak_mass_mean"] = float(sum(self._real_masses) / len(self._real_masses))

        if self._hunt_splits:
            splits, hits = map(sum, zip(*self._hunt_splits))
            row["hunt_hits_mean"] = hits / len(self._hunt_splits)
            row["hunt_hit_rate"] = hits / max(splits, 1)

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
        if not self.summary_path.exists():
            return  # stopped before the first log line
        with open(self.summary_path, "r") as f:
            d = json.load(f)
        d["running"] = False
        with open(self.summary_path, "w") as f:
            json.dump(d, f, indent=2)
