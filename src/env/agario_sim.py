"""
Agar.io Simulation Environment

A faithful gymnasium-compatible simulation of Agar.io core mechanics:
- Eat food pellets to grow
- Eat smaller cells to grow faster
- Avoid cells larger than you (they eat you)
- Cell speed decreases as mass increases
- Split and eject mass actions
- Virus mechanics (future)

State: feature vector of [own_mass, border_dists, nearest_food, nearest_threats, nearest_targets]
Actions: 16 directions + split + eject mass = 18 discrete actions
"""

import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, List, Dict, Any


# Precompute direction vectors for 16 discrete directions
N_DIR = 16
_ANGLES = np.linspace(0, 2 * math.pi, N_DIR, endpoint=False)
DIR_VECTORS = np.column_stack([np.cos(_ANGLES), np.sin(_ANGLES)])

ACTION_MOVE = 0       # actions 0..N_DIR-1
ACTION_SPLIT = N_DIR
ACTION_EJECT = N_DIR + 1
N_ACTIONS = N_DIR + 2

# Observation parameters
N_FOOD_OBS = 20       # nearest food pellets
N_THREAT_OBS = 10     # nearest cells bigger than us
N_TARGET_OBS = 10     # nearest cells smaller than us (can eat)


def mass_to_radius(mass: float) -> float:
    """Real agar.io: r = 10 * sqrt(mass)"""
    return 10.0 * math.sqrt(max(mass, 0.01))


def radius_to_mass(r: float) -> float:
    return (r / 10.0) ** 2


def cell_speed(mass: float) -> float:
    """Speed decreases with mass: v = 2.2 * mass^-0.439 (approx agar.io formula)"""
    return max(2.5, 50.0 * (mass ** -0.439))


OBS_DIM = (
    1               # own normalized mass
    + 4             # border distances
    + N_FOOD_OBS * 3     # food: [dx, dy, mass_ratio]
    + N_THREAT_OBS * 3   # threats: [dx, dy, size_ratio]
    + N_TARGET_OBS * 3   # targets: [dx, dy, size_ratio]
)


class PlayerCell:
    """A single blob the player controls (supports splitting into multiple)."""

    def __init__(self, x: float, y: float, mass: float):
        self.x = x
        self.y = y
        self.mass = mass
        self.vx = 0.0
        self.vy = 0.0
        self.merge_timer = 0  # ticks before this cell can re-merge

    @property
    def r(self):
        return mass_to_radius(self.mass)

    def move_toward(self, dx: float, dy: float, map_size: float):
        norm = math.hypot(dx, dy)
        if norm < 1e-6:
            return
        speed = cell_speed(self.mass)
        self.x = np.clip(self.x + (dx / norm) * speed, self.r, map_size - self.r)
        self.y = np.clip(self.y + (dy / norm) * speed, self.r, map_size - self.r)
        if self.merge_timer > 0:
            self.merge_timer -= 1


class BotCell:
    """Simple enemy bot."""

    def __init__(self, x: float, y: float, mass: float, rng: np.random.Generator):
        self.x = x
        self.y = y
        self.mass = mass
        self.rng = rng
        self._angle = rng.uniform(0, 2 * math.pi)
        self._change_timer = 0

    @property
    def r(self):
        return mass_to_radius(self.mass)

    def update(self, food: np.ndarray, player_cells: List[PlayerCell], map_size: float):
        """Very simple bot: eat nearby food, flee from bigger players, chase smaller."""
        self._change_timer -= 1
        if self._change_timer <= 0:
            self._change_timer = self.rng.integers(10, 40)
            # Decide a target direction
            best_dx, best_dy = math.cos(self._angle), math.sin(self._angle)

            # Flee from player cells bigger than us
            if player_cells:
                for pc in player_cells:
                    if pc.mass > self.mass * 1.1:
                        dist = math.hypot(pc.x - self.x, pc.y - self.y)
                        if dist < 400:
                            best_dx = self.x - pc.x
                            best_dy = self.y - pc.y
                            break
                    elif pc.mass < self.mass * 0.9:
                        dist = math.hypot(pc.x - self.x, pc.y - self.y)
                        if dist < 300:
                            best_dx = pc.x - self.x
                            best_dy = pc.y - self.y
                            break

            # Seek nearest food
            if len(food) > 0:
                dists = np.hypot(food[:, 0] - self.x, food[:, 1] - self.y)
                nearest_idx = int(np.argmin(dists))
                if dists[nearest_idx] < 500:
                    best_dx = food[nearest_idx, 0] - self.x
                    best_dy = food[nearest_idx, 1] - self.y

            self._angle = math.atan2(best_dy, best_dx)

        speed = cell_speed(self.mass)
        norm = max(math.hypot(math.cos(self._angle), math.sin(self._angle)), 1e-6)
        self.x = np.clip(self.x + math.cos(self._angle) / norm * speed, self.r, map_size - self.r)
        self.y = np.clip(self.y + math.sin(self._angle) / norm * speed, self.r, map_size - self.r)


class PolicyBot:
    """
    Self-play bot: uses a trained PPO agent to choose actions instead of
    a hand-coded heuristic. Drop-in replacement for BotCell.
    """

    def __init__(self, x: float, y: float, mass: float, agent, map_size: float,
                 view_range: float = 800.0, infer_every: int = 3):
        self.x = x
        self.y = y
        self.mass = mass
        self._agent = agent
        self._map_size = map_size
        self._view_range = view_range
        self._infer_every = infer_every  # only run NN every N steps (saves 3x compute)
        self._step_count = 0
        self._last_action = 4  # default: move right

    @property
    def r(self):
        return mass_to_radius(self.mass)

    def _get_obs(self, food: np.ndarray, all_bots: list,
                 player_cells: list) -> np.ndarray:
        """Build an observation vector from THIS bot's perspective."""
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        idx = 0
        cx, cy = self.x, self.y
        total_mass = max(self.mass, 1e-6)
        vr = self._view_range

        # Own mass
        obs[idx] = float(np.clip(math.log(total_mass + 1) / math.log(5001), 0, 1))
        idx += 1

        # Border distances
        obs[idx]     = float(np.clip(cy / vr, 0, 1))
        obs[idx + 1] = float(np.clip((self._map_size - cx) / vr, 0, 1))
        obs[idx + 2] = float(np.clip((self._map_size - cy) / vr, 0, 1))
        obs[idx + 3] = float(np.clip(cx / vr, 0, 1))
        idx += 4

        # Nearest food
        if len(food) > 0:
            diffs = food[:, :2] - [cx, cy]
            dists = np.hypot(diffs[:, 0], diffs[:, 1])
            in_view = dists < vr
            if in_view.any():
                visible_food = food[in_view]
                visible_dists = dists[in_view]
                k = min(N_FOOD_OBS, len(visible_dists))
                sorted_idx = np.argpartition(visible_dists, k - 1)[:k]
                sorted_idx = sorted_idx[np.argsort(visible_dists[sorted_idx])]
                for i in sorted_idx:
                    obs[idx]     = float(np.clip(diffs[in_view][i, 0] / vr, -1, 1))
                    obs[idx + 1] = float(np.clip(diffs[in_view][i, 1] / vr, -1, 1))
                    obs[idx + 2] = float(np.clip(visible_food[i, 2] / total_mass, 0, 1))
                    idx += 3
                    k -= 1
                    if k == 0:
                        break
        idx = 5 + N_FOOD_OBS * 3

        # Threats (player + bigger bots) and targets (smaller bots)
        threats, targets = [], []
        for entity in list(player_cells) + [b for b in all_bots if b is not self]:
            ex = entity.x if hasattr(entity, 'x') else entity.x
            ey = entity.y if hasattr(entity, 'y') else entity.y
            em = (entity.mass if hasattr(entity, 'mass')
                  else sum(pc.mass for pc in [entity]))
            dist = math.hypot(ex - cx, ey - cy)
            if dist > vr:
                continue
            ratio = em / total_mass
            entry = (dist, ex - cx, ey - cy, ratio)
            if em > total_mass * 1.1:
                threats.append(entry)
            elif total_mass > em * 1.1:
                targets.append(entry)

        threats.sort(key=lambda e: e[0])
        targets.sort(key=lambda e: e[0])

        for i, (_, dx, dy, ratio) in enumerate(threats[:N_THREAT_OBS]):
            obs[idx + i * 3]     = float(np.clip(dx / vr, -1, 1))
            obs[idx + i * 3 + 1] = float(np.clip(dy / vr, -1, 1))
            obs[idx + i * 3 + 2] = float(np.clip(ratio, 0, 5))
        idx += N_THREAT_OBS * 3

        for i, (_, dx, dy, ratio) in enumerate(targets[:N_TARGET_OBS]):
            obs[idx + i * 3]     = float(np.clip(dx / vr, -1, 1))
            obs[idx + i * 3 + 1] = float(np.clip(dy / vr, -1, 1))
            obs[idx + i * 3 + 2] = float(np.clip(ratio, 0, 1))

        return obs

    def update(self, food: np.ndarray, player_cells: list, map_size: float,
               all_bots: list = None):
        """Choose action with the policy and move."""
        import torch
        self._step_count += 1
        # Only run NN inference every _infer_every steps to save compute
        if self._step_count % self._infer_every == 0:
            obs = self._get_obs(food, all_bots or [], player_cells)
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                self._last_action = int(self._agent.act_greedy(obs_t)[0])

        action = self._last_action
        if action < N_DIR:
            dx, dy = DIR_VECTORS[action]
            speed = cell_speed(self.mass)
            self.x = float(np.clip(self.x + dx * speed, self.r, map_size - self.r))
            self.y = float(np.clip(self.y + dy * speed, self.r, map_size - self.r))
        # split/eject not modelled for bots — treat as no-op


class AgarIOEnv(gym.Env):
    """
    Agar.io simulation gymnasium environment.

    Observation space: float32 vector of shape (OBS_DIM,), values in [-1, 1]
    Action space: Discrete(18)  — 16 directions, split, eject
    """

    metadata = {"render_modes": ["rgb_array", "human"]}

    def __init__(
        self,
        map_size: int = 3000,
        num_food: int = 400,
        num_bots: int = 8,
        max_steps: int = 3000,
        view_range: float = 800.0,
        render_mode: Optional[str] = None,
        self_play_agent=None,   # if set, bots use this policy (self-play)
        self_play_frac: float = 1.0,  # fraction of bots that use the policy
    ):
        super().__init__()
        self.map_size = map_size
        self.num_food = num_food
        self.num_bots = num_bots
        self.max_steps = max_steps
        self.view_range = view_range
        self.render_mode = render_mode
        self.self_play_agent = self_play_agent
        self.self_play_frac = self_play_frac

        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(N_ACTIONS)

        # State initialized in reset()
        self.player_cells: List[PlayerCell] = []
        self.bots: List[BotCell] = []
        self.food: np.ndarray = np.zeros((0, 3))  # [x, y, mass]
        self.step_count = 0
        # Previous-step bot positions for escape/hunt reward shaping
        self._prev_bot_dists: dict = {}  # id(bot) -> distance to player centroid
        self._prev_action: int = -1       # for momentum reward (penalise sudden reversals)

    # ------------------------------------------------------------------
    # Core gymnasium interface
    # ------------------------------------------------------------------

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        self.step_count = 0

        cx = self.map_size / 2 + self.np_random.uniform(-200, 200)
        cy = self.map_size / 2 + self.np_random.uniform(-200, 200)
        self.player_cells = [PlayerCell(cx, cy, mass=10.0)]

        n_policy = int(self.num_bots * self.self_play_frac) if self.self_play_agent else 0
        n_heuristic = self.num_bots - n_policy
        self.bots = []
        for _ in range(n_heuristic):
            self.bots.append(BotCell(
                self.np_random.uniform(50, self.map_size - 50),
                self.np_random.uniform(50, self.map_size - 50),
                float(self.np_random.uniform(5, 60)),
                self.np_random,
            ))
        for _ in range(n_policy):
            self.bots.append(PolicyBot(
                self.np_random.uniform(50, self.map_size - 50),
                self.np_random.uniform(50, self.map_size - 50),
                float(self.np_random.uniform(5, 60)),
                self.self_play_agent,
                self.map_size,
                self.view_range,
            ))

        self._spawn_food(self.num_food)
        self._prev_log_mass = math.log(self._total_player_mass())
        self._prev_bot_dists = {}
        self._prev_action = -1
        return self._get_obs(), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        self.step_count += 1
        prev_mass = self._total_player_mass()

        # --- Apply action ---
        if action < N_DIR:
            dx, dy = DIR_VECTORS[action]
            for pc in self.player_cells:
                pc.move_toward(dx, dy, self.map_size)
        elif action == ACTION_SPLIT:
            self._do_split()
        elif action == ACTION_EJECT:
            self._do_eject()

        # --- Update bots ---
        for bot in self.bots:
            if isinstance(bot, PolicyBot):
                bot.update(self.food, self.player_cells, self.map_size, all_bots=self.bots)
            else:
                bot.update(self.food, self.player_cells, self.map_size)

        # --- Merge player cells back together ---
        self._try_merge_player_cells()

        # --- Collisions ---
        food_mass_gained = self._eat_food()
        bot_mass_gained, eaten_bot_count = self._eat_bots()
        died = self._check_eaten_by_bot()

        # --- Respawn food ---
        spawned = max(0, self.num_food - len(self.food))
        if spawned > 0:
            self._spawn_food(spawned)

        # --- Reward: log mass growth ---
        cur_mass = self._total_player_mass()
        cur_log = math.log(max(cur_mass, 1.0))
        prev_log = math.log(max(prev_mass, 1.0))
        growth_reward = cur_log - prev_log  # raw food/mass reward

        if died:
            # Death penalty scales with mass — dying when big hurts more
            mass_penalty = min(math.log(max(cur_mass, 1.0) + 1) / 2.0, 3.0)
            reward = -5.0 - mass_penalty
        else:
            reward = 0.0

        # Small survival bonus (kept tiny — growth should dominate)
        reward += 0.0005

        # --- Bonus: eating a bot (punch up = grow fast) ---
        if eaten_bot_count > 0 and not died:
            reward += 0.8 * eaten_bot_count

        # ── Threat / escape / hunt reward shaping ─────────────────────────────
        # Rebalanced: stronger growth/hunt, weaker escape so bot farms instead of camping.
        if self.player_cells:
            cx = sum(pc.x for pc in self.player_cells) / len(self.player_cells)
            cy = sum(pc.y for pc in self.player_cells) / len(self.player_cells)

            escape_delta   = 0.0
            hunt_delta     = 0.0
            danger_penalty = 0.0
            danger_level   = 0.0  # 0=safe, 1=imminent death — suppresses food reward
            food_approach  = 0.0

            for bot in self.bots:
                if bot.mass <= 0:
                    continue
                bot_id = id(bot)
                cur_dist  = math.hypot(bot.x - cx, bot.y - cy)
                prev_dist = self._prev_bot_dists.get(bot_id, cur_dist)
                self._prev_bot_dists[bot_id] = cur_dist
                mass_ratio = bot.mass / max(cur_mass, 1.0)

                if mass_ratio > 1.25:
                    # ── THREAT: this bot can eat us ──────────────────────────
                    eat_range  = mass_to_radius(bot.mass) + mass_to_radius(cur_mass)
                    danger_zone = max(eat_range * 3.5, 120)  # tighter than before

                    # Danger level: only ramps when truly close
                    if cur_dist < danger_zone:
                        closeness   = 1.0 - cur_dist / danger_zone
                        size_factor = min(mass_ratio / 2.0, 5.0)
                        danger_level = max(danger_level, closeness * min(mass_ratio / 3.0, 1.0))
                        danger_penalty += 0.18 * (closeness ** 2) * size_factor

                    # Escape: weaker so it doesn't dominate farming
                    dist_delta = cur_dist - prev_dist
                    weight = min(mass_ratio / 2.0, 3.0) * max(0, 1.0 - cur_dist / 450.0)
                    escape_delta += 0.025 * float(np.clip(dist_delta / 60.0, -1, 1)) * weight

                elif cur_mass > bot.mass * 1.25 and not died:
                    # ── PREY: chase edible bots harder ───────────────────────
                    if cur_dist < 550:
                        approach = prev_dist - cur_dist
                        hunt_delta += 0.04 * float(np.clip(approach / 60.0, -0.5, 1.0))

            # Dense food pathing: reward closing on nearest pellet
            if not died and len(self.food) > 0:
                diffs = self.food[:, :2] - np.array([cx, cy])
                dists = np.hypot(diffs[:, 0], diffs[:, 1])
                nearest = float(dists.min())
                prev_food = self._prev_bot_dists.get("_food", nearest)
                self._prev_bot_dists["_food"] = nearest
                food_approach = 0.02 * float(np.clip((prev_food - nearest) / 40.0, -0.5, 1.0))

            if not died:
                # Growth amplified; food only soft-suppressed in real danger
                # Safe: 1.5× growth.  Imminent death: still 0.4× (was 0.05×)
                food_scale = 1.5 * (1.0 - 0.60 * danger_level)
                reward += growth_reward * food_scale
                reward += food_approach

                reward += float(np.clip(escape_delta,   -0.25, 0.25))
                reward += float(np.clip(hunt_delta,     -0.15, 0.4))
                reward -= float(np.clip(danger_penalty,  0.0, 1.8))
        else:
            reward += growth_reward

        # ── Wall / corner penalty ─────────────────────────────────────────────
        # Escape shaping pushes the bot toward map edges (fewer threats there),
        # which teaches "hug the wall until eaten". Penalise being near borders.
        if not died and self.player_cells:
            cx = sum(pc.x for pc in self.player_cells) / len(self.player_cells)
            cy = sum(pc.y for pc in self.player_cells) / len(self.player_cells)
            wall_margin = 250.0
            dist_left   = cx
            dist_right  = self.map_size - cx
            dist_top    = cy
            dist_bottom = self.map_size - cy
            min_wall = min(dist_left, dist_right, dist_top, dist_bottom)
            if min_wall < wall_margin:
                # 0 at margin edge → 1 at the wall; squared so corners hurt more
                closeness = 1.0 - min_wall / wall_margin
                reward -= 0.04 * (closeness ** 2)
                # Extra penalty if stuck in a corner (two walls close)
                near_walls = sum(1 for d in (dist_left, dist_right, dist_top, dist_bottom)
                                 if d < wall_margin)
                if near_walls >= 2:
                    reward -= 0.06 * closeness

        # ── Momentum reward: penalise sudden direction reversals ──────────────
        # Circles happen because the policy flips between two equidistant pellets.
        # A small penalty for near-180° reversals encourages committed trajectories.
        if not died and action < N_DIR and self._prev_action >= 0 and self._prev_action < N_DIR:
            prev_dx, prev_dy = DIR_VECTORS[self._prev_action]
            cur_dx,  cur_dy  = DIR_VECTORS[action]
            dot = prev_dx * cur_dx + prev_dy * cur_dy  # -1 (reversal) → +1 (same dir)
            if dot < -0.5:  # near-reversal (135°–180° turn)
                reward -= 0.003
        self._prev_action = action

        terminated = died
        truncated = self.step_count >= self.max_steps

        self._prev_log_mass = cur_log

        info = {
            "mass": cur_mass,
            "food_mass": food_mass_gained,
            "bots_eaten": eaten_bot_count,
            "step": self.step_count,
        }
        return self._get_obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Observation construction
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        idx = 0

        total_mass = self._total_player_mass()
        cx, cy = self._player_centroid()

        # Own mass (log-normalized)
        total_mass = max(total_mass, 1e-6)
        obs[idx] = float(np.clip(math.log(total_mass + 1) / math.log(5001), 0, 1))
        idx += 1

        # Border distances (normalized)
        obs[idx] = float(np.clip(cy / self.view_range, 0, 1))             # top
        obs[idx + 1] = float(np.clip((self.map_size - cx) / self.view_range, 0, 1))  # right
        obs[idx + 2] = float(np.clip((self.map_size - cy) / self.view_range, 0, 1))  # bottom
        obs[idx + 3] = float(np.clip(cx / self.view_range, 0, 1))         # left
        idx += 4

        vr = self.view_range

        # Nearest food
        if len(self.food) > 0:
            diffs = self.food[:, :2] - [cx, cy]
            dists = np.hypot(diffs[:, 0], diffs[:, 1])
            in_view = dists < vr
            if in_view.any():
                visible_food = self.food[in_view]
                visible_dists = dists[in_view]
                k = min(N_FOOD_OBS, len(visible_dists))
                sorted_idx = np.argpartition(visible_dists, k - 1)[:k] if k > 0 else []
                sorted_idx = sorted_idx[np.argsort(visible_dists[sorted_idx])]
                for i in sorted_idx:
                    obs[idx] = float(np.clip(diffs[in_view][i, 0] / vr, -1, 1))
                    obs[idx + 1] = float(np.clip(diffs[in_view][i, 1] / vr, -1, 1))
                    obs[idx + 2] = float(np.clip(visible_food[i, 2] / total_mass, 0, 1))
                    idx += 3
                    k -= 1
                    if k == 0:
                        break
        idx = 5 + N_FOOD_OBS * 3  # skip unused food slots

        # Bot info: threats and targets
        threats = []
        targets = []
        for bot in self.bots:
            dist = math.hypot(bot.x - cx, bot.y - cy)
            if dist > vr:
                continue
            ratio = bot.mass / total_mass
            entry = (dist, bot.x - cx, bot.y - cy, ratio)
            if bot.mass > total_mass * 1.1:
                threats.append(entry)
            elif total_mass > bot.mass * 1.1:
                targets.append(entry)

        threats.sort(key=lambda e: e[0])
        targets.sort(key=lambda e: e[0])

        idx_threat = 5 + N_FOOD_OBS * 3
        for i, (_, dx, dy, ratio) in enumerate(threats[:N_THREAT_OBS]):
            obs[idx_threat + i * 3] = float(np.clip(dx / vr, -1, 1))
            obs[idx_threat + i * 3 + 1] = float(np.clip(dy / vr, -1, 1))
            obs[idx_threat + i * 3 + 2] = float(np.clip(ratio / 10.0, 0, 1))

        idx_target = idx_threat + N_THREAT_OBS * 3
        for i, (_, dx, dy, ratio) in enumerate(targets[:N_TARGET_OBS]):
            obs[idx_target + i * 3] = float(np.clip(dx / vr, -1, 1))
            obs[idx_target + i * 3 + 1] = float(np.clip(dy / vr, -1, 1))
            obs[idx_target + i * 3 + 2] = float(np.clip(ratio, 0, 1))

        return obs

    # ------------------------------------------------------------------
    # Game mechanics helpers
    # ------------------------------------------------------------------

    def _total_player_mass(self) -> float:
        return sum(pc.mass for pc in self.player_cells) if self.player_cells else 0.0

    def _player_centroid(self) -> Tuple[float, float]:
        if not self.player_cells:
            return self.map_size / 2, self.map_size / 2
        total = self._total_player_mass()
        if total <= 0:
            return self.player_cells[0].x, self.player_cells[0].y
        cx = sum(pc.x * pc.mass for pc in self.player_cells) / total
        cy = sum(pc.y * pc.mass for pc in self.player_cells) / total
        return cx, cy

    def _spawn_food(self, n: int):
        new_food = np.column_stack([
            self.np_random.uniform(10, self.map_size - 10, n),
            self.np_random.uniform(10, self.map_size - 10, n),
            np.ones(n),
        ])
        if len(self.food) == 0:
            self.food = new_food
        else:
            self.food = np.vstack([self.food, new_food])

    def _eat_food(self) -> float:
        if len(self.food) == 0:
            return 0.0
        total_gained = 0.0
        keep_mask = np.ones(len(self.food), dtype=bool)
        for pc in self.player_cells:
            dists = np.hypot(self.food[:, 0] - pc.x, self.food[:, 1] - pc.y)
            eaten = keep_mask & (dists < pc.r * 0.8)
            if eaten.any():
                gained = float(self.food[eaten, 2].sum())
                pc.mass += gained
                total_gained += gained
                keep_mask &= ~eaten
        self.food = self.food[keep_mask]
        return total_gained

    def _eat_bots(self) -> Tuple[float, int]:
        total_mass_gained = 0.0
        eaten_count = 0
        bots_to_remove = []
        for bi, bot in enumerate(self.bots):
            for pc in self.player_cells:
                dist = math.hypot(pc.x - bot.x, pc.y - bot.y)
                if dist < pc.r * 0.75 and pc.mass > bot.mass * 1.1:
                    pc.mass += bot.mass
                    total_mass_gained += bot.mass
                    bots_to_remove.append(bi)
                    eaten_count += 1
                    break
        for bi in reversed(sorted(set(bots_to_remove))):
            # Respawn bot elsewhere
            self.bots[bi].x = float(self.np_random.uniform(50, self.map_size - 50))
            self.bots[bi].y = float(self.np_random.uniform(50, self.map_size - 50))
            self.bots[bi].mass = float(self.np_random.uniform(5, 40))
        return total_mass_gained, eaten_count

    def _check_eaten_by_bot(self) -> bool:
        """Returns True if any player cell is consumed by a larger bot."""
        for bot in self.bots:
            for pc in self.player_cells:
                dist = math.hypot(pc.x - bot.x, pc.y - bot.y)
                if dist < bot.r * 0.75 and bot.mass > pc.mass * 1.1:
                    # Eaten! Remove that player cell
                    self.player_cells.remove(pc)
                    if len(self.player_cells) == 0:
                        return True
                    break
        return False

    def _do_split(self):
        """Split each player cell that has mass >= 36."""
        new_cells = []
        for pc in self.player_cells:
            if pc.mass >= 36 and len(self.player_cells) + len(new_cells) < 16:
                half = pc.mass / 2.0
                pc.mass = half
                pc.merge_timer = 30
                # New cell launches in direction of movement
                angle = self.np_random.uniform(0, 2 * math.pi)
                speed_launch = cell_speed(half) * 2
                nc = PlayerCell(
                    pc.x + math.cos(angle) * pc.r,
                    pc.y + math.sin(angle) * pc.r,
                    half,
                )
                nc.vx = math.cos(angle) * speed_launch
                nc.vy = math.sin(angle) * speed_launch
                nc.merge_timer = 30
                new_cells.append(nc)
        self.player_cells.extend(new_cells)

    def _do_eject(self):
        """Eject a small mass pellet from each player cell (costs ~16 mass)."""
        for pc in self.player_cells:
            if pc.mass > 50:
                ejected_mass = 16.0
                pc.mass -= ejected_mass
                angle = self.np_random.uniform(0, 2 * math.pi)
                ex = np.clip(pc.x + math.cos(angle) * pc.r * 1.5, 0, self.map_size)
                ey = np.clip(pc.y + math.sin(angle) * pc.r * 1.5, 0, self.map_size)
                pellet = np.array([[ex, ey, ejected_mass]])
                self.food = np.vstack([self.food, pellet]) if len(self.food) > 0 else pellet

    def _try_merge_player_cells(self):
        """Merge player cells that overlap and have merge_timer == 0."""
        if len(self.player_cells) <= 1:
            return
        merged = True
        while merged and len(self.player_cells) > 1:
            merged = False
            for i in range(len(self.player_cells)):
                for j in range(i + 1, len(self.player_cells)):
                    if i >= len(self.player_cells) or j >= len(self.player_cells):
                        break
                    a, b = self.player_cells[i], self.player_cells[j]
                    if a.merge_timer > 0 or b.merge_timer > 0:
                        continue
                    dist = math.hypot(a.x - b.x, a.y - b.y)
                    if dist < (a.r + b.r) * 0.5:
                        a.mass += b.mass
                        a.x = (a.x * a.mass + b.x * b.mass) / (a.mass + b.mass + 1e-9)
                        a.y = (a.y * a.mass + b.y * b.mass) / (a.mass + b.mass + 1e-9)
                        self.player_cells.pop(j)
                        merged = True
                        break
                if merged:
                    break

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self):
        if self.render_mode not in ("rgb_array", "human"):
            return None
        try:
            import pygame
        except ImportError:
            return None

        W, H = 800, 600
        scale = min(W, H) / (self.view_range * 2)
        cx, cy = self._player_centroid()
        offset_x = W / 2 - cx * scale
        offset_y = H / 2 - cy * scale

        if not hasattr(self, "_pygame_initialized"):
            pygame.init()
            if self.render_mode == "human":
                self._screen = pygame.display.set_mode((W, H))
                pygame.display.set_caption("Agar.io RL")
            self._pygame_initialized = True

        surface = pygame.Surface((W, H))
        surface.fill((20, 20, 30))

        def world_to_screen(wx, wy):
            return int(wx * scale + offset_x), int(wy * scale + offset_y)

        # Draw food
        for f in self.food:
            sx, sy = world_to_screen(f[0], f[1])
            if 0 <= sx < W and 0 <= sy < H:
                r = max(2, int(mass_to_radius(f[2]) * scale))
                pygame.draw.circle(surface, (80, 220, 80), (sx, sy), r)

        # Draw bots
        for bot in self.bots:
            sx, sy = world_to_screen(bot.x, bot.y)
            br = max(3, int(bot.r * scale))
            color = (220, 80, 80) if bot.mass > self._total_player_mass() * 1.1 else (220, 180, 80)
            pygame.draw.circle(surface, color, (sx, sy), br)

        # Draw player cells
        for pc in self.player_cells:
            sx, sy = world_to_screen(pc.x, pc.y)
            pr = max(4, int(pc.r * scale))
            pygame.draw.circle(surface, (80, 140, 220), (sx, sy), pr)
            pygame.draw.circle(surface, (200, 220, 255), (sx, sy), pr, 2)

        if self.render_mode == "human":
            self._screen.blit(surface, (0, 0))
            pygame.display.flip()

        return pygame.surfarray.array3d(surface).transpose(1, 0, 2)
