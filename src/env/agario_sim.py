"""
Agar.io Simulation Environment

A faithful gymnasium-compatible simulation of Agar.io core mechanics:
- Eat food pellets to grow
- Eat smaller cells to grow faster
- Avoid cells larger than you (they eat you)
- Blobs never stop; bigger ones are slower, and actions only change the heading
- Split and eject mass actions
- Viruses that burst big cells
- A final boss appears once the player has eaten most of the starting bots
- Bots follow the same rules as the player: they grow, split and eat each other

Physics constants marked [rec] were measured from a recording of the real game.

State: feature vector of [own_mass, border_dists, nearest_food, nearest_threats, nearest_targets, nearest_viruses, recent heading,
        pellets per direction, camera zoom]. It covers what a player sees on screen.
Actions: 16 directions + split + eject mass = 18 discrete actions
"""

import math
import os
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
N_VIRUS_OBS = 5       # nearest viruses


def mass_to_radius(mass: float) -> float:
    """Real agar.io: r = 10 * sqrt(mass)"""
    return 10.0 * math.sqrt(max(mass, 0.01))


def radius_to_mass(r: float) -> float:
    return (r / 10.0) ** 2


# Time: physics runs at PHYSICS_HZ in fixed ticks, and one env.step() is one
# decision that stays in force for TICKS_PER_DECISION ticks.
PHYSICS_HZ = 60
TICKS_PER_DECISION = 5    # 12 decisions per second, close to the real-game agent
# Plays the whole game k times faster: each decision covers k times more game time, so
# training sees more game for the same computing. Set with AGAR_SPEED=1.5 python train.py
GAME_SPEED = float(os.environ.get("AGAR_SPEED", 1.0))
TICK_DT = GAME_SPEED / PHYSICS_HZ

# Launch (split pieces and ejected mass): extra velocity that decays exponentially
LAUNCH_SPEED = 2190.0     # units/s [rec]
LAUNCH_TAU = 0.36         # decay time in seconds [rec]
LAUNCH_FREE_TIME = 0.4    # seconds a new piece may overlap its siblings

MIN_SPLIT_MASS = 36.0
MAX_CELLS = 16
MIN_EJECT_MASS = 50.0
EJECT_COST = 16.0
EJECT_MASS = 13.0         # ejected blob has radius ~37 [rec]
EAT_RATIO = 1.1           # must be this much heavier to eat another cell

VIRUS_MASS = 100.0        # radius ~100 plus spikes [rec]
VIRUS_BURST_RATIO = 1.33  # cells this much heavier than a virus burst on it
BURST_SPEED = 900.0

# Measured densities, per million square units [rec]
FOOD_DENSITY = 20.0
VIRUS_DENSITY = 0.35

# Opponent total mass by population quantile, from score vs. leaderboard rank [rec].
# Above mass 343 only the largest visible player (~2400) is known.
_POP_Q = [0.0, 0.08, 0.15, 0.22, 0.32, 0.40, 0.56, 0.64, 1.0]
_POP_LOG_MASS = np.log([10, 64, 105, 134, 148, 185, 208, 343, 2400])


def cell_speed(mass: float) -> float:
    """Units per second; bigger cells are slower [rec]."""
    return 745.0 * max(mass, 1.0) ** -0.2195


def merge_delay(mass: float) -> float:
    """Seconds before a split cell may re-merge [rec: ~30.3 s at mass 33]."""
    return 30.0 + 0.02 * mass


def camera_zoom(cells) -> float:
    """Real-game camera zoom: 1.0 shows 1920x1080 units [rec]."""
    return min(1.0, 64.0 / max(sum(c.r for c in cells), 1.0)) ** 0.4


def view_half_size(zoom: float) -> Tuple[float, float]:
    """Half the width and height of what a 1920x1080 player sees, in world units."""
    return 960.0 / zoom, 540.0 / zoom


OLD_VIEW_RANGE = 800.0  # sight radius of models trained before sight followed the screen


def sight_for(agent) -> Optional[float]:
    """The view_range a loaded model was trained with (None = what a player sees)."""
    return None if getattr(agent, "trained_inputs", OBS_DIM) >= OBS_DIM else OLD_VIEW_RANGE


def sample_population_mass(rng: np.random.Generator) -> float:
    return float(np.exp(np.interp(rng.uniform(), _POP_Q, _POP_LOG_MASS)))


OBS_DIM = (
    1               # own normalized mass
    + 4             # border distances
    + N_FOOD_OBS * 3     # food: [dx, dy, mass_ratio]
    + N_THREAT_OBS * 3   # cells that can eat our smallest piece: [dx, dy, its mass / that piece / 10]
    + N_TARGET_OBS * 3   # cells our biggest piece can eat: [dx, dy, its mass / that piece]
    + N_VIRUS_OBS * 3    # viruses: [dx, dy, our biggest cell / virus mass]
    + 4             # latest heading [dx, dy], average recent heading [dx, dy]
    + N_DIR         # pellets on screen in each of the 16 directions, / 15
    + 1             # camera zoom: smaller means it sees further
)


class Cell:
    """One circle. Moves along its heading, plus any decaying launch velocity."""

    _next_uid = 0

    def __init__(self, x: float, y: float, mass: float, heading=(1.0, 0.0)):
        self.x = float(x)
        self.y = float(y)
        self.mass = float(mass)
        self.hx, self.hy = heading
        self.bx = self.by = 0.0      # launch velocity
        self.launch_timer = 0.0      # seconds left in which it may overlap siblings
        self.merge_timer = 0.0       # seconds before it can re-merge
        self.uid = Cell._next_uid
        Cell._next_uid += 1

    @property
    def r(self):
        return 10.0 * math.sqrt(self.mass)

    def launch(self, dx: float, dy: float, speed: float = LAUNCH_SPEED):
        self.bx, self.by = dx * speed, dy * speed
        self.launch_timer = LAUNCH_FREE_TIME

    def clamp(self, map_size: float):
        """Cells press into walls up to half their radius and slide along them [rec]."""
        lim = min(self.r * 0.5, map_size / 2)
        self.x = min(max(self.x, lim), map_size - lim)
        self.y = min(max(self.y, lim), map_size - lim)

    def advance(self, dt: float, map_size: float, speed: Optional[float] = None):
        v = cell_speed(self.mass) if speed is None else speed
        self.x += self.hx * v * dt
        self.y += self.hy * v * dt
        if self.bx or self.by:
            # Exact integral of the decaying launch, so distance doesn't depend on dt
            decay = math.exp(-dt / LAUNCH_TAU)
            slide = LAUNCH_TAU * (1.0 - decay)
            self.x += self.bx * slide
            self.y += self.by * slide
            self.bx *= decay
            self.by *= decay
            if abs(self.bx) + abs(self.by) < 1.0:
                self.bx = self.by = 0.0
        if self.launch_timer > 0:
            self.launch_timer = max(0.0, self.launch_timer - dt)
        if self.merge_timer > 0:
            self.merge_timer = max(0.0, self.merge_timer - dt)
        self.clamp(map_size)


#== DIRECTION REWARD. The 16 zones (22.5 degrees each) around the current heading, 8 per
#== side, from straight ahead to straight back. Each past heading falls into one zone, and
#== the reward is the average over the last TURN_WINDOW decisions. Holding a course earns
#== the top value. Turning half a circle or more within the window averages below zero.
#== A turn landing exactly on a zone border counts as the zone further back.
TURN_WINDOW = round(100 / GAME_SPEED)  #== DIRECTION: decisions looked back (8 s of game time)
TURN_ZONES = np.array([ 
    0.004, 0.004,      #== DIRECTION: front inner (0-45 degrees off), top reward
    0.0, 0.0,          #== DIRECTION: front outer (45-90), nothing
    -0.001, -0.001,    #== DIRECTION: back outer (90-135), slight penalty
    -0.004, -0.004,    #== DIRECTION: back inner (135-180), full penalty
])


class Trail:
    """The last TURN_WINDOW headings actually travelled, as unit vectors."""

    def __init__(self):
        self.past = np.zeros((0, 2))

    def add(self, dx: float, dy: float) -> float:
        """Record a new heading and return its direction reward."""
        norm = math.hypot(dx, dy)
        if norm < 1e-6:
            return 0.0
        new = np.array([dx / norm, dy / norm])
        score = 0.0
        if len(self.past):
            off = np.degrees(np.arccos(np.clip(self.past @ new, -1.0, 1.0)))
            zone = np.minimum((off + 1e-3) // 22.5, 7).astype(int)
            score = float(TURN_ZONES[zone].mean())
        self.past = np.vstack([self.past, new])[-TURN_WINDOW:]
        return score

    def obs(self) -> np.ndarray:
        """What the policy sees of it. The average is short when it has been circling."""
        if not len(self.past):
            return np.zeros(4)
        return np.concatenate([self.past[-1], self.past.mean(axis=0)])


class Swarm:
    """All cells of one player or bot, steered by a single aim direction."""

    def __init__(self, x: float, y: float, mass: float, rng: np.random.Generator):
        self.rng = rng
        self.respawn(x, y, mass)

    def respawn(self, x: float, y: float, mass: float):
        a = self.rng.uniform(0, 2 * math.pi)
        self.aim = (math.cos(a), math.sin(a))
        self.cells: List[Cell] = [Cell(x, y, mass, self.aim)]
        self.trail = Trail()

    @property
    def mass(self) -> float:
        return sum(c.mass for c in self.cells)

    def centroid(self) -> Tuple[float, float]:
        total = max(self.mass, 1e-9)
        return (sum(c.x * c.mass for c in self.cells) / total,
                sum(c.y * c.mass for c in self.cells) / total)

    def set_aim(self, dx: float, dy: float):
        """Turn towards (dx, dy). Its length is ignored: it never affects speed."""
        norm = math.hypot(dx, dy)
        if norm > 1e-6:
            self.aim = (dx / norm, dy / norm)

    def act(self, action: int) -> List[Cell]:
        """Apply a discrete action; returns any ejected blobs."""
        if action < N_DIR:
            self.set_aim(*DIR_VECTORS[action])
        elif action == ACTION_SPLIT:
            self.split()
        elif action == ACTION_EJECT:
            return self.eject()
        return []

    def split(self):
        """Halve every big enough cell and launch the new half along its heading."""
        for c in list(self.cells):
            if c.mass < MIN_SPLIT_MASS or len(self.cells) >= MAX_CELLS:
                continue
            c.mass /= 2.0
            piece = Cell(c.x, c.y, c.mass, (c.hx, c.hy))
            piece.launch(c.hx, c.hy)
            c.launch_timer = LAUNCH_FREE_TIME
            c.merge_timer = piece.merge_timer = merge_delay(c.mass)
            self.cells.append(piece)

    def eject(self) -> List[Cell]:
        """Shoot a small blob out of every big enough cell along its heading."""
        out = []
        for c in self.cells:
            if c.mass > MIN_EJECT_MASS:
                c.mass -= EJECT_COST
                gap = c.r + mass_to_radius(EJECT_MASS)
                blob = Cell(c.x + c.hx * gap, c.y + c.hy * gap, EJECT_MASS, (c.hx, c.hy))
                blob.launch(c.hx, c.hy)
                out.append(blob)
        return out

    def burst(self, cell: Cell):
        """Cell ate a virus: shatter it into pieces flying in all directions."""
        cell.mass += VIRUS_MASS
        n = min(MAX_CELLS - len(self.cells) + 1, int(cell.mass // 20))
        if n < 2:
            return
        cell.mass /= n
        cell.merge_timer = merge_delay(cell.mass)
        cell.launch_timer = LAUNCH_FREE_TIME
        start = self.rng.uniform(0, 2 * math.pi)
        for i in range(n - 1):
            a = start + 2 * math.pi * i / (n - 1)
            d = (math.cos(a), math.sin(a))
            piece = Cell(cell.x, cell.y, cell.mass, (cell.hx, cell.hy))
            piece.launch(*d, BURST_SPEED)
            piece.merge_timer = cell.merge_timer
            self.cells.append(piece)

    def positions(self) -> Dict[int, Tuple[float, float]]:
        return {c.uid: (c.x, c.y) for c in self.cells}

    def record_heading(self, before: Dict[int, Tuple[float, float]]) -> float:
        """Add the decision's real movement to the trail; returns its direction reward.

        Uses cells present before and after, so eating or losing one is not a turn.
        """
        moved = [(c.x - before[c.uid][0], c.y - before[c.uid][1])
                 for c in self.cells if c.uid in before]
        if not moved:
            return 0.0
        dx, dy = np.mean(moved, axis=0)
        free = cell_speed(self.mass) * TICK_DT * TICKS_PER_DECISION
        if math.hypot(dx, dy) < 0.25 * free:  # pushing against a wall: not going anywhere
            return 0.0
        return self.trail.add(dx, dy)

    def advance(self, dt: float, map_size: float):
        self._steer()
        for c in self.cells:
            c.advance(dt, map_size)
        if len(self.cells) > 1:
            self._separate(map_size)
            self._merge()

    def _steer(self):
        """Every cell heads for one shared cursor, so pieces drift back together."""
        ax, ay = self.aim
        if len(self.cells) == 1:
            self.cells[0].hx, self.cells[0].hy = ax, ay
            return
        # Same cursor distance as the real-game agent: 60% of half the screen height
        reach = 0.6 * 540.0 / camera_zoom(self.cells)
        n = len(self.cells)
        tx = sum(c.x for c in self.cells) / n + ax * reach
        ty = sum(c.y for c in self.cells) / n + ay * reach
        for c in self.cells:
            dx, dy = tx - c.x, ty - c.y
            d = math.hypot(dx, dy)
            # Already at the cursor: keep going rather than jittering around it
            c.hx, c.hy = (dx / d, dy / d) if d > c.r else (ax, ay)

    def _separate(self, map_size: float):
        """Pieces that can't merge yet push each other apart instead of overlapping."""
        cells = [(c, c.r) for c in self.cells if c.launch_timer <= 0]
        for i, (a, ar) in enumerate(cells):
            for b, br in cells[i + 1:]:
                dx, dy = b.x - a.x, b.y - a.y
                d = math.hypot(dx, dy)
                overlap = ar + br - d
                if a.merge_timer <= 0 and b.merge_timer <= 0:
                    continue
                if overlap <= 0:
                    continue
                ux, uy = (dx / d, dy / d) if d > 1e-6 else (1.0, 0.0)
                wa = b.mass / (a.mass + b.mass)  # the lighter cell moves more
                a.x -= ux * overlap * wa
                a.y -= uy * overlap * wa
                b.x += ux * overlap * (1 - wa)
                b.y += uy * overlap * (1 - wa)
                a.clamp(map_size)
                b.clamp(map_size)

    def _merge(self):
        """Combine overlapping cells whose merge delay has passed."""
        if sum(c.merge_timer <= 0 for c in self.cells) < 2:
            return
        self.cells.sort(key=lambda c: -c.mass)
        i = 0
        while i < len(self.cells):
            a = self.cells[i]
            for b in self.cells[i + 1:]:
                if a.merge_timer > 0 or b.merge_timer > 0:
                    continue
                if math.hypot(a.x - b.x, a.y - b.y) < (a.r + b.r) * 0.5:
                    total = a.mass + b.mass
                    a.x = (a.x * a.mass + b.x * b.mass) / total
                    a.y = (a.y * a.mass + b.y * b.mass) / total
                    a.mass = total
                    self.cells.remove(b)
            i += 1


def build_obs(me: Swarm, others: List[Cell], food: np.ndarray, viruses: np.ndarray,
              map_size: float, view_range: Optional[float] = None) -> np.ndarray:
    """Observation vector from one swarm's point of view (player or policy bot).

    It sees what a player would: a 16:9 screen that widens as it grows, including
    opponents that only poke into it. Positions are divided by half the screen width.
    A number for view_range gives the old sight instead: a circle of that radius.
    """
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    total = max(me.mass, 1e-6)
    cx, cy = me.centroid()

    obs[0] = math.log(total + 1) / math.log(5001)
    zoom = camera_zoom(me.cells)
    vr, half_h = view_half_size(zoom) if view_range is None else (view_range, view_range)
    walls = np.array([cy, map_size - cx, map_size - cy, cx])
    obs[1:5] = walls / vr
    if view_range is None:  # top and bottom walls leave the screen sooner
        obs[1:5][walls > [half_h, vr, half_h, vr]] = 1.0
    idx = 5

    def visible(dx, dy, r):
        if view_range is not None:
            return np.hypot(dx, dy) <= vr
        return (np.abs(dx) - r <= vr) & (np.abs(dy) - r <= half_h)

    def fill(start, n, x, y, third, r=0.0):
        """Write the n nearest visible entities as [dx, dy, third] triples."""
        dx, dy = x - cx, y - cy
        dist = np.hypot(dx, dy)
        near = np.flatnonzero(visible(dx, dy, r))
        near = near[np.argsort(dist[near], kind="stable")[:n]]
        rows = np.column_stack([dx[near] / vr, dy[near] / vr, third[near]])
        obs[start:start + rows.size] = rows.ravel()

    if len(food):
        fill(idx, N_FOOD_OBS, food[:, 0], food[:, 1], food[:, 2] / total)
    idx += N_FOOD_OBS * 3

    if others:
        x, y, m = np.array([(c.x, c.y, c.mass) for c in others]).T
        # Cells eat cells, so after a split what counts is each piece, not the total. The same
        # cell can be both: a threat to our smallest piece and prey for our biggest one.
        sizes = [c.mass for c in me.cells] or [total]
        big, small = max(sizes), min(sizes)
        threat, target = m > small * EAT_RATIO, big > m * EAT_RATIO
        fill(idx, N_THREAT_OBS, x[threat], y[threat], m[threat] / small / 10.0,
             10.0 * np.sqrt(m[threat]))
        fill(idx + N_THREAT_OBS * 3, N_TARGET_OBS, x[target], y[target],
             m[target] / big, 10.0 * np.sqrt(m[target]))
    idx += (N_THREAT_OBS + N_TARGET_OBS) * 3

    if len(viruses):
        # Above 0.5 our biggest cell is heavy enough to burst on it, roughly
        burst = max((c.mass for c in me.cells), default=0.0) / VIRUS_MASS / 2.66
        fill(idx, N_VIRUS_OBS, viruses[:, 0], viruses[:, 1], np.full(len(viruses), burst),
             mass_to_radius(VIRUS_MASS))
    idx += N_VIRUS_OBS * 3

    obs[idx:idx + 4] = me.trail.obs()
    idx += 4

    if view_range is None:
        if len(food):  # a screen holds far more pellets than the nearest few listed above
            dx, dy = food[:, 0] - cx, food[:, 1] - cy
            seen = visible(dx, dy, 0.0)
            turn = np.arctan2(dy[seen], dx[seen]) / (2 * math.pi) * N_DIR
            sector = np.rint(turn).astype(int) % N_DIR
            obs[idx:idx + N_DIR] = np.bincount(sector, minlength=N_DIR) / 15.0
        obs[idx + N_DIR] = zoom

    return np.clip(obs, -1.0, 1.0)


#== LIVELY BOTS. Like a real server, games differ in how many opponents there are, opponents
#== come and go, and no two play quite alike. Coming and going needs a range of bots, such as
#== --num-bots 6-12: a game starts with a random number from it and never exceeds the top.
CROWD_SECS = (8.0, 25.0)    #== CROWD: time between one bot arriving or leaving and the next
BOT_FLEE = (180.0, 420.0)   #== BOT STYLE: runs from bigger cells this close (units)
BOT_CHASE = (300.0, 700.0)  #== BOT STYLE: goes after smaller cells this close
BOT_SPLIT = (0.05, 0.45)    #== BOT STYLE: chance per thought of a split attack that can reach
BOT_PACE = (0.7, 1.8)       #== BOT STYLE: thinking time, 1 = once every 0.25 to 0.75 s


def parse_bots(text: str):
    """"10" -> 10, "6-12" -> (6, 12)."""
    parts = [int(p) for p in str(text).split("-")]
    if len(parts) == 1:
        return parts[0]
    if len(parts) != 2 or not 0 < parts[0] <= parts[1]:
        raise ValueError(f"expected a number or a range such as 6-12, not {text!r}")
    return tuple(parts)


class HeuristicBot(Swarm):
    """Scripted opponent: flee bigger cells, hunt smaller ones, otherwise eat pellets.
    Each life gets its own style, from timid to aggressive."""

    def __init__(self, x: float, y: float, mass: float, rng: np.random.Generator):
        super().__init__(x, y, mass, rng)
        self._timer = 0  # decisions until it thinks again

    def respawn(self, x: float, y: float, mass: float):
        super().respawn(x, y, mass)
        self.flee_range, self.chase_range, self.split_chance, self.pace = (
            self.rng.uniform(*span) for span in (BOT_FLEE, BOT_CHASE, BOT_SPLIT, BOT_PACE))

    def decide(self, env: "AgarIOEnv") -> int:
        self._timer -= 1
        if self._timer > 0 or not self.cells:
            return -1
        self._timer = max(1, round(int(self.rng.integers(3, 10)) * self.pace / GAME_SPEED))
        big = max(self.cells, key=lambda c: c.mass)
        small = min(self.cells, key=lambda c: c.mass)

        flee = chase = None  # (gap, dx, dy, mass)
        for c in env.cells_except(self):
            dx, dy = c.x - big.x, c.y - big.y
            d = math.hypot(dx, dy)
            if c.mass > small.mass * EAT_RATIO:
                d_small = math.hypot(c.x - small.x, c.y - small.y)
                gap = d_small - c.r
                if gap < self.flee_range and (flee is None or gap < flee[0]):
                    flee = (gap, c.x - small.x, c.y - small.y, c.mass)
            if big.mass > c.mass * 1.25:
                gap = d - big.r
                if gap < self.chase_range and (chase is None or gap < chase[0]):
                    chase = (gap, dx, dy, c.mass)

        if flee is not None:
            self.set_aim(-flee[1], -flee[2])
            return -1

        # Too big to touch a virus safely: steer away from close ones
        if big.mass > VIRUS_MASS * VIRUS_BURST_RATIO and len(env.viruses):
            vx, vy = env.viruses[:, 0] - big.x, env.viruses[:, 1] - big.y
            vd = np.hypot(vx, vy)
            k = int(np.argmin(vd))
            if vd[k] < big.r + 80:
                self.set_aim(-vx[k], -vy[k])
                return -1

        if chase is not None:
            gap, dx, dy, mass = chase
            self.set_aim(dx, dy)
            # Split attack when half of us still eats it and the launch can reach
            if (len(self.cells) <= 2 and big.mass / 2 > mass * 1.25 and mass > big.mass / 20
                    and 100 < gap and self.rng.uniform() < self.split_chance):
                big.hx, big.hy = self.aim
                return ACTION_SPLIT
            return -1

        if len(env.food):
            fx, fy = env.food[:, 0] - big.x, env.food[:, 1] - big.y
            k = int(np.argmin(fx * fx + fy * fy))
            self.set_aim(fx[k], fy[k])
        return -1


class PolicyBot(Swarm):
    """Self-play opponent: a trained PPO agent playing by the same rules as the player."""

    def __init__(self, x: float, y: float, mass: float, rng: np.random.Generator, agent,
                 infer_every: int = 3):
        super().__init__(x, y, mass, rng)
        self._agent = agent
        self._infer_every = infer_every  # only run NN every N steps (saves 3x compute)
        self._step_count = int(rng.integers(infer_every))

    def decide(self, env: "AgarIOEnv") -> int:
        self._step_count += 1
        if self._step_count % self._infer_every or not self.cells:
            return -1
        obs = build_obs(self, env.cells_except(self), env.food, env.viruses,
                        env.map_size, sight_for(self._agent))
        return int(self._agent.act_greedy(obs[None])[0])


#== FINAL BOSS. Appears once the player has eaten enough of the bots that started the game.
#== Only the player can eat it or be eaten by it, and beating it wins (and ends) the game.
#== Its mass is a share of what the player would reach by eating only the bots it needs, taking
#== the smallest ones (10 + those bots + BOSS_PELLETS), or BOSS_MIN_RATIO times the player if that
#== is more. So it outweighs the player when it appears, and the player has to grow to eat it.
BOSS_TRIGGER = 0.4      #== BOSS: share of the starting bots to eat before it appears, to the nearest bot
BOSS_SHARE = 0.86       #== BOSS: its mass, as a share of that mass
BOSS_PELLETS = 400      #== BOSS: pellet mass the player is assumed to eat
BOSS_MIN_RATIO = 1.25   #== BOSS: at least this many times the player's mass when it appears
BOSS_SPEED = 0.8        #== BOSS: speed relative to a normal cell of its mass
BOSS_NOTICE = 300.0     #== BOSS: only chases cells this close to its edge (units)
BOSS_CHASE_SECS = 3.0   #== BOSS: longest chase before it loses interest
BOSS_REST_SECS = 4.0    #== BOSS: how long it then ignores the player
BOSS_EXTRA_SECS = 120.0  #== BOSS: time added to the game when it appears
BOSS_REWARD = 40.0      #== BOSS: reward for beating it, in practice or for real (a death costs about 10)

#== BOSS PRACTICE. Each practice fight draws a random difficulty from 0 to 1. At 0 the player
#== boss is small and close, so even random play wins some and finds the reward (a beginner
#== splits within seconds, and its pieces must still outweigh the boss). At 1 it is the fight
#== a real game leads to: far apart, the other bots still around, and needing to grow first.
#== While training, train.py moves practice_skill so that about PRACTICE_WINS of the fights are won,
#== and each fight's difficulty is drawn around it. If it is None, easy fights are more common.
PRACTICE_WINS = 0.55         #== PRACTICE: share of fights the agent should win
PRACTICE_STEP = 0.03         #== PRACTICE: how fast the difficulty follows
PRACTICE_SPREAD = 0.15       #== PRACTICE: how far fights vary around it
PRACTICE_EASY_RATIO = 8.0    #== PRACTICE: player mass / boss mass at difficulty 0
PRACTICE_EASY_GAP = 100.0    #== PRACTICE: units between their edges at difficulty 0, at least
PRACTICE_SECS = 150.0        #== PRACTICE: length of a practice fight

#== SPLIT REWARD. Splitting costs a little, because pieces are weak until they merge 30 s or
#== more later. Eating an opponent soon after refunds the cost and pays a bonus on top.
SPLIT_PENALTY = 0.2         #== SPLIT: cost of each split that makes new pieces
SPLIT_HIT_BONUS = 5.0       #== SPLIT: bonus for a split that leads to a kill, in penalties, after the refund
SPLIT_HIT_SECS = 1.0        #== SPLIT: how soon after splitting the kill has to come

#== HUNT PRACTICE. Short games that start with prey in splitting range. In normal play a
#== beginner's split almost never hits anything, so it would never find the split bonus.
HUNT_SECS = 30.0            #== HUNT PRACTICE: length of the game
HUNT_PREY = 4               #== HUNT PRACTICE: how many small bots start nearby
HUNT_MASS = (80.0, 400.0)   #== HUNT PRACTICE: our mass at the start
HUNT_GAP = (50.0, 350.0)    #== HUNT PRACTICE: distance from our edge to each of them


#== REAL-GAME CONDITIONS. In a share of games the player has the two handicaps it has on the real
#== site: it can't see where the map ends, and its actions take effect a little late.
REAL_DELAY = (1, 2)         #== REAL GAME: decisions an action is late, drawn per game (1 = 83 ms). Not measured yet


class Boss(Swarm):
    """One huge cell that mostly wanders, and only lunges at food that comes close."""

    def __init__(self, x: float, y: float, mass: float, rng: np.random.Generator):
        super().__init__(x, y, mass, rng)
        self._chase = self._rest = self._turn = 0.0  # seconds

    @property
    def chasing(self) -> bool:
        return self._chase > 0

    def think(self, env: "AgarIOEnv"):
        dt = TICK_DT * TICKS_PER_DECISION
        me = self.cells[0]
        self._rest -= dt
        prey = None
        if self._rest <= 0:
            close = [(math.hypot(c.x - me.x, c.y - me.y) - me.r, c.x - me.x, c.y - me.y)
                     for c in env.player_cells if me.mass > c.mass * EAT_RATIO]
            prey = min(close, default=None)
        if prey is not None and prey[0] < BOSS_NOTICE:
            self._chase += dt
            self.set_aim(prey[1], prey[2])
            if self._chase >= BOSS_CHASE_SECS:
                self._chase, self._rest = 0.0, BOSS_REST_SECS
            return
        self._chase = 0.0
        self._turn -= dt
        if self._turn <= 0:  # stroll towards a random spot
            self._turn = self.rng.uniform(3.0, 8.0)
            x, y = self.rng.uniform(0.15, 0.85, 2) * env.map_size
            self.set_aim(x - me.x, y - me.y)

    def advance(self, dt: float, map_size: float):
        self._steer()
        for c in self.cells:
            c.advance(dt, map_size, speed=BOSS_SPEED * cell_speed(c.mass))


class AgarIOEnv(gym.Env):
    """
    Agar.io simulation gymnasium environment.

    Observation space: float32 vector of shape (OBS_DIM,), values in [-1, 1]
    Action space: Discrete(18)  — 16 headings, split, eject

    An action only changes the heading, and split/eject keep the current one.
    Each step() simulates TICKS_PER_DECISION physics ticks.
    """

    metadata = {"render_modes": ["rgb_array", "human"]}

    def __init__(
        self,
        map_size: int = 5000,
        num_food: int = 500,
        num_bots=10,                  # a number, or (low, high) for a changing crowd
        max_steps: int = 3000,
        view_range: Optional[float] = None,  # None: what a player sees; number: old circle
        render_mode: Optional[str] = None,
        self_play_agent=None,   # if set, bots use this policy (self-play); from a list, each bot draws one
        self_play_frac: float = 1.0,  # fraction of bots that use the policy
        num_viruses: Optional[int] = None,  # default: density measured in the real game
        boss: bool = True,            # final boss after a good run
        boss_practice: float = 0.0,   # share of games that start at the boss fight
        hunt_practice: float = 0.0,   # share of games that start with prey in splitting range
        real_games: float = 0.0,      # share of games with real-game conditions
    ):
        super().__init__()
        self.map_size = map_size
        self.num_food = num_food
        self.bot_range = num_bots if isinstance(num_bots, tuple) else (num_bots, num_bots)
        self.num_bots = self.bot_range[1]  # bots that start the game; drawn again in reset()
        self.max_steps = max_steps
        self.view_range = view_range
        self.render_mode = render_mode
        self.self_play_agent = self_play_agent
        self.self_play_frac = self_play_frac
        if num_viruses is None:
            num_viruses = round(VIRUS_DENSITY * map_size ** 2 / 1e6)
        self.num_viruses = num_viruses
        self.boss_enabled = boss and self.bot_range[1] > 0
        self.boss_practice = boss_practice
        self.hunt_practice = hunt_practice
        self.real_games = real_games
        self.realistic = False        # this game has real-game conditions
        self._late: List[int] = []    # actions still on their way
        self.practice_skill: Optional[float] = None  # 0 to 1, set by train.py

        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(N_ACTIONS)

        # Optional callback run after every physics tick (used for smooth rendering)
        self.on_tick = None

        # State initialized in reset()
        self.player: Optional[Swarm] = None
        self.bots: List[Swarm] = []
        self.boss: Optional[Boss] = None
        self.food: np.ndarray = np.zeros((0, 3))     # [x, y, mass]
        self.viruses: np.ndarray = np.zeros((0, 2))  # [x, y]
        self.ejected: List[Cell] = []                # still flying; becomes food on landing
        self.step_count = 0
        # Previous-step bot positions for escape/hunt reward shaping
        self._prev_bot_dists: dict = {}  # (our piece's uid, opponent cell's uid) -> distance

    @property
    def player_cells(self) -> List[Cell]:
        return self.player.cells if self.player else []

    @property
    def bot_cells(self) -> List[Cell]:
        return [c for b in self.bots for c in b.cells]

    @property
    def opponent_cells(self) -> List[Cell]:
        """Everything the player has to deal with: the bots' cells and the boss."""
        return self.bot_cells + (self.boss.cells if self.boss else [])

    def cells_except(self, me: Swarm) -> List[Cell]:
        return [c for s in [self.player, *self.bots] if s is not me for c in s.cells]

    # ------------------------------------------------------------------
    # Core gymnasium interface
    # ------------------------------------------------------------------

    def load_opponents(self, paths) -> int:
        """Swap the models that policy bots play as (train.py --opponent-refresh). Bots already
        in a game keep theirs. A file that cannot be read is skipped, so training never stops for it."""
        from src.agents.ppo import PPOAgent
        agents = []
        for path in paths:
            try:
                agent = PPOAgent(OBS_DIM, N_ACTIONS, device="cpu")
                agent.load(path)
                agents.append(agent)
            except Exception as err:
                print(f"[env] Skipping opponent {path}: {err!r}", flush=True)
        if agents:
            self.self_play_agent = agents
        return len(agents)

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        self.step_count = 0

        cx = self.map_size / 2 + self.np_random.uniform(-200, 200)
        cy = self.map_size / 2 + self.np_random.uniform(-200, 200)
        self.player = Swarm(cx, cy, 10.0, self.np_random)

        low, high = self.bot_range
        self.num_bots = low if low == high else int(self.np_random.integers(low, high + 1))
        n_policy = round(self.num_bots * self.self_play_frac) if self.self_play_agent else 0
        self.bots = []
        for i in range(self.num_bots):
            self._add_bot(policy=i < n_policy)
        self._crowd_timer = self.np_random.uniform(*CROWD_SECS)

        # --- Boss ---
        options = options or {}
        self.boss = None
        self.boss_beaten = False
        self.beaten_bots = set()  # which starting bots the player has finished off
        self.boss_needs = max(1, int(BOSS_TRIGGER * self.num_bots + 0.5))
        self.time_limit = self.max_steps
        needed = sorted(range(self.num_bots), key=lambda i: self.bots[i].mass)[:self.boss_needs]
        fed = 10.0 + sum(self.bots[i].mass for i in needed)  # the player after eating just those
        self.boss_mass = BOSS_SHARE * (fed + BOSS_PELLETS)
        self.practice = self.boss_enabled and options.get(
            "boss_practice", self.boss_practice > 0 and self.np_random.uniform() < self.boss_practice)
        if self.practice:  # as if the player had just eaten the bots it needs
            hard = fed + self.np_random.uniform(0.5, 1.5) * BOSS_PELLETS
            if self.practice_skill is None:
                level = self.np_random.uniform() ** 2  # more easy ones
            else:
                level = np.clip(self.practice_skill + self.np_random.uniform(-PRACTICE_SPREAD, PRACTICE_SPREAD), 0.0, 1.0)
            level = float(options.get("practice_level", level))
            self.player.cells[0].mass = float(options.get("player_mass", hard))
            full = max(self.boss_mass, BOSS_MIN_RATIO * self.player.cells[0].mass)  # as in a real game
            self.boss_mass = full * (hard / PRACTICE_EASY_RATIO / full) ** (1.0 - level)
            self.beaten_bots = set(needed)
            for i, bot in enumerate(self.bots):  # the rest are still around, but tiny in easy fights
                mass = 10.0 if i in self.beaten_bots else 10.0 * (bot.mass / 10.0) ** level
                bot.respawn(*self._free_spot(mass_to_radius(mass)), mass)
            self._spawn_boss(level)
            self.time_limit = round(PRACTICE_SECS / (TICK_DT * TICKS_PER_DECISION))

        self.hunting = not self.practice and options.get(
            "hunt_practice", self.hunt_practice > 0 and self.np_random.uniform() < self.hunt_practice)
        if self.hunting:
            self._start_hunt()
        self.realistic = self.real_games > 0 and bool(self.np_random.uniform() < self.real_games)
        delay = int(self.np_random.integers(REAL_DELAY[0], REAL_DELAY[1] + 1)) if self.realistic else 0
        self._late = [None] * delay
        self._open_splits = []  # steps of recent splits that have not led to a kill yet
        self.ejected = []
        self.food = np.zeros((0, 3))
        self._spawn_food(self.num_food)
        self.viruses = np.array([self._free_spot(mass_to_radius(VIRUS_MASS))
                                 for _ in range(self.num_viruses)]).reshape(-1, 2)
        self._prev_log_mass = math.log(self._total_player_mass())
        self._prev_bot_dists = {}
        return self._get_obs(), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        self.step_count += 1
        prev_mass = self._total_player_mass()

        # --- Everyone chooses an action (movement happens in the ticks below) ---
        pieces = len(self.player.cells)
        self._late.append(int(action))
        action = self._late.pop(0)  # the same action, unless actions arrive late in this game
        if action is not None:
            self.ejected += self.player.act(action)
        split = len(self.player.cells) > pieces
        for bot in self.bots:
            choice = bot.decide(self)
            if choice >= 0:
                self.ejected += bot.act(choice)

        self._change_crowd()
        if self.boss:
            self.boss.think(self)

        # --- Continuous motion and collisions ---
        food_mass_gained = 0.0
        eaten_bot_count = 0
        died = False
        steered = [self.player] + [b for b in self.bots if isinstance(b, PolicyBot)]
        before = [s.positions() for s in steered]
        for _ in range(TICKS_PER_DECISION):
            for swarm in [self.player, *self.bots, *([self.boss] if self.boss else [])]:
                swarm.advance(TICK_DT, self.map_size)
            self._advance_ejected()
            food_mass_gained += self._eat_food()
            eaten_bot_count += self._eat_cells()
            self._hit_viruses()
            died = not self.player.cells
            if self.on_tick is not None:
                self.on_tick(self)
            if died or self.boss_beaten:
                break

        if (self.boss_enabled and self.boss is None and not died and not self.boss_beaten
                and len(self.beaten_bots) >= self.boss_needs):
            self._spawn_boss()

        turn_score = [s.record_heading(b) for s, b in zip(steered, before)][0]

        # --- Respawn food ---
        spawned = max(0, self.num_food - len(self.food))
        if spawned > 0:
            self._spawn_food(spawned)

        #== REWARD SETUP: every tunable number below is marked "#==".
        #== Total = survival + cells eaten + splits + growth + food approach + escape + hunt
        #==         + direction - danger - wall - corner, or the death penalty if eaten
        # --- Reward: log mass growth ---
        cur_mass = self._total_player_mass()
        cur_log = math.log(max(cur_mass, 1.0))
        prev_log = math.log(max(prev_mass, 1.0))
        growth_reward = cur_log - prev_log  # raw food/mass reward

        if died:
            # Death penalty scales with mass — dying when big hurts more
            #== Note: cur_mass is already 0 here, so this is always ~0.35. Size matters on death
            #== only through "reward += growth_reward" further down, which adds -log(old mass)
            mass_penalty = min(math.log(max(cur_mass, 1.0) + 1) / 2.0, 3.0)
            reward = -8.0 - 1.3 *mass_penalty  #== DEATH: base penalty (5.0)
                            # LOG: changed from 1.0, training agressive bots, dying is bad. 
        else:
            reward = 0.0

        # Small survival bonus (kept tiny — growth should dominate)
        reward += 0.0015  #== SURVIVAL: bonus per decision

        # --- Bonus: eating a bot (punch up = grow fast) ---
        if eaten_bot_count > 0 and not died:
                    ## LOG: changed from 0.8, training agressive bots 
            reward += 2.0 * eaten_bot_count  #== CELLS EATEN: bonus per opponent cell

        if self.boss_beaten:
            reward += BOSS_REWARD

        # --- Splits: pay now, get it back with a bonus if it leads to a kill ---
        window = SPLIT_HIT_SECS / (TICK_DT * TICKS_PER_DECISION)
        self._open_splits = [s for s in self._open_splits if self.step_count - s < window]
        if split:
            reward -= SPLIT_PENALTY
            self._open_splits.append(self.step_count)
        split_hit = bool(self._open_splits) and not died and (eaten_bot_count > 0 or self.boss_beaten)
        if split_hit:  # one bonus per kill, however many splits led to it
            reward += SPLIT_PENALTY * (len(self._open_splits) + SPLIT_HIT_BONUS)
            self._open_splits = []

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

            prev_dists, self._prev_bot_dists = self._prev_bot_dists, {}
            # Cells eat cells, so each opponent is compared with our pieces, not our total mass.
            # After a split it can threaten one piece while being prey for another.
            pieces = self.player_cells
            for bot in self.opponent_cells:
                dists = [math.hypot(bot.x - pc.x, bot.y - pc.y) for pc in pieces]
                for pc, d in zip(pieces, dists):
                    self._prev_bot_dists[pc.uid, bot.uid] = d

                at_risk = [k for k, pc in enumerate(pieces) if bot.mass > pc.mass * 1.25]  #== threat if this many times a piece's mass
                if at_risk and not died:
                    near = min(at_risk, key=dists.__getitem__)  # the closest piece it can eat
                    cur_dist = dists[near]
                    prev_dist = prev_dists.get((pieces[near].uid, bot.uid), cur_dist)
                    mass_ratio = bot.mass / max(pieces[near].mass, 1.0)
                    share = sum(pieces[k].mass for k in at_risk) / cur_mass  # of our mass it can eat; 1 if unsplit
                    # ── THREAT: this bot can eat us ──────────────────────────
                    # Measured from its edge: real opponents can have a radius of 500,
                    # so a zone based on centre distance would cover half the map.
                    gap = max(cur_dist - bot.r, 0.0)
                    danger_zone = 250.0  #== DANGER: range from its edge (units)

                    # Danger level: only ramps when truly close
                    if gap < danger_zone:
                        closeness   = 1.0 - gap / danger_zone
                        size_factor = min(mass_ratio / 2.0, 5.0)
                        danger_level = max(danger_level, share * closeness * min(mass_ratio / 3.0, 1.0))
                        danger_penalty += 0.18 * share * (closeness ** 2) * size_factor  #== DANGER: strength

                    # Escape: weaker so it doesn't dominate farming
                    dist_delta = cur_dist - prev_dist
                    weight = share * min(mass_ratio / 2.0, 3.0) * max(0, 1.0 - gap / 400.0)  #== ESCAPE: range (400)
                    escape_delta += 0.025 * float(np.clip(dist_delta / 60.0, -1, 1)) * weight  #== ESCAPE: strength

                hunters = [k for k, pc in enumerate(pieces) if pc.mass > bot.mass * 1.25]  #== prey if one of our pieces is this much heavier
                if hunters and not died:
                    # ── PREY: chase edible bots harder ───────────────────────
                    near = min(hunters, key=dists.__getitem__)  # the closest piece that can eat it
                    cur_dist = dists[near]
                    prev_dist = prev_dists.get((pieces[near].uid, bot.uid), cur_dist)
                    is_boss = self.boss is not None and bot is self.boss.cells[0]
                    reach = cur_dist - bot.r if is_boss else cur_dist  # the boss is huge: use its edge
                    if reach < 550:  #== HUNT: range
                        approach = prev_dist - cur_dist
                        hunt_delta += 0.1 *  float(np.clip(approach / 60.0, -0.5, 1.0))  #== HUNT: strength
                                    # LOG: changed from 0.05, training agressive bots

            # Dense food pathing: reward closing on nearest pellet
            if not died and len(self.food) > 0:
                diffs = self.food[:, :2] - np.array([cx, cy])
                dists = np.hypot(diffs[:, 0], diffs[:, 1])
                nearest = float(dists.min())
                prev_food = prev_dists.get("_food", nearest)
                self._prev_bot_dists["_food"] = nearest
                food_approach = 0.02 * float(np.clip((prev_food - nearest) / 40.0, -1, 1.0))  #== FOOD APPROACH: strength

            if not died:
                # Growth amplified; food only soft-suppressed in real danger
                # Safe: 1.5× growth.  Imminent death: still 0.4× (was 0.05×)
                food_scale = 2 * (1.0 - 0.8 * danger_level)  #== GROWTH: strength (1.5), and how much danger mutes it (0.60)
                reward += growth_reward * food_scale
                reward += food_approach

                reward += float(np.clip(escape_delta,   -0.25, 0.25))  #== ESCAPE: min / max per decision
                reward += float(np.clip(hunt_delta,     -0.15, 0.4))  #== HUNT: min / max per decision
                reward -= float(np.clip(danger_penalty,  0.0, 2.0))  #== DANGER: max per decision
        else:
            reward += growth_reward

        # ── Wall / corner penalty ─────────────────────────────────────────────
        # Escape shaping pushes the bot toward map edges (fewer threats there),
        # which teaches "hug the wall until eaten". Penalise being near borders.
        if not died and self.player_cells:
            cx = sum(pc.x for pc in self.player_cells) / len(self.player_cells)
            cy = sum(pc.y for pc in self.player_cells) / len(self.player_cells)
            wall_margin = 250.0  #== WALL: range
            dist_left   = cx
            dist_right  = self.map_size - cx
            dist_top    = cy
            dist_bottom = self.map_size - cy
            min_wall = min(dist_left, dist_right, dist_top, dist_bottom)
            if min_wall < wall_margin:
                # 0 at margin edge → 1 at the wall; squared so corners hurt more
                closeness = 1.0 - min_wall / wall_margin
                reward -= 0.04 * (closeness ** 2)  #== WALL: strength
                # Extra penalty if stuck in a corner (two walls close)
                near_walls = sum(1 for d in (dist_left, dist_right, dist_top, dist_bottom)
                                 if d < wall_margin)
                if near_walls >= 2:
                    reward -= 0.1 * closeness  #== CORNER: strength
                        # LOG: changed from 0.06 
        # ── Direction reward: keep going somewhere instead of circling ────────
        # Muted in danger, so dodging a threat is never punished.
        turn_reward = 0.0 if died else turn_score * (1.0 - danger_level)
        reward += turn_reward


        terminated = died or self.boss_beaten
        truncated = self.step_count >= self.time_limit

        self._prev_log_mass = cur_log

        info = {
            "mass": cur_mass,
            "food_mass": food_mass_gained,
            "bots_eaten": eaten_bot_count,
            "turn_reward": turn_reward,
            "split": int(split),
            "split_hit": int(split_hit),
            "bots_beaten": len(self.beaten_bots),
            "bots_started": self.num_bots,
            "boss": 2 if self.boss_beaten else 1 if self.boss else 0,  # 0 not yet, 1 here, 2 beaten
            "practice": int(self.practice),
            "hunt": int(self.hunting),
            "real": int(self.realistic),
            "step": self.step_count,
        }
        return self._get_obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Observation construction
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        obs = build_obs(self.player, self.opponent_cells, self.food, self.viruses,
                        self.map_size, self.view_range)
        if self.realistic:
            obs[1:5] = 1.0  # no map edge nearby, which is all the real game ever tells us
        return obs

    # ------------------------------------------------------------------
    # Game mechanics helpers
    # ------------------------------------------------------------------

    def _total_player_mass(self) -> float:
        return self.player.mass if self.player else 0.0

    def relation(self, cell: Cell) -> str:
        """What an opponent's cell is to us: "threat" if it can eat any of our pieces, "prey" if
        it can't and one of them can eat it, otherwise "even"."""
        sizes = [c.mass for c in self.player_cells] or [0.0]
        if cell.mass > min(sizes) * EAT_RATIO:
            return "threat"
        return "prey" if max(sizes) > cell.mass * EAT_RATIO else "even"

    def _player_centroid(self) -> Tuple[float, float]:
        if not self.player_cells:
            return self.map_size / 2, self.map_size / 2
        return self.player.centroid()

    def _free_spot(self, r: float) -> Tuple[float, float]:
        """Random position, preferably not right next to the player."""
        lim = min(r, self.map_size / 2 - 1)
        for _ in range(20):
            x, y = self.np_random.uniform(lim, self.map_size - lim, 2)
            if all(math.hypot(x - c.x, y - c.y) > r + c.r + 400 for c in self.player_cells):
                break
        return float(x), float(y)

    def _start_hunt(self):
        me = self.player.cells[0]
        me.mass = math.exp(self.np_random.uniform(*np.log(HUNT_MASS)))
        for bot in self.bots[:HUNT_PREY]:
            mass = me.mass / 2 / self.np_random.uniform(1.4, 5.0)  # half of us can still eat it
            a = self.np_random.uniform(0, 2 * math.pi)
            d = me.r + self.np_random.uniform(*HUNT_GAP)
            bot.respawn(me.x + d * math.cos(a), me.y + d * math.sin(a), max(mass, 10.0))
        self.time_limit = round(HUNT_SECS / (TICK_DT * TICKS_PER_DECISION))

    def _add_bot(self, policy: bool):
        mass = sample_population_mass(self.np_random)
        pos = self._free_spot(mass_to_radius(mass))
        if policy:
            agent = self.self_play_agent
            if isinstance(agent, (list, tuple)):
                agent = agent[int(self.np_random.integers(len(agent)))]
            self.bots.append(PolicyBot(*pos, mass, self.np_random, agent))
        else:
            self.bots.append(HeuristicBot(*pos, mass, self.np_random))

    def _change_crowd(self):
        """Now and then a bot arrives or leaves, where the player can't see it happen. Bots
        that started the game stay, because the boss waits for a share of them to be eaten."""
        self._crowd_timer -= TICK_DT * TICKS_PER_DECISION
        if self._crowd_timer > 0 or self.bot_range[0] == self.bot_range[1]:
            return
        self._crowd_timer = self.np_random.uniform(*CROWD_SECS)
        extra = len(self.bots) - self.num_bots
        if len(self.bots) < self.bot_range[1] and (extra == 0 or self.np_random.uniform() < 0.5):
            self._add_bot(policy=self.self_play_agent is not None
                          and self.np_random.uniform() < self.self_play_frac)
            if self._on_screen(self.bots[-1]):
                self.bots.pop()  # no hidden spot found: nobody arrives this time
        elif extra > 0:
            hidden = [i for i in range(self.num_bots, len(self.bots)) if not self._on_screen(self.bots[i])]
            if hidden:
                self.bots.pop(int(self.np_random.choice(hidden)))

    def _on_screen(self, swarm: Swarm) -> bool:
        half_w, half_h = view_half_size(camera_zoom(self.player_cells))
        cx, cy = self._player_centroid()
        return any(abs(c.x - cx) - c.r <= half_w and abs(c.y - cy) - c.r <= half_h
                   for c in swarm.cells)

    def _spawn_boss(self, distance: float = 1.0):
        """Bring in the boss. Of some random spots, distance 1 takes the farthest from the
        player and 0 the one closest to PRACTICE_EASY_GAP away."""
        if not self.practice:
            self.boss_mass = max(self.boss_mass, BOSS_MIN_RATIO * self._total_player_mass())
        r = mass_to_radius(self.boss_mass)
        lim = min(r, self.map_size / 2 - 1)
        spots = self.np_random.uniform(lim, self.map_size - lim, (30 if distance >= 1 else 300, 2))
        gap = np.min([np.hypot(spots[:, 0] - c.x, spots[:, 1] - c.y) - c.r - r
                      for c in self.player_cells], axis=0)
        far = float(gap.max())
        want = PRACTICE_EASY_GAP + distance * max(far - PRACTICE_EASY_GAP, 0.0)
        pick = int(np.argmin(np.abs(gap - want)))
        self.boss = Boss(*spots[pick], self.boss_mass, self.np_random)
        self.time_limit += round(BOSS_EXTRA_SECS / (TICK_DT * TICKS_PER_DECISION))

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

    def _advance_ejected(self):
        """Ejected blobs fly, slow down, then lie still as food."""
        flying, landed = [], []
        for e in self.ejected:
            e.advance(TICK_DT, self.map_size, speed=0.0)
            (flying if math.hypot(e.bx, e.by) > 60.0 else landed).append(e)
        self.ejected = flying
        if landed:
            self.food = np.vstack([self.food, [(e.x, e.y, e.mass) for e in landed]])

    def _eat_food(self) -> float:
        """Every swarm eats pellets it covers. Returns the mass the player gained."""
        if len(self.food) == 0:
            return 0.0
        cells = self.player_cells + self.bot_cells
        x, y, r = np.array([(c.x, c.y, c.r * 0.8) for c in cells]).T
        hit = ((self.food[:, 0] - x[:, None]) ** 2
               + (self.food[:, 1] - y[:, None]) ** 2) < (r * r)[:, None]
        eaten = np.flatnonzero(hit.any(axis=0))
        if len(eaten) == 0:
            return 0.0
        gained = 0.0
        n_player = len(self.player_cells)
        for f, k in zip(eaten, hit[:, eaten].argmax(axis=0)):
            m = float(self.food[f, 2])
            cells[k].mass += m
            if k < n_player:
                gained += m
        self.food = np.delete(self.food, eaten, axis=0)
        return gained

    def _eat_cells(self) -> int:
        """Bigger cells eat smaller ones they cover. Returns how many bot cells the player ate."""
        swarms = [self.player, *self.bots, *([self.boss] if self.boss else [])]
        owned = [(s, c) for s in swarms for c in s.cells]
        x, y, m, owner = np.array(
            [(c.x, c.y, c.mass, i) for i, s in enumerate(swarms) for c in s.cells]).T
        d2 = (x[:, None] - x) ** 2 + (y[:, None] - y) ** 2
        reach = 0.75 * 10.0 * np.sqrt(m)
        hit = ((d2 < (reach ** 2)[:, None]) & (m[:, None] > m * EAT_RATIO)
               & (owner[:, None] != owner))
        if self.boss:  # the boss and the bots leave each other alone
            is_boss, is_bot = owner == len(swarms) - 1, (owner > 0) & (owner < len(swarms) - 1)
            hit &= ~((is_boss[:, None] & is_bot) | (is_bot[:, None] & is_boss))
        player_ate = 0
        dead = set()
        pairs = np.argwhere(hit)
        for a, b in pairs[np.argsort(-m[pairs[:, 0]], kind="stable")]:  # biggest eats first
            if a in dead or b in dead:
                continue
            dead.add(b)
            owned[a][1].mass += owned[b][1].mass
            owned[b][0].cells.remove(owned[b][1])
            if owned[a][0] is self.player:
                if owned[b][0] is self.boss:
                    self.boss_beaten = True
                    continue
                player_ate += 1
                if not owned[b][0].cells:
                    if owner[b] <= self.num_bots:  # later arrivals don't count towards the boss
                        self.beaten_bots.add(int(owner[b]) - 1)
        if self.boss_beaten:
            self.boss = None
        for bot in self.bots:
            if not bot.cells:  # fully eaten: start over as a new small cell
                bot.respawn(*self._free_spot(40.0), 10.0)
        return player_ate

    def _hit_viruses(self):
        """Cells clearly heavier than a virus burst when they cover its centre."""
        if len(self.viruses) == 0:
            return
        for swarm in [self.player, *self.bots]:
            for c in list(swarm.cells):
                if c.mass <= VIRUS_MASS * VIRUS_BURST_RATIO:
                    continue
                d = np.hypot(self.viruses[:, 0] - c.x, self.viruses[:, 1] - c.y)
                k = int(np.argmin(d))
                if d[k] < c.r * 0.75:
                    swarm.burst(c)
                    self.viruses[k] = self._free_spot(mass_to_radius(VIRUS_MASS))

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
        scale = min(W, H) / (2 * (self.view_range or view_half_size(camera_zoom(self.player_cells))[1]))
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

        # Draw viruses
        for vx, vy in self.viruses:
            pygame.draw.circle(surface, (40, 250, 40), world_to_screen(vx, vy),
                               int(mass_to_radius(VIRUS_MASS) * scale))

        # Draw bots
        for bot in self.opponent_cells:
            sx, sy = world_to_screen(bot.x, bot.y)
            br = max(3, int(bot.r * scale))
            color = {"threat": (220, 80, 80), "prey": (220, 180, 80), "even": (150, 150, 150)}[self.relation(bot)]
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
