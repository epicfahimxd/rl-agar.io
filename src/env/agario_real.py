"""
Real Agar.io Browser Environment

Connects to the actual agar.io website using Playwright and:
1. Injects JavaScript to extract game state from the game's internal data structures
2. Falls back to computer-vision screenshot analysis when JS injection fails
3. Controls the game via mouse movements and keyboard inputs
4. Implements the gymnasium interface so the same trained agent works here

Usage (standalone test):
    python -m src.env.agario_real

Usage (run trained bot):
    python play_real.py --model checkpoints/latest.pt
"""

from __future__ import annotations

import asyncio
import base64
import math
import time
from typing import Optional, Tuple, Dict, Any, List

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .agario_sim import OBS_DIM, N_ACTIONS, N_DIR, DIR_VECTORS, N_FOOD_OBS, N_THREAT_OBS, N_TARGET_OBS, N_VIRUS_OBS, VIRUS_MASS, Trail, \
    camera_zoom, view_half_size


# ───────────────────────────────────────────────────────────────────────────────
# JavaScript injected into agar.io to extract game state
# ───────────────────────────────────────────────────────────────────────────────
_INJECT_JS = """
(function() {
    if (window.__rl_hooked) return;
    window.__rl_hooked = true;
    window.__rl_state = {
        player_cells: [],
        food: [],
        enemies: [],
        viruses: [],
        timestamp: 0,
        ready: false
    };

    // ── Attempt 1: hook into agar.io's internal cell map ─────────────────────
    // Modern agar.io stores cells in a global Map called 'cells' or similar.
    // We poll for it every 500ms until found.
    function tryHookCells() {
        // The game exposes its cell table via various globals depending on version.
        // Try known patterns:
        const candidates = [
            () => window.cells,
            () => window.master && window.master.cells,
            () => window._cells,
        ];

        for (const getter of candidates) {
            try {
                const c = getter();
                if (c && (c instanceof Map || typeof c === 'object')) {
                    window.__rl_cell_source = getter;
                    window.__rl_state.ready = true;
                    console.log('[RL] Hooked into cell source');
                    return true;
                }
            } catch(e) {}
        }
        return false;
    }

    function updateStateFromCells() {
        if (!window.__rl_cell_source) return;
        try {
            const src = window.__rl_cell_source();
            if (!src) return;
            const player_cells = [];
            const food = [];
            const enemies = [];
            const viruses = [];
            const myId = window.playerCellIds || new Set();

            const iter = src instanceof Map ? src.values() : Object.values(src);
            for (const cell of iter) {
                if (!cell || typeof cell.x === 'undefined') continue;
                const entry = {
                    x: cell.x, y: cell.y,
                    r: cell.r || cell.radius || Math.sqrt(cell.mass || 1) * 10,
                    mass: cell.mass || Math.pow((cell.r || 10) / 10, 2),
                    name: cell.name || '',
                    color: cell.color || [200,200,200],
                };
                if (cell.isFood || cell.isAgitated) {
                    food.push(entry);
                } else if (cell.isVirus) {
                    viruses.push(entry);
                } else if (cell.mine || myId.has(cell.id)) {
                    player_cells.push(entry);
                } else {
                    enemies.push(entry);
                }
            }
            window.__rl_state = { player_cells, food, enemies, viruses,
                                  timestamp: Date.now(), ready: true };
        } catch(e) {
            console.warn('[RL] cell update error', e);
        }
    }

    // Poll for cell source, then update on animation frame
    let hookInterval = setInterval(() => {
        if (tryHookCells()) clearInterval(hookInterval);
    }, 500);

    function loop() {
        updateStateFromCells();
        requestAnimationFrame(loop);
    }
    requestAnimationFrame(loop);

    // ── Mass reader: current cell mass (NOT cumulative score) ────────────────
    // agar.io shows CURRENT mass in the bottom-left HUD.
    // mc.playerScore is CUMULATIVE (total ever eaten) — don't use it.
    // Best source: sum r² of our own player cells (same formula the game uses).
    function readScore() {
        try {
            // Primary: compute from player cell radii stored in our state
            const pcs = window.__rl_state && window.__rl_state.player_cells;
            if (pcs && pcs.length > 0) {
                // mass ≈ r² / 100  (agar.io standard formula, r in game units)
                const m = pcs.reduce((s, c) => s + (c.r * c.r) / 100, 0);
                if (m > 0) return Math.round(m);
            }
        } catch(e) {}
        // Fallback: DOM element showing score (current mass on modern agar.io)
        const selectors = ['#score', '.score', '#ownScore', '[class*="score"]'];
        for (const sel of selectors) {
            try {
                const el = document.querySelector(sel);
                if (el) {
                    const v = parseInt(el.textContent.replace(/[^0-9]/g, ''), 10);
                    // Sanity check: current mass is almost never > 50000
                    if (!isNaN(v) && v > 0 && v < 50000) return v;
                }
            } catch(e) {}
        }
        return null;
    }

    // Attach score to state on every update
    const _origUpdate = updateStateFromCells;
    updateStateFromCells = function() {
        _origUpdate();
        const sc = readScore();
        if (sc !== null) window.__rl_state.score = sc;
    };

    // Expose getter
    window.__rl_get_state = () => JSON.stringify(window.__rl_state);
})();
"""

# ───────────────────────────────────────────────────────────────────────────────
# CV-based fallback: analyse a screenshot with OpenCV
# ───────────────────────────────────────────────────────────────────────────────

def _screenshot_to_state(png_bytes: bytes, prev_mass_est: float = 10.0):
    """
    Parse a PNG screenshot from agar.io into a simplified state dict.

    Returns: {
        player_cells: [{x, y, r}],
        food: [{x, y, r}],
        enemies: [{x, y, r}],
        width: int, height: int
    }
    """
    import cv2

    nparr = np.frombuffer(png_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]

    # Convert to HSV for better colour detection
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Detect circles using Hough transform
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (9, 9), 2)

    circles = cv2.HoughCircles(
        gray_blur,
        cv2.HOUGH_GRADIENT,
        dp=1.0,
        minDist=10,
        param1=50,
        param2=25,
        minRadius=4,
        maxRadius=min(w, h) // 2,
    )

    player_cells = []
    food = []
    enemies = []

    if circles is not None:
        circles = np.round(circles[0]).astype(int)
        cx_screen, cy_screen = w // 2, h // 2

        for (x, y, r) in circles:
            # Classify by size and position
            dist_to_center = math.hypot(x - cx_screen, y - cy_screen)

            if r < 8:
                # Small circles → food
                food.append({"x": float(x), "y": float(y), "r": float(r)})
            elif dist_to_center < r * 1.5 and r > 20:
                # Large circle near center → likely the player
                player_cells.append({"x": float(x), "y": float(y), "r": float(r)})
            else:
                enemies.append({"x": float(x), "y": float(y), "r": float(r)})

    # If no player found, assume center
    if not player_cells:
        player_cells = [{"x": float(w / 2), "y": float(h / 2), "r": 30.0}]

    return {
        "player_cells": player_cells,
        "food": food,
        "enemies": enemies,
        "viruses": [],
        "width": w,
        "height": h,
        "source": "cv",
    }


def _state_to_obs(state: dict, prev_mass: float = 10.0,
                  trail: Optional[Trail] = None, old_sight: bool = False) -> np.ndarray:
    """
    Convert extracted game state (from JS or CV) into the standard feature vector
    that the trained PPO agent expects (same format as agario_sim.py).
    old_sight is for models trained before sight followed the screen.
    """
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    idx = 0

    pcs = state.get("player_cells", [])
    if not pcs:
        return obs

    # Player centroid
    # Compute mass from cell radii (most reliable — mc.playerScore is cumulative, not current)
    # formula: mass = r² / 100  (matches agar.io's own display)
    radius_mass = sum((pc.get("r", 10) ** 2) / 100.0 for pc in pcs)
    dom_score = state.get("score", 0) or 0
    # Only trust DOM score if it's in a sane range AND close to radius estimate
    if dom_score > 0 and dom_score < 5000 and radius_mass > 0:
        # DOM score on modern agar.io IS current mass — use it
        total_mass = float(dom_score)
    else:
        total_mass = max(radius_mass, 1.0)
    total_mass = max(total_mass, 1.0)
    cx = sum(pc["x"] for pc in pcs) / len(pcs)
    cy = sum(pc["y"] for pc in pcs) / len(pcs)

    # Use screen dimensions or default
    W = state.get("width", 1920)
    H = state.get("height", 1080)
    if old_sight:
        view_range = min(W, H) / 2.0
    else:
        # What the simulator shows the policy: the whole screen, in half screen widths
        radius_sum = sum(pc.get("r", 10) for pc in pcs)
        if state.get("source") == "cv":  # screen pixels: undo the zoom to find the real radius
            radius_sum = max(radius_sum * 1920.0 / W, 1.0)
            zoom = 1.0 if radius_sum <= 64 else (64.0 / (radius_sum / 64 ** 0.4) ** (1 / 0.6)) ** 0.4
            view_range, half_h = W / 2.0, H / 2.0
        else:                            # game units
            zoom = min(1.0, 64.0 / max(radius_sum, 1.0)) ** 0.4
            view_range, half_h = view_half_size(zoom)

        def on_screen(e, r):
            return abs(e["x"] - cx) - r <= view_range and abs(e["y"] - cy) - r <= half_h

        state = {**state,
                 "food": [f for f in state.get("food", []) if on_screen(f, 0)],
                 "enemies": [e for e in state.get("enemies", []) if on_screen(e, e.get("r", 10))],
                 "viruses": [v for v in state.get("viruses", []) if on_screen(v, v.get("r", 100))]}

    # Own mass
    obs[idx] = float(np.clip(math.log(total_mass + 1) / math.log(5001), 0, 1))
    idx += 1

    # Border distances (screen edges as proxy for map edges)
    obs[idx] = float(np.clip(cy / view_range, 0, 1))
    obs[idx + 1] = float(np.clip((W - cx) / view_range, 0, 1))
    obs[idx + 2] = float(np.clip((H - cy) / view_range, 0, 1))
    obs[idx + 3] = float(np.clip(cx / view_range, 0, 1))
    if not old_sight:
        obs[idx:idx + 4] = 1.0  # the page doesn't report the map edge: show none nearby
    idx += 4

    # Nearest food
    food_list = sorted(
        state.get("food", []),
        key=lambda f: math.hypot(f["x"] - cx, f["y"] - cy)
    )
    for i, f in enumerate(food_list[:N_FOOD_OBS]):
        dx = (f["x"] - cx) / view_range
        dy = (f["y"] - cy) / view_range
        mass_ratio = math.pow(f.get("r", 3) / 10.0, 2) / total_mass
        obs[idx + i * 3] = float(np.clip(dx, -1, 1))
        obs[idx + i * 3 + 1] = float(np.clip(dy, -1, 1))
        obs[idx + i * 3 + 2] = float(np.clip(mass_ratio, 0, 1))
    idx += N_FOOD_OBS * 3

    # Classify enemies
    # Cells eat cells, so compare with our biggest and smallest piece, as the simulator does
    threats, targets = [], []
    areas = [pc.get("r", 10) ** 2 for pc in pcs]
    big, small = (max(total_mass * a / max(sum(areas), 1e-6), 1e-6) for a in (max(areas), min(areas)))
    for e in state.get("enemies", []):
        em = math.pow(e.get("r", 10) / 10.0, 2)
        dist = math.hypot(e["x"] - cx, e["y"] - cy)
        if em > small * 1.1:
            threats.append((dist, e["x"] - cx, e["y"] - cy, em / small))
        if big > em * 1.1:
            targets.append((dist, e["x"] - cx, e["y"] - cy, em / big))

    threats.sort()
    targets.sort()

    for i, (_, dx, dy, ratio) in enumerate(threats[:N_THREAT_OBS]):
        obs[idx + i * 3] = float(np.clip(dx / view_range, -1, 1))
        obs[idx + i * 3 + 1] = float(np.clip(dy / view_range, -1, 1))
        obs[idx + i * 3 + 2] = float(np.clip(ratio / 10.0, 0, 1))
    idx += N_THREAT_OBS * 3

    for i, (_, dx, dy, ratio) in enumerate(targets[:N_TARGET_OBS]):
        obs[idx + i * 3] = float(np.clip(dx / view_range, -1, 1))
        obs[idx + i * 3 + 1] = float(np.clip(dy / view_range, -1, 1))
        obs[idx + i * 3 + 2] = float(np.clip(ratio, 0, 1))
    idx += N_TARGET_OBS * 3

    # Viruses (only the JS hook reports them; the screenshot fallback finds none)
    biggest = max((pc.get("r", 10) / 10.0) ** 2 for pc in pcs)
    viruses = sorted(state.get("viruses", []),
                     key=lambda v: math.hypot(v["x"] - cx, v["y"] - cy))
    for i, v in enumerate(viruses[:N_VIRUS_OBS]):
        obs[idx + i * 3] = float(np.clip((v["x"] - cx) / view_range, -1, 1))
        obs[idx + i * 3 + 1] = float(np.clip((v["y"] - cy) / view_range, -1, 1))
        obs[idx + i * 3 + 2] = float(np.clip(biggest / VIRUS_MASS / 2.66, 0, 1))
    idx += N_VIRUS_OBS * 3

    # Recent headings, from the actions taken (the page doesn't report our velocity)
    if trail is not None:
        obs[idx:idx + 4] = trail.obs()
    idx += 4

    if not old_sight:
        for f in state["food"]:
            turn = math.atan2(f["y"] - cy, f["x"] - cx) / (2 * math.pi) * N_DIR
            obs[idx + round(turn) % N_DIR] += 1 / 15.0
        obs[idx:idx + N_DIR] = np.minimum(obs[idx:idx + N_DIR], 1.0)
        obs[idx + N_DIR] = zoom

    return obs


# ───────────────────────────────────────────────────────────────────────────────
# Main Real Environment Class
# ───────────────────────────────────────────────────────────────────────────────

class AgarIORealEnv(gym.Env):
    """
    Agar.io real-website gymnasium environment using Playwright.

    State extraction order (best → worst):
      1. JavaScript injection into game internals (fastest, most accurate)
      2. OpenCV screenshot analysis (robust fallback)

    Action space: same discrete 18-action space as the simulation.
    """

    AGARIO_URL = "https://agar.io"
    STEP_DELAY = 0.08   # seconds between actions (~12 FPS)
    SCREENSHOT_W = 1280
    SCREENSHOT_H = 720

    def __init__(
        self,
        headless: bool = False,
        step_delay: float = 0.08,
        max_steps: int = 5000,
        nickname: str = "TheBlobOfDoom",
        use_cv_fallback: bool = True,
    ):
        super().__init__()
        self.headless = headless
        self.step_delay = step_delay
        self.max_steps = max_steps
        self.nickname = nickname
        self.use_cv_fallback = use_cv_fallback

        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(N_ACTIONS)

        self._browser = None
        self._page = None
        self._playwright = None
        self._loop = None

        self._step_count = 0
        self._last_state: Optional[dict] = None
        self.old_sight = False  # set True for models trained with the old sight
        self._prev_mass: float = 10.0
        self._trail = Trail()
        self._died: bool = False

    # ------------------------------------------------------------------
    # Gymnasium interface (synchronous wrappers around async methods)
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step_count = 0
        self._prev_mass = 10.0
        self._trail = Trail()
        self._died = False

        if self._loop is None:
            self._loop = asyncio.new_event_loop()

        self._loop.run_until_complete(self._async_reset())
        obs = self._get_obs()
        return obs, {}

    def step(self, action: int):
        self._step_count += 1
        self._loop.run_until_complete(self._async_step(action))
        if action < N_DIR:
            self._trail.add(*DIR_VECTORS[action])
        obs = self._get_obs()
        reward = self._compute_reward()
        terminated = self._died
        truncated = self._step_count >= self.max_steps
        info = {"mass": self._get_player_mass(), "step": self._step_count}
        return obs, reward, terminated, truncated, info

    def close(self):
        if self._loop:
            self._loop.run_until_complete(self._async_close())

    # ------------------------------------------------------------------
    # Async internals
    # ------------------------------------------------------------------

    async def _async_reset(self):
        from playwright.async_api import async_playwright

        if self._playwright is None:
            self._playwright = await async_playwright().start()
            self._browser = await self._playwright.chromium.launch(
                headless=self.headless,
                args=[
                    "--no-sandbox",
                    "--disable-setuid-sandbox",
                    f"--window-size={self.SCREENSHOT_W},{self.SCREENSHOT_H}",
                    "--disable-blink-features=AutomationControlled",
                ],
            )

        if self._page is not None:
            await self._page.close()

        context = await self._browser.new_context(
            viewport={"width": self.SCREENSHOT_W, "height": self.SCREENSHOT_H},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
        )
        self._page = await context.new_page()

        # Block ads & trackers
        _AD_PATTERNS = [
            "*://*.doubleclick.net/**", "*://*.googlesyndication.com/**",
            "*://*.googletagmanager.com/**", "*://*.googletagservices.com/**",
            "*://*.google-analytics.com/**", "*://*.adnxs.com/**",
            "*://*.adsrvr.org/**", "*://*.advertising.com/**",
            "*://*.adroll.com/**", "*://*.moatads.com/**",
            "*://*.outbrain.com/**", "*://*.taboola.com/**",
            "*://*.amazon-adsystem.com/**", "*://*.scorecardresearch.com/**",
            "*://*.rubiconproject.com/**", "*://*.pubmatic.com/**",
            "*://*.criteo.com/**", "*://*.unity3d.com/ads/**",
            "*://*.unityads.unity3d.com/**",
        ]
        async def _block(route): await route.abort()
        for pat in _AD_PATTERNS:
            await self._page.route(pat, _block)

        # agar.io maintains a WebSocket so 'networkidle' never fires — use domcontentloaded
        await self._page.goto(self.AGARIO_URL, wait_until="domcontentloaded", timeout=60000)
        await asyncio.sleep(2)  # let JS finish initialising

        # Inject our state extraction script
        await self._page.evaluate(_INJECT_JS)

        # Type nickname and start game
        try:
            await self._page.fill('input[placeholder*="Nick"]', self.nickname)
            await asyncio.sleep(0.5)
            await self._page.keyboard.press("Enter")
        except Exception:
            # Try clicking play button
            try:
                await self._page.click('button:has-text("Play")', timeout=5000)
            except Exception:
                pass

        await asyncio.sleep(2.0)  # let the game load
        await self._update_state()

    async def _async_step(self, action: int):
        await self._apply_action(action)
        await asyncio.sleep(self.step_delay)
        await self._update_state()

    async def _async_close(self):
        if self._browser:
            await self._browser.close()
        if self._playwright:
            await self._playwright.stop()
        self._browser = None
        self._page = None
        self._playwright = None

    async def _update_state(self):
        """Extract current game state from the page."""
        # Try JS injection first
        try:
            raw = await self._page.evaluate("window.__rl_get_state ? window.__rl_get_state() : null")
            if raw:
                import json
                state = json.loads(raw)
                if state.get("ready") and state.get("player_cells"):
                    state["width"] = self.SCREENSHOT_W
                    state["height"] = self.SCREENSHOT_H
                    state["source"] = "js"
                    self._last_state = state
                    return
        except Exception:
            pass

        # Fallback: screenshot + OpenCV
        if self.use_cv_fallback:
            try:
                png = await self._page.screenshot(type="png")
                state = _screenshot_to_state(png, self._prev_mass)
                if state:
                    self._last_state = state
                    return
            except Exception as e:
                print(f"[real_env] Screenshot fallback failed: {e}")

    async def _apply_action(self, action: int):
        """Translate discrete action → mouse move / keyboard press."""
        if self._page is None:
            return

        cx = self.SCREENSHOT_W // 2
        cy = self.SCREENSHOT_H // 2
        move_dist = min(cx, cy) * 0.6  # move cursor ~60% of half-screen

        try:
            if action < N_DIR:
                dx, dy = DIR_VECTORS[action]
                target_x = int(cx + dx * move_dist)
                target_y = int(cy + dy * move_dist)
                await self._page.mouse.move(target_x, target_y)
            elif action == N_DIR:  # split
                await self._page.keyboard.press("Space")
            elif action == N_DIR + 1:  # eject
                await self._page.keyboard.press("w")
        except Exception as e:
            print(f"[real_env] Action error: {e}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        if self._last_state is None:
            return np.zeros(OBS_DIM, dtype=np.float32)
        return _state_to_obs(self._last_state, self._prev_mass, self._trail, self.old_sight)

    def _get_player_mass(self) -> float:
        if self._last_state is None:
            return self._prev_mass
        pcs = self._last_state.get("player_cells", [])
        if not pcs:
            return 0.0
        return sum(math.pow(pc.get("r", 10) / 10.0, 2) for pc in pcs)

    def _compute_reward(self) -> float:
        cur_mass = self._get_player_mass()

        if cur_mass < 1.0:
            self._died = True
            return -2.0

        prev = max(self._prev_mass, 1.0)
        reward = math.log(max(cur_mass, 1.0)) - math.log(prev)
        self._prev_mass = cur_mass
        return float(reward)
