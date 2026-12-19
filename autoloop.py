#!/usr/bin/env python3
"""
Autonomous agar.io training loop with live web viewer.

Cycle:
  1. Evaluate the latest model on REAL agar.io (headless) for --eval-episodes
     → streams live screenshots to http://127.0.0.1:7862
  2. Analyse survival time + peak mass
  3. Pick training difficulty (5 tiers based on performance)
  4. Train --train-steps in the simulation
  5. Repeat

Usage:
    python3 autoloop.py                        # run forever
    python3 autoloop.py --loops 5              # stop after 5 cycles
    python3 autoloop.py --eval-only            # just evaluate, no training
    python3 autoloop.py --train-steps 1000000  # 1M sim steps per round

Then open http://127.0.0.1:7862 to watch.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import sys
import time
from pathlib import Path
from typing import Set

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

sys.path.insert(0, str(Path(__file__).parent))
from src.env.agario_sim import OBS_DIM, N_ACTIONS, N_DIR, DIR_VECTORS, Trail
from src.env.agario_real import _INJECT_JS, _state_to_obs
from src.agents.ppo import PPOAgent

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)
W, H = 1280, 720
LOG_FILE = Path("logs/autoloop.jsonl")

# ── Difficulty tiers ──────────────────────────────────────────────────────────
TIERS = [
    dict(label="Easy",      num_bots=6,  num_food=650, map_size=5000, max_steps=2000),
    dict(label="Normal",    num_bots=10,  num_food=500, map_size=5000, max_steps=2500),
    dict(label="Hard",      num_bots=14, num_food=500, map_size=5000, max_steps=3000),
    dict(label="Very Hard", num_bots=18, num_food=450, map_size=5000, max_steps=3000),
    dict(label="Extreme",   num_bots=24, num_food=400, map_size=5000, max_steps=3000),
]
INSTANT_DEATH = 150
STRUGGLING    = 400
GOOD          = 400   # lowered: avg_mass > 1000 is proof of real skill
MASS_GOOD     = 1000.0  # 1000+ mass = genuinely playing well

AD_PATTERNS = [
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

# ── FastAPI + WebSocket viewer ────────────────────────────────────────────────
app = FastAPI()
_clients: Set[WebSocket] = set()
_latest: dict = {}
_ARGS = None


@app.get("/", response_class=HTMLResponse)
async def index():
    return _HTML


@app.websocket("/ws")
async def ws_ep(ws: WebSocket):
    await ws.accept()
    _clients.add(ws)
    if _latest:
        try:
            await ws.send_text(json.dumps(_latest))
        except Exception:
            pass
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        _clients.discard(ws)


async def push(payload: dict):
    global _clients, _latest
    _latest.update(payload)
    msg = json.dumps(payload)
    dead = set()
    for ws in list(_clients):
        try:
            await ws.send_text(msg)
        except Exception:
            dead.add(ws)
    _clients -= dead


# ── Agent helpers ─────────────────────────────────────────────────────────────

def load_agent(model_path: str) -> PPOAgent:
    agent = PPOAgent(obs_dim=OBS_DIM, action_dim=N_ACTIONS)
    p = Path(model_path)
    if p.exists():
        agent.load(str(p))
        print(f"[loop] Model loaded (updates={agent.total_updates})")
    else:
        print(f"[loop] WARNING: {p} not found, using random policy")
    return agent


# ── CV fallback ───────────────────────────────────────────────────────────────

def cv_extract(png_bytes: bytes) -> dict | None:
    try:
        import cv2
        arr = np.frombuffer(png_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        img = img[:int(H * 0.88), :]
        ih, iw = img.shape[:2]
        cx, cy = iw // 2, ih // 2
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (9, 9), 2)
        circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, 1.2, 12,
                                   param1=60, param2=20, minRadius=3, maxRadius=250)
        player_cells, food, enemies = [], [], []
        if circles is not None:
            circles = np.round(circles[0]).astype(int)
            best_r = max((r for x, y, r in circles
                          if math.hypot(x-cx, y-cy) < 150), default=0)
            for x, y, r in circles:
                if r == best_r and math.hypot(x-cx, y-cy) < 150:
                    player_cells.append({"x": float(cx), "y": float(cy), "r": float(r)})
                elif r < 10:
                    food.append({"x": float(x), "y": float(y), "r": float(r)})
                else:
                    enemies.append({"x": float(x), "y": float(y), "r": float(r)})
        if not player_cells:
            player_cells = [{"x": float(cx), "y": float(cy), "r": 10.0}]
        return {"player_cells": player_cells, "food": food, "enemies": enemies,
                "viruses": [], "width": iw, "height": ih, "source": "cv"}
    except Exception:
        return None


# ── Single eval episode ───────────────────────────────────────────────────────

async def eval_episode(browser, agent, ep_num: int, cycle: int,
                       total_eps: int, max_steps: int = 6000,
                       live_stats: dict | None = None) -> dict:
    ctx = await browser.new_context(
        viewport={"width": W, "height": H}, user_agent=UA)
    page = await ctx.new_page()

    async def _block(route): await route.abort()
    for pat in AD_PATTERNS:
        await page.route(pat, _block)

    step = 0
    peak_mass = 10.0
    prev_mass = 10.0
    trail = Trail()
    dead_frames = 0
    if live_stats is not None:
        live_stats["peak_mass"] = peak_mass
        live_stats["steps"] = 0
    # Smooth mouse position (lerp toward target each frame)
    smooth_x, smooth_y = W // 2, H // 2

    try:
        # ── Load agar.io ──────────────────────────────────────────────────────
        await push({"status": f"Cycle {cycle} · Ep {ep_num}/{total_eps}: loading…",
                    "phase": "eval", "cycle": cycle, "ep": ep_num, "step": 0, "mass": 0})
        try:
            await page.goto("https://agar.io", wait_until="domcontentloaded", timeout=60000)
        except Exception as e:
            print(f"[loop] Load error ep {ep_num}: {e}")
            return {"steps": 0, "peak_mass": 0}
        await asyncio.sleep(3)
        try:
            await page.evaluate(_INJECT_JS)
        except Exception:
            pass

        # ── Enter game ────────────────────────────────────────────────────────
        in_game = False
        for attempt in range(6):
            try:
                # Fill nickname
                for nick_sel in ['input[placeholder="Nick"]', 'input[placeholder*="Nick"]', 'input']:
                    try:
                        await page.fill(nick_sel, "TheBlobOfDoom", timeout=2000)
                        break
                    except Exception:
                        pass

                # Click Play
                clicked = False
                for sel in ['button:has-text("Play")', '#play-btn', '.play-btn', 'button']:
                    try:
                        await page.click(sel, timeout=2000)
                        clicked = True
                        break
                    except Exception:
                        pass
                if not clicked:
                    await page.keyboard.press("Enter")

                # Stream screenshot
                try:
                    ss = await asyncio.wait_for(page.screenshot(type="jpeg", quality=50), timeout=5)
                    await push({"img": base64.b64encode(ss).decode(),
                                "status": f"Entering game… (attempt {attempt+1})",
                                "phase": "eval", "cycle": cycle, "ep": ep_num})
                except Exception:
                    pass

                # Check in-game: JS → CV → time-based fallback
                # range(16) so tick reaches 15 for the time fallback
                for tick in range(16):
                    await asyncio.sleep(1)
                    # Method 1: JS injection
                    try:
                        raw = await asyncio.wait_for(
                            page.evaluate("window.__rl_get_state ? window.__rl_get_state() : null"),
                            timeout=3)
                        if raw:
                            s = json.loads(raw)
                            if s.get("ready") and s.get("player_cells"):
                                print(f"[loop] JS: in game (attempt {attempt+1})")
                                in_game = True
                                break
                    except Exception:
                        pass
                    # Method 2: CV — require big cell OR food (not both; food alone is weak)
                    if tick >= 4:
                        try:
                            png = await asyncio.wait_for(page.screenshot(type="jpeg", quality=50), timeout=4)
                            cv_state = cv_extract(png)
                            if cv_state and cv_state.get("player_cells"):
                                has_big_cell = cv_state["player_cells"][0].get("r", 0) > 18
                                has_food = len(cv_state.get("food", [])) >= 2
                                # Need both signals to avoid loading-screen false positives
                                if has_big_cell and has_food:
                                    print(f"[loop] CV: in game (attempt {attempt+1})")
                                    in_game = True
                                    break
                        except Exception:
                            pass
                    # Method 3: time fallback after 12s of waiting in this attempt
                    if tick >= 12:
                        print(f"[loop] Assuming in game after wait (attempt {attempt+1})")
                        in_game = True
                        break

                if in_game:
                    break
                await asyncio.sleep(2)
            except Exception as e:
                print(f"[loop] Play attempt {attempt+1} error: {e}")
                await asyncio.sleep(2)

        if not in_game:
            print(f"[loop] Could not enter game ep {ep_num}")
            return {"steps": 0, "peak_mass": 0}

        try:
            await page.evaluate(_INJECT_JS)
        except Exception:
            pass

        await asyncio.sleep(2)  # let game fully start before we check death
        # Dismiss any leftover Continue / overlay buttons from a previous session
        for dismiss_sel in ['button:has-text("Continue")', 'button:has-text("Play")',
                            '.close', '[aria-label="Close"]']:
            try:
                el = await page.query_selector(dismiss_sel)
                if el and await el.is_visible():
                    # If Continue is showing at start, click it once then re-enter via Play
                    txt = (await el.inner_text()).strip().lower()
                    if "continue" in txt:
                        await el.click()
                        await asyncio.sleep(0.5)
            except Exception:
                pass
        print(f"[loop] Ep {ep_num} in game, playing…")
        grace_steps = 50  # ignore death checks early (stale Continue overlays)

        # ── Game loop ─────────────────────────────────────────────────────────
        while step < max_steps:
            step += 1

            # Check page alive
            try:
                _ = page.url
            except Exception:
                break

            # Screenshot (with timeout so a frozen page doesn't hang forever)
            try:
                png = await asyncio.wait_for(
                    page.screenshot(type="jpeg", quality=65), timeout=8)
            except Exception:
                await asyncio.sleep(0.1)
                continue

            # State extraction: JS first, CV fallback
            state = None
            try:
                raw = await asyncio.wait_for(
                    page.evaluate("window.__rl_get_state ? window.__rl_get_state() : null"),
                    timeout=4)
                if raw:
                    s = json.loads(raw)
                    if s.get("ready") and s.get("player_cells"):
                        s["width"] = W
                        s["height"] = H
                        state = s
            except Exception:
                pass
            if state is None:
                state = cv_extract(png)
            if state is None:
                await asyncio.sleep(0.1)
                continue

            # Choose action — use greedy (argmax) for clean decisive movement
            obs = _state_to_obs(state, prev_mass, trail,
                                old_sight=agent.trained_inputs < OBS_DIM)
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                action = int(agent.act_greedy(obs_t)[0])

            # Apply action with smoothed mouse movement
            try:
                if action < N_DIR:
                    dx, dy = DIR_VECTORS[action]
                    trail.add(dx, dy)
                    # Target is 200px from centre (smaller = more precise control)
                    target_x = W / 2 + dx * 200
                    target_y = H / 2 + dy * 200
                    # Lerp 50% toward target each frame → smooth curves not snappy jumps
                    smooth_x = smooth_x + (target_x - smooth_x) * 0.5
                    smooth_y = smooth_y + (target_y - smooth_y) * 0.5
                    await page.mouse.move(int(smooth_x), int(smooth_y))
                elif action == N_DIR:
                    await page.keyboard.press("Space")
                else:
                    await page.keyboard.press("w")
            except Exception:
                pass

            # Mass = current cell size (r²/100). Never trust cumulative score.
            pcs = state.get("player_cells", [])
            radius_mass = sum((pc.get("r", 10) ** 2) / 100.0 for pc in pcs) if pcs else 0.0
            # Cap absurd CV radii (loading-screen / UI false circles)
            if radius_mass > 3000:
                radius_mass = min(radius_mass, peak_mass * 1.5) if peak_mass > 10 else 10.0
            dom_score = state.get("score", 0) or 0
            # DOM score only if close to radius estimate (filters cumulative playerScore)
            if 0 < dom_score < 2000 and radius_mass > 0 and abs(dom_score - radius_mass) / max(radius_mass, 1) < 2.0:
                cur_mass = float(dom_score)
            else:
                cur_mass = max(radius_mass, 1.0)
            peak_mass = max(peak_mass, cur_mass)
            prev_mass = max(cur_mass, 1.0)
            if live_stats is not None:
                live_stats["peak_mass"] = peak_mass
                live_stats["steps"] = step

            # Build radar data (threats + food relative to player centre)
            px = pcs[0]["x"] if pcs else W / 2
            py = pcs[0]["y"] if pcs else H / 2
            radar_threats, radar_food = [], []
            for e in state.get("enemies", [])[:10]:
                dx_r = (e["x"] - px) / 500
                dy_r = (e["y"] - py) / 500
                radar_threats.append({"dx": round(dx_r, 3), "dy": round(dy_r, 3),
                                      "r": round(e.get("r", 10), 1)})
            for f in state.get("food", [])[:20]:
                radar_food.append({"dx": round((f["x"] - px) / 500, 3),
                                   "dy": round((f["y"] - py) / 500, 3)})

            # Closest threat info
            closest_threat = min(
                (math.hypot(e["x"] - px, e["y"] - py) for e in state.get("enemies", [])
                 if e.get("r", 0) > (pcs[0].get("r", 10) if pcs else 10)),
                default=9999)

            # Stream to viewer
            await push({
                "img":           base64.b64encode(png).decode(),
                "phase":         "eval",
                "cycle":         cycle,
                "ep":            ep_num,
                "step":          step,
                "mass":          round(cur_mass, 1),
                "action":        action,
                "radar_threats": radar_threats,
                "radar_food":    radar_food,
                "closest_threat": round(closest_threat, 0),
                "status": f"Cycle {cycle} · Ep {ep_num}/{total_eps} · step {step}",
            })

            # Death detection — require MULTIPLE signals (Continue alone was a false positive)
            if step > grace_steps:
                try:
                    cont = await page.query_selector('button:has-text("Continue")')
                    cont_vis = bool(cont and await cont.is_visible())
                    # Player gone / mass collapsed
                    no_cells = len(pcs) == 0
                    mass_collapsed = cur_mass < max(peak_mass * 0.05, 5.0) and peak_mass > 30
                    # Back on home screen (Play visible again while we thought we were in-game)
                    play_btn = await page.query_selector('button:has-text("Play")')
                    play_vis = bool(play_btn and await play_btn.is_visible())

                    if cont_vis and (no_cells or mass_collapsed or play_vis):
                        dead_frames += 1
                        if dead_frames >= 5:
                            print(f"[loop] Ep {ep_num} died at step {step} (mass={peak_mass:.1f})")
                            # Auto-dismiss death screen so the next episode can start cleanly
                            # (don't wait for a human to press Continue)
                            try:
                                if cont:
                                    await cont.click()
                                    await asyncio.sleep(0.6)
                            except Exception:
                                pass
                            break
                    elif cont_vis and not (no_cells or mass_collapsed):
                        # Continue visible but still have cells/mass → ignore (stale overlay)
                        dead_frames = 0
                    else:
                        dead_frames = 0
                except Exception:
                    dead_frames = 0

            await asyncio.sleep(0.10)

    except Exception as e:
        print(f"[loop] Ep {ep_num} error: {e}")
    finally:
        try:
            await ctx.close()
        except Exception:
            pass

    return {"steps": step, "peak_mass": peak_mass}


# ── Eval cycle (N episodes) ───────────────────────────────────────────────────

EP_TIMEOUT_SECS = 300  # 5 min hard cap per episode

async def run_eval(model_path: str, n_episodes: int, cycle: int) -> dict:
    from playwright.async_api import async_playwright
    agent = load_agent(model_path)
    results = []

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            headless=True,
            args=["--no-sandbox", "--disable-setuid-sandbox",
                  "--disable-blink-features=AutomationControlled"])
        for ep in range(1, n_episodes + 1):
            print(f"[loop] Ep {ep} starting (timeout={EP_TIMEOUT_SECS}s)…")
            live = {"peak_mass": 10.0, "steps": 0}
            try:
                r = await asyncio.wait_for(
                    eval_episode(browser, agent, ep, cycle, n_episodes, live_stats=live),
                    timeout=EP_TIMEOUT_SECS
                )
            except asyncio.TimeoutError:
                # Survived the full window — use REAL peak mass tracked during the episode
                print(f"[loop] Ep {ep} TIMED OUT after {EP_TIMEOUT_SECS}s — counting as SURVIVAL "
                      f"(real peak_mass={live['peak_mass']:.1f})")
                r = {"steps": max(live["steps"], EP_TIMEOUT_SECS * 8),
                     "peak_mass": float(live["peak_mass"])}
            results.append(r)
            print(f"[loop] Ep {ep} → steps={r['steps']}  peak_mass={r['peak_mass']:.1f}")
            await push({
                "phase": "eval", "cycle": cycle, "ep": ep,
                "status": f"Ep {ep} done → starting next…" if ep < n_episodes else f"Eval complete",
            })
            await asyncio.sleep(1.0)  # brief pause so Continue/respawn isn't raced
        await browser.close()

    avg_steps  = float(np.mean([r["steps"]     for r in results]))
    avg_mass   = float(np.mean([r["peak_mass"] for r in results]))
    print(f"[loop] Eval done → avg_steps={avg_steps:.0f}  avg_mass={avg_mass:.1f}")
    return {"avg_steps": avg_steps, "avg_mass": avg_mass, "episodes": results}


# ── Tier picker ───────────────────────────────────────────────────────────────

def pick_tier(stats: dict, current_tier: int) -> tuple[int, str]:
    """Make training easier when the agent is dying, harder when it does well."""
    s, m = stats["avg_steps"], stats["avg_mass"]
    if s < INSTANT_DEATH:
        t = max(current_tier - 2, 0)
        reason = f"dying instantly ({s:.0f} steps) → tier {t} ({TIERS[t]['label']})"
    elif s < STRUGGLING:
        t = max(current_tier - 1, 0)
        reason = f"struggling ({s:.0f} steps) → tier {t} ({TIERS[t]['label']})"
    elif s >= GOOD and m >= MASS_GOOD:
        t = min(current_tier + 1, len(TIERS) - 1)
        reason = f"doing well ({s:.0f} steps, mass {m:.1f}) → tier {t} ({TIERS[t]['label']})"
    else:
        t = current_tier
        reason = f"middling ({s:.0f} steps) → keeping tier {t} ({TIERS[t]['label']})"
    return t, reason


# ── Training ──────────────────────────────────────────────────────────────────

POOL_DIR = Path("checkpoints/pool")

def save_to_pool(model_path: str, cycle: int) -> None:
    """Save a copy of the current checkpoint to the pool for self-play variety."""
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    import shutil
    dst = POOL_DIR / f"cycle_{cycle:04d}.pt"
    shutil.copy2(model_path, dst)
    # Keep only last 5 pool checkpoints
    pool_files = sorted(POOL_DIR.glob("cycle_*.pt"))
    for old in pool_files[:-5]:
        old.unlink()
    print(f"[loop] Pool: saved {dst.name} ({len(pool_files)} total)")

def pick_pool_checkpoint(current_model: str) -> str:
    """Pick a random past checkpoint from the pool, or fall back to current."""
    import random
    pool_files = sorted(POOL_DIR.glob("cycle_*.pt"))
    if len(pool_files) >= 2:
        # Pick randomly from pool (excluding the most recent = current)
        choice = random.choice(pool_files[:-1])
        return str(choice)
    return current_model

async def run_training(tier: int, train_steps: int, model_path: str, cycle: int,
                       self_play: bool = False, self_play_frac: float = 0.5) -> None:
    cfg = TIERS[tier]
    sp_label = " + SELF-PLAY" if self_play else ""
    print(f"\n[loop] TRAINING cycle {cycle} — tier {tier} ({cfg['label']}){sp_label}, {train_steps:,} steps")

    # Save to pool before training so this checkpoint is available as an opponent
    if self_play:
        save_to_pool(model_path, cycle)

    await push({
        "phase":      "training",
        "cycle":      cycle,
        "tier":       tier,
        "tier_label": cfg["label"] + sp_label,
        "status":     f"Cycle {cycle} · Training ({cfg['label']}{sp_label})…",
    })

    cmd = [
        sys.executable, "train.py", "--no-viewer",
        "--resume",      model_path,
        "--total-steps", str(train_steps),
        "--num-bots",    str(cfg["num_bots"]),
        "--num-food",    str(cfg["num_food"]),
        "--map-size",    str(cfg["map_size"]),
        "--max-steps",   str(cfg["max_steps"]),
    ]
    if self_play:
        # Use a past checkpoint as the opponent bot policy (not just the current one)
        opponent = pick_pool_checkpoint(model_path)
        print(f"[loop] Self-play opponent: {Path(opponent).name}")
        cmd += ["--self-play", "--self-play-frac", str(self_play_frac),
                "--resume", model_path]  # resume from latest, bots use pool checkpoint
        # Patch: pass opponent via env var so train.py can load it for bots
        import os
        os.environ["RL_SELFPLAY_OPPONENT"] = opponent
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    async for raw in proc.stdout:
        line = raw.decode().strip()
        if line:
            print(f"[train] {line}")
            await push({"train_log": line,
                        "status": f"Training ({cfg['label']}) · {line[:60]}"})
    await proc.wait()
    print(f"[loop] Training done (cycle {cycle})")


# ── Log ───────────────────────────────────────────────────────────────────────

def log_cycle(cycle: int, stats: dict, tier: int, reason: str) -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "cycle":      cycle,
        "time":       time.strftime("%Y-%m-%dT%H:%M:%S"),
        "avg_steps":  stats["avg_steps"],
        "avg_mass":   stats["avg_mass"],
        "next_tier":  tier,
        "tier_label": TIERS[tier]["label"],
        "reason":     reason,
    }
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")


# ── Main loop (async background task) ────────────────────────────────────────

async def _main_loop():
    global _ARGS
    args = _ARGS
    await asyncio.sleep(1)  # let FastAPI start

    tier  = args.start_tier
    cycle = 0
    good_cycles = 0
    self_play_active = args.force_self_play  # can be forced via flag

    print(f"[loop] Starting — model={args.model}  eval={args.eval_episodes} eps  "
          f"train={args.train_steps:,} steps  loops={'∞' if not args.loops else args.loops}  "
          f"self_play={'FORCED ON' if self_play_active else 'auto'}")

    while True:
        cycle += 1
        print(f"\n{'#'*55}\n# CYCLE {cycle}\n{'#'*55}")

        # 1. Evaluate (skip if --train-only)
        if args.train_only:
            if cycle == 1:
                tier = 4  # start at Extreme in train-only mode
            stats = {"avg_steps": 999, "avg_mass": 9999}
            reason = f"train-only mode → tier {tier} ({TIERS[tier]['label']})"
        else:
            await push({"phase": "eval", "cycle": cycle, "tier": tier,
                        "tier_label": TIERS[tier]["label"],
                        "status": f"Cycle {cycle} · starting eval…"})
            stats = await run_eval(args.model, args.eval_episodes, cycle)

        # 2. Pick tier
        if not args.train_only:
            tier, reason = pick_tier(stats, tier)

        # Track consecutive good cycles → activate self-play when consistently good
        if stats["avg_steps"] >= GOOD and stats["avg_mass"] >= MASS_GOOD:
            good_cycles += 1
        else:
            good_cycles = 0

        if good_cycles >= 2 and not self_play_active:
            self_play_active = True
            print(f"[loop] 🎮 Self-play ACTIVATED — bot has been good for {good_cycles} cycles!")
            reason += " | SELF-PLAY activated"

        print(f"[loop] Decision: {reason}  (good_cycles={good_cycles}, self_play={self_play_active})")
        log_cycle(cycle, stats, tier, reason)

        await push({
            "decision":   reason,
            "avg_steps":  stats["avg_steps"],
            "avg_mass":   stats["avg_mass"],
        })

        if args.eval_only:
            print("[loop] --eval-only set, done.")
            break

        # 3. Train
        await run_training(tier, args.train_steps, args.model, cycle,
                           self_play=self_play_active,
                           self_play_frac=args.self_play_frac)

        # 4. Check loop limit
        if args.loops > 0 and cycle >= args.loops:
            print(f"[loop] Reached {args.loops} cycles — done!")
            await push({"status": "Done! All cycles complete.", "phase": "done"})
            break

        print(f"[loop] Cycle {cycle} complete → starting cycle {cycle+1}")
        await asyncio.sleep(2)


@app.on_event("startup")
async def _startup():
    asyncio.create_task(_safe_main_loop())


async def _safe_main_loop():
    try:
        await _main_loop()
    except Exception as e:
        print(f"[loop] Fatal error: {e}")
        import traceback; traceback.print_exc()
        await push({"status": f"Fatal error: {e}", "phase": "error"})


# ── HTML viewer ───────────────────────────────────────────────────────────────

_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Agar.io AutoLoop — Live Viewer</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:#0d1117;color:#e6edf3;font-family:'Segoe UI',system-ui,sans-serif;padding:12px 8px;}
  h2{font-size:.95rem;color:#8b949e;margin-bottom:6px;letter-spacing:.05em;text-align:center}
  #sb{font-size:.75rem;margin-bottom:6px;color:#3fb950;text-align:center}
  #wrap{display:flex;gap:12px;justify-content:center;align-items:flex-start;flex-wrap:wrap}
  #gf{position:relative;flex:1;min-width:300px;max-width:960px;border:2px solid #30363d;
      border-radius:8px;overflow:hidden;background:#0d1117;aspect-ratio:16/9}
  #gi{width:100%;height:100%;object-fit:cover;display:block}
  #ov{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
      background:rgba(0,0,0,.8);font-size:1rem;color:#8b949e;text-align:center;padding:20px}
  /* Side panel */
  #side{display:flex;flex-direction:column;gap:10px;width:220px;flex-shrink:0}
  .panel{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:10px}
  .panel h3{font-size:.7rem;color:#8b949e;text-transform:uppercase;letter-spacing:.08em;margin-bottom:8px}
  .stat-row{display:flex;justify-content:space-between;font-size:.75rem;margin-bottom:3px}
  .stat-row b{color:#e6edf3}
  /* Mass chart */
  #massChart{width:100%;height:80px;display:block}
  /* Radar */
  #radar{width:100%;aspect-ratio:1;display:block}
  /* Compass */
  #compass{width:60px;height:60px;margin:0 auto;display:block}
  /* Log */
  #log{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:8px;
       font-size:.65rem;color:#8b949e;height:80px;overflow-y:auto;font-family:monospace;
       display:none;width:100%;max-width:1200px;margin:8px auto 0}
  .badge{display:inline-block;padding:2px 8px;border-radius:12px;font-size:.7rem;font-weight:600}
  .eval{background:#1f4f28;color:#3fb950} .training{background:#3d2e06;color:#d29922}
  .done{background:#1f3a5f;color:#58a6ff} .error{background:#3d1a1a;color:#f85149}
  .dot{display:inline-block;width:7px;height:7px;border-radius:50%;
       background:#3fb950;margin-right:5px;animation:p 1s infinite}
  @keyframes p{0%,100%{opacity:1}50%{opacity:.3}}
</style>
</head>
<body>
<h2><span class="dot"></span>Agar.io AutoLoop — Autonomous Training</h2>
<div id="sb">Connecting…</div>
<div id="wrap">
  <!-- Main game view -->
  <div id="gf">
    <img id="gi" src="" alt="">
    <div id="ov">Waiting for first frame…</div>
  </div>
  <!-- Side panel -->
  <div id="side">
    <!-- Status -->
    <div class="panel">
      <h3>Status</h3>
      <div class="stat-row"><span>Cycle</span><b id="cy">—</b></div>
      <div class="stat-row"><span>Phase</span><b id="ph">—</b></div>
      <div class="stat-row"><span>Tier</span><b id="ti">—</b></div>
      <div class="stat-row"><span>Episode</span><b id="ep">—</b></div>
      <div class="stat-row"><span>Step</span><b id="st">—</b></div>
      <div class="stat-row"><span>Mass</span><b id="ma">—</b></div>
      <div class="stat-row"><span>Closest threat</span><b id="ct">—</b></div>
      <div class="stat-row"><span>Avg steps</span><b id="as">—</b></div>
    </div>
    <!-- Direction compass -->
    <div class="panel">
      <h3>Direction</h3>
      <canvas id="compass" width="80" height="80"></canvas>
    </div>
    <!-- Mass chart -->
    <div class="panel">
      <h3>Mass over time</h3>
      <canvas id="massChart" width="200" height="80"></canvas>
    </div>
    <!-- Threat radar -->
    <div class="panel">
      <h3>Radar  <span style="color:#f85149;font-size:.65rem">■</span> threat  <span style="color:#3fb950;font-size:.65rem">■</span> food</h3>
      <canvas id="radar" width="200" height="200"></canvas>
    </div>
    <!-- Decision -->
    <div class="panel">
      <h3>Last decision</h3>
      <div id="de" style="font-size:.7rem;color:#d29922;word-break:break-word">—</div>
    </div>
  </div>
</div>
<div id="log"></div>

<script>
const gi=document.getElementById('gi'),ov=document.getElementById('ov'),sb=document.getElementById('sb');
const log=document.getElementById('log');
const PHASE_LABELS={eval:'Evaluating',training:'Training',done:'Done',error:'Error'};
const PHASE_CLASS={eval:'eval',training:'training',done:'done',error:'error'};
const ACTION_NAMES=['E','ENE','NE','NNE','N','NNW','NW','WNW','W','WSW','SW','SSW','S','SSE','SE','ESE','SPLIT','EJECT'];

// Mass chart data
const massHistory=[];
const MAX_MASS_PTS=200;

function drawCompass(action){
  const c=document.getElementById('compass');
  const ctx=c.getContext('2d');
  const cx=c.width/2, cy=c.height/2, r=cx-6;
  ctx.clearRect(0,0,c.width,c.height);
  // Background circle
  ctx.beginPath(); ctx.arc(cx,cy,r,0,Math.PI*2);
  ctx.fillStyle='#0d1117'; ctx.fill();
  ctx.strokeStyle='#30363d'; ctx.lineWidth=1.5; ctx.stroke();
  // Tick marks
  for(let i=0;i<16;i++){
    const a=(i/16)*Math.PI*2;
    const x1=cx+Math.cos(a)*(r-4), y1=cy+Math.sin(a)*(r-4);
    const x2=cx+Math.cos(a)*(r-9), y2=cy+Math.sin(a)*(r-9);
    ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2);
    ctx.strokeStyle='#30363d'; ctx.lineWidth=1; ctx.stroke();
  }
  if(action===undefined||action>=16){
    // Show SPLIT/EJECT text
    ctx.fillStyle='#d29922'; ctx.font='bold 10px sans-serif';
    ctx.textAlign='center'; ctx.textBaseline='middle';
    ctx.fillText(action===16?'SPLIT':'EJECT',cx,cy);
    return;
  }
  // Direction arrow
  const angle=(action/16)*Math.PI*2;
  const ax=cx+Math.cos(angle)*(r-12), ay=cy+Math.sin(angle)*(r-12);
  ctx.beginPath(); ctx.moveTo(cx,cy); ctx.lineTo(ax,ay);
  ctx.strokeStyle='#3fb950'; ctx.lineWidth=2.5; ctx.stroke();
  // Arrowhead
  const headLen=8, headAngle=Math.PI/6;
  const aDir=Math.atan2(ay-cy,ax-cx);
  ctx.beginPath();
  ctx.moveTo(ax,ay);
  ctx.lineTo(ax-headLen*Math.cos(aDir-headAngle), ay-headLen*Math.sin(aDir-headAngle));
  ctx.lineTo(ax-headLen*Math.cos(aDir+headAngle), ay-headLen*Math.sin(aDir+headAngle));
  ctx.closePath(); ctx.fillStyle='#3fb950'; ctx.fill();
  // Label
  ctx.fillStyle='#8b949e'; ctx.font='9px sans-serif';
  ctx.textAlign='center'; ctx.textBaseline='middle';
  ctx.fillText(ACTION_NAMES[action]||'',cx,cy);
}

function drawMassChart(){
  const c=document.getElementById('massChart');
  const ctx=c.getContext('2d'); const W=c.width, H=c.height;
  ctx.clearRect(0,0,W,H);
  if(massHistory.length<2) return;
  const maxM=Math.max(...massHistory,10);
  ctx.beginPath();
  massHistory.forEach((m,i)=>{
    const x=(i/(massHistory.length-1))*W;
    const y=H-(m/maxM)*(H-4)-2;
    i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);
  });
  ctx.strokeStyle='#58a6ff'; ctx.lineWidth=1.5; ctx.stroke();
  // Fill under line
  ctx.lineTo(W,H); ctx.lineTo(0,H); ctx.closePath();
  ctx.fillStyle='rgba(88,166,255,0.1)'; ctx.fill();
  // Max label
  ctx.fillStyle='#8b949e'; ctx.font='9px sans-serif';
  ctx.textAlign='right'; ctx.fillText(Math.round(maxM),W-2,10);
}

function drawRadar(threats, food){
  const c=document.getElementById('radar');
  const ctx=c.getContext('2d'); const W=c.width, H=c.height;
  const cx=W/2, cy=H/2, r=cx-6;
  ctx.clearRect(0,0,W,H);
  // Background
  ctx.beginPath(); ctx.arc(cx,cy,r,0,Math.PI*2);
  ctx.fillStyle='#0d1117'; ctx.fill();
  ctx.strokeStyle='#30363d'; ctx.lineWidth=1; ctx.stroke();
  // Range rings
  [0.33,0.66,1].forEach(f=>{
    ctx.beginPath(); ctx.arc(cx,cy,r*f,0,Math.PI*2);
    ctx.strokeStyle='#1c2128'; ctx.lineWidth=1; ctx.stroke();
  });
  // Player dot
  ctx.beginPath(); ctx.arc(cx,cy,5,0,Math.PI*2);
  ctx.fillStyle='#e6edf3'; ctx.fill();
  // Food dots
  (food||[]).forEach(f=>{
    const x=cx+f.dx*r, y=cy+f.dy*r;
    if(x<0||x>W||y<0||y>H) return;
    ctx.beginPath(); ctx.arc(x,y,2,0,Math.PI*2);
    ctx.fillStyle='#3fb950'; ctx.fill();
  });
  // Threat dots
  (threats||[]).forEach(t=>{
    const x=cx+t.dx*r, y=cy+t.dy*r;
    if(x<2||x>W-2||y<2||y>H-2) return;
    const sz=Math.min(Math.max(t.r/15,3),12);
    ctx.beginPath(); ctx.arc(x,y,sz,0,Math.PI*2);
    ctx.fillStyle='rgba(248,81,73,0.7)'; ctx.fill();
    ctx.strokeStyle='#f85149'; ctx.lineWidth=1; ctx.stroke();
  });
}

const ws=new WebSocket(`ws://${location.host}/ws`);
ws.onopen=()=>{sb.textContent='● Connected'; sb.style.color='#3fb950';};
ws.onclose=()=>{sb.textContent='○ Disconnected'; sb.style.color='#f85149';};
ws.onmessage=e=>{
  const d=JSON.parse(e.data);
  if(d.img){gi.src='data:image/jpeg;base64,'+d.img; ov.style.display='none';}
  if(d.status) sb.textContent='● '+d.status;
  if(d.phase!==undefined){
    const lbl=PHASE_LABELS[d.phase]||d.phase;
    const cls=PHASE_CLASS[d.phase]||'eval';
    document.getElementById('ph').innerHTML=`<span class="badge ${cls}">${lbl}</span>`;
    log.style.display=d.phase==='training'?'block':'none';
    if(d.phase==='training'){ov.style.display='flex'; ov.textContent='Training in progress…';}
    else if(d.phase==='eval'){ov.style.display='none';}
  }
  if(d.cycle!==undefined) document.getElementById('cy').textContent=d.cycle;
  if(d.tier_label!==undefined) document.getElementById('ti').textContent=d.tier_label;
  if(d.ep!==undefined) document.getElementById('ep').textContent=d.ep;
  if(d.step!==undefined) document.getElementById('st').textContent=d.step;
  if(d.mass!==undefined){
    document.getElementById('ma').textContent=d.mass;
    massHistory.push(d.mass);
    if(massHistory.length>MAX_MASS_PTS) massHistory.shift();
    drawMassChart();
  }
  if(d.closest_threat!==undefined)
    document.getElementById('ct').textContent=d.closest_threat===9999?'none':Math.round(d.closest_threat)+'px';
  if(d.avg_steps!==undefined) document.getElementById('as').textContent=Math.round(d.avg_steps);
  if(d.decision!==undefined) document.getElementById('de').textContent=d.decision;
  if(d.action!==undefined) drawCompass(d.action);
  if(d.radar_threats!==undefined||d.radar_food!==undefined)
    drawRadar(d.radar_threats||[], d.radar_food||[]);
  if(d.train_log){
    const line=document.createElement('div'); line.textContent=d.train_log;
    log.appendChild(line); log.scrollTop=log.scrollHeight;
  }
};
// Initial draw
drawCompass(undefined); drawRadar([],[]);
setInterval(()=>{if(ws.readyState===1)ws.send('ping');},5000);
</script>
</body>
</html>
"""


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    global _ARGS
    p = argparse.ArgumentParser(description="Autonomous agar.io training loop")
    p.add_argument("--model",         default="checkpoints/latest.pt")
    p.add_argument("--eval-episodes", type=int, default=3)
    p.add_argument("--train-steps",   type=int, default=500_000)
    p.add_argument("--loops",         type=int, default=0, help="0=forever")
    p.add_argument("--start-tier",    type=int, default=1)
    p.add_argument("--eval-only",        action="store_true")
    p.add_argument("--train-only",       action="store_true", help="Skip real-game eval, just train in sim continuously")
    p.add_argument("--force-self-play",  action="store_true", help="Always use self-play training")
    p.add_argument("--self-play-frac",   type=float, default=0.5, help="Fraction of bots using policy (default 0.5)")
    p.add_argument("--port",             type=int, default=7862)
    _ARGS = p.parse_args()
    print(f"[loop] Viewer → http://127.0.0.1:{_ARGS.port}")
    uvicorn.run(app, host="127.0.0.1", port=_ARGS.port, log_level="warning")


if __name__ == "__main__":
    main()
