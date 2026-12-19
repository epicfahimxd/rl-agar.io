#!/usr/bin/env python3
"""
Watch the RL bot play the REAL agar.io website, streamed to your browser.

Opens a headless Playwright browser, navigates to agar.io, handles the ad,
enters the game, and streams live JPEG screenshots to a web viewer.

Usage:
    python3 watch_live.py                        # starts viewer at port 7862
    python3 watch_live.py --model checkpoints/latest.pt
    python3 watch_live.py --greedy
    python3 watch_live.py --port 7862

Then open  http://127.0.0.1:7862  in your browser.
"""

import argparse
import asyncio
import base64
import json
import math
import os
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

PORT = int(os.environ.get("WATCH_PORT", 7862))
app = FastAPI()

_clients: Set[WebSocket] = set()
_latest: dict = {}
_GLOBAL_ARGS = None


# ── API ───────────────────────────────────────────────────────────────────────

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
    global _clients
    _latest.update(payload)
    msg = json.dumps(payload)
    dead = set()
    for ws in list(_clients):
        try:
            await ws.send_text(msg)
        except Exception:
            dead.add(ws)
    _clients -= dead


# ── CV state extraction ───────────────────────────────────────────────────────

def cv_extract_state(png_bytes: bytes) -> dict | None:
    """
    Extract game state from a screenshot using OpenCV circle detection.
    Player's cell is assumed to be near the screen center (agar.io keeps it centred).
    Returns a state dict compatible with _state_to_obs().
    """
    import cv2

    arr = np.frombuffer(png_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None

    # Crop off the ad banner at the bottom
    img = img[:int(H * 0.88), :]
    ih, iw = img.shape[:2]
    cx, cy = iw // 2, ih // 2

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 2)

    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=12,
        param1=60, param2=20, minRadius=3, maxRadius=250,
    )

    player_cells = []
    food = []
    enemies = []

    if circles is not None:
        circles = np.round(circles[0]).astype(int)

        # Player cell: largest circle within 150px of screen centre
        best_player_r = 0
        for (x, y, r) in circles:
            dist = math.hypot(x - cx, y - cy)
            if dist < 150 and r > best_player_r:
                best_player_r = r

        for (x, y, r) in circles:
            dist_to_center = math.hypot(x - cx, y - cy)
            if r == best_player_r and dist_to_center < 150:
                # This is (one of) our cells — treat its screen position as the reference
                # For state extraction, the player centroid IS the screen centre
                player_cells.append({"x": float(cx), "y": float(cy), "r": float(r)})
            elif r < 10:
                food.append({"x": float(x), "y": float(y), "r": float(r)})
            else:
                enemies.append({"x": float(x), "y": float(y), "r": float(r)})

    if not player_cells:
        # Default: assume we're at centre with starting mass
        player_cells = [{"x": float(cx), "y": float(cy), "r": 10.0}]

    return {
        "player_cells": player_cells,
        "food": food,
        "enemies": enemies,
        "viruses": [],
        "width": iw,
        "height": ih,
        "source": "cv",
    }


# ── Bot loop ──────────────────────────────────────────────────────────────────

async def bot_loop(args):
    from playwright.async_api import async_playwright

    # Load agent
    agent = PPOAgent(obs_dim=OBS_DIM, action_dim=N_ACTIONS)
    model_path = Path(args.model)
    if model_path.exists():
        agent.load(str(model_path))
        print(f"[bot] Model loaded (updates={agent.total_updates})")
    else:
        print(f"[bot] No model found — using random policy")

    last_reload = time.time()
    ep = 0

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            headless=True,
            args=[
                "--no-sandbox",
                "--disable-setuid-sandbox",
                "--disable-blink-features=AutomationControlled",
            ],
        )

        while True:  # episode loop
            ep += 1
            await push({"status": f"Episode {ep}: opening agar.io…", "ep": ep, "step": 0, "mass": 0})
            print(f"\n[bot] Episode {ep}")

            ctx = await browser.new_context(
                viewport={"width": W, "height": H},
                user_agent=UA,
            )
            page = await ctx.new_page()

            # ── Block ads & trackers ─────────────────────────────────────────
            AD_PATTERNS = [
                "*://*.doubleclick.net/**", "*://*.googlesyndication.com/**",
                "*://*.googletagmanager.com/**", "*://*.googletagservices.com/**",
                "*://*.google-analytics.com/**", "*://*.adnxs.com/**",
                "*://*.adsrvr.org/**", "*://*.advertising.com/**",
                "*://*.adbrite.com/**", "*://*.adform.net/**",
                "*://*.adroll.com/**", "*://*.moatads.com/**",
                "*://*.outbrain.com/**", "*://*.taboola.com/**",
                "*://*.ads.yahoo.com/**", "*://*.amazon-adsystem.com/**",
                "*://*.scorecardresearch.com/**", "*://*.quantserve.com/**",
                "*://*.rubiconproject.com/**", "*://*.pubmatic.com/**",
                "*://*.openx.net/**", "*://*.casalemedia.com/**",
                "*://*.criteo.com/**", "*://*.creativecdn.com/**",
                "*://*.serving-sys.com/**", "*://*.unity3d.com/ads/**",
                "*://*.unityads.unity3d.com/**",
            ]
            async def _block_ads(route):
                await route.abort()
            for pattern in AD_PATTERNS:
                await page.route(pattern, _block_ads)
            print("[bot] Ad blocker active")

            # ── Load agar.io ────────────────────────────────────────────────
            try:
                await page.goto("https://agar.io", wait_until="domcontentloaded", timeout=30000)
            except Exception as e:
                print(f"[bot] Load error: {e}")
                await ctx.close()
                await asyncio.sleep(5)
                continue

            # Wait for page to settle and handle any redirects
            await asyncio.sleep(3)

            # Check page didn't crash / redirect away
            try:
                current_url = page.url
                print(f"[bot] Page URL: {current_url}")
            except Exception:
                print("[bot] Page crashed on load, retrying…")
                await ctx.close()
                await asyncio.sleep(3)
                continue

            try:
                await page.evaluate(_INJECT_JS)
            except Exception:
                pass

            # ── Enter nickname and click Play (retry loop) ───────────────────
            in_game = False
            for attempt in range(8):
                try:
                    # Fill nickname
                    try:
                        await page.click('input[placeholder="Nick"]', timeout=3000)
                        await page.fill('input[placeholder="Nick"]', args.nickname)
                    except Exception:
                        try:
                            await page.fill("input", args.nickname)
                        except Exception:
                            pass

                    # Click Play button (try multiple selectors)
                    clicked = False
                    for sel in ['button:has-text("Play")', 'input[type="button"]',
                                '#play-btn', '.play-btn', 'button.btn']:
                        try:
                            await page.click(sel, timeout=2000)
                            print(f"[bot] Clicked Play (selector: {sel})")
                            clicked = True
                            break
                        except Exception:
                            pass
                    if not clicked:
                        await page.keyboard.press("Enter")
                        print("[bot] Pressed Enter to play")

                    # Wait up to 6s for JS injection to confirm player cells
                    # (canvas alone isn't reliable — homescreen also has canvas)
                    for _ in range(6):
                        await asyncio.sleep(1)
                        try:
                            raw = await page.evaluate(
                                "window.__rl_get_state ? window.__rl_get_state() : null")
                            if raw:
                                s = json.loads(raw)
                                if s.get("ready") and s.get("player_cells"):
                                    print("[bot] Player cells detected — in game!")
                                    in_game = True
                                    break
                        except Exception:
                            pass

                    if in_game:
                        break

                    print(f"[bot] Still on homescreen, retrying… (attempt {attempt+1}/8)")
                    try:
                        ss = await page.screenshot(type="jpeg", quality=60)
                        await push({"img": base64.b64encode(ss).decode(),
                                    "status": f"Trying to enter game… (attempt {attempt+1})",
                                    "ep": ep, "step": 0, "mass": 0})
                    except Exception:
                        pass
                    await asyncio.sleep(2)
                except Exception as e:
                    print(f"[bot] Play attempt error: {e}")
                    await asyncio.sleep(2)

            if not in_game:
                print("[bot] Could not enter game after 8 attempts, retrying episode…")
                await ctx.close()
                await asyncio.sleep(3)
                continue

            # ── Wait for any post-play ad (up to 30 s) ───────────────────────
            print("[bot] Waiting for any ad to finish…")
            await push({"status": "Waiting for ad…", "ep": ep})
            ad_start = time.time()
            while time.time() - ad_start < 30:
                try:
                    _ = page.url
                except Exception:
                    break

                try:
                    skip = await page.query_selector('[class*="skip"],[id*="skip"],[id*="Skip"],[class*="Skip"]')
                    if skip and await skip.is_visible():
                        await skip.click()
                        print("[bot] Skipped ad")
                        await asyncio.sleep(1)
                        break
                except Exception:
                    pass

                # If canvas still visible we're good, no ad
                try:
                    canvas = await page.query_selector("canvas")
                    if canvas and await canvas.is_visible():
                        break
                except Exception:
                    pass

                try:
                    ss = await page.screenshot(type="jpeg", quality=60)
                    await push({"img": base64.b64encode(ss).decode(),
                                "status": f"Ad playing… ({int(time.time()-ad_start)}s)",
                                "ep": ep, "step": 0, "mass": 0})
                except Exception:
                    pass
                await asyncio.sleep(1.5)

            await asyncio.sleep(1)

            # ── Re-inject after all navigation ──────────────────────────────
            try:
                await page.evaluate(_INJECT_JS)
            except Exception:
                pass

            # ── Game loop ────────────────────────────────────────────────────
            print("[bot] In game — playing…")
            await push({"status": "Playing!", "ep": ep})
            try:
                _ = page.url  # confirm page is alive before entering game loop
            except Exception:
                print("[bot] Page not alive before game loop, retrying…")
                await ctx.close()
                await asyncio.sleep(2)
                continue

            prev_mass = 10.0
            trail = Trail()
            step = 0
            dead_frames = 0
            smooth_x, smooth_y = W // 2, H // 2

            while True:
                step += 1

                # Check page is still alive
                try:
                    _ = page.url
                except Exception:
                    print(f"[bot] Page closed mid-game at step {step}, ending episode")
                    break

                # Reload model periodically
                if time.time() - last_reload > 20.0 and model_path.exists():
                    try:
                        agent.load(str(model_path))
                        last_reload = time.time()
                        print(f"  [bot] Reloaded model (updates={agent.total_updates})")
                    except Exception:
                        pass

                # ── Screenshot ───────────────────────────────────────────────
                try:
                    png_bytes = await page.screenshot(type="jpeg", quality=70)
                except Exception:
                    await asyncio.sleep(args.step_delay)
                    continue

                # ── State extraction: JS first, CV fallback ──────────────────
                state = None
                try:
                    raw = await page.evaluate(
                        "window.__rl_get_state ? window.__rl_get_state() : null"
                    )
                    if raw:
                        s = json.loads(raw)
                        if s.get("ready") and s.get("player_cells"):
                            s["width"] = W
                            s["height"] = H
                            state = s
                except Exception:
                    pass

                if state is None:
                    state = cv_extract_state(png_bytes)

                if state is None:
                    await asyncio.sleep(args.step_delay)
                    continue

                # ── Build observation & choose action ─────────────────────────
                obs = _state_to_obs(state, prev_mass, trail,
                                old_sight=agent.trained_inputs < OBS_DIM)
                obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    # Always greedy — argmax gives clean decisive movement
                    action = int(agent.act_greedy(obs_t)[0])

                # ── Apply action with smooth mouse movement ───────────────────
                try:
                    if action < N_DIR:
                        dx, dy = DIR_VECTORS[action]
                        trail.add(dx, dy)
                        target_x = W / 2 + dx * 200
                        target_y = H / 2 + dy * 200
                        smooth_x = smooth_x + (target_x - smooth_x) * 0.5
                        smooth_y = smooth_y + (target_y - smooth_y) * 0.5
                        await page.mouse.move(int(smooth_x), int(smooth_y))
                    elif action == N_DIR:
                        await page.keyboard.press("Space")
                    elif action == N_DIR + 1:
                        await page.keyboard.press("w")
                except Exception:
                    pass

                # ── Compute mass ──────────────────────────────────────────────
                pcs = state.get("player_cells", [])
                cur_mass = max(
                    sum(math.pow(pc.get("r", 10) / 10.0, 2) for pc in pcs) if pcs else 0.0,
                    0.0,
                )

                # ── Stream screenshot to browser ──────────────────────────────
                await push({
                    "img": base64.b64encode(png_bytes).decode(),
                    "ep": ep,
                    "step": step,
                    "mass": round(cur_mass, 1),
                    "action": int(action),
                    "updates": agent.total_updates,
                    "source": state.get("source", "?"),
                    "status": "playing",
                })

                # ── Death detection: only count VISIBLE Continue button ────────
                try:
                    cont = await page.query_selector('button:has-text("Continue")')
                    # Only count it if the button is actually visible on screen
                    if cont and await cont.is_visible():
                        dead_frames += 1
                        if dead_frames >= 3:
                            print(f"[bot] Ep {ep} ended at step {step} (mass={cur_mass:.1f})")
                            await cont.click()
                            await asyncio.sleep(1.5)
                            break
                    else:
                        dead_frames = 0
                except Exception:
                    dead_frames = 0

                prev_mass = max(cur_mass, 1.0)
                await asyncio.sleep(args.step_delay)

            await ctx.close()
            await asyncio.sleep(1.5)

        await browser.close()


@app.on_event("startup")
async def _startup():
    asyncio.create_task(_safe_bot_loop())


async def _safe_bot_loop():
    global _GLOBAL_ARGS
    try:
        await bot_loop(_GLOBAL_ARGS)
    except Exception as e:
        print(f"[bot] Fatal error: {e}")
        import traceback; traceback.print_exc()


# ── Frontend HTML ─────────────────────────────────────────────────────────────

_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Agar.io RL Bot — Live Real Game</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:#0d1117;color:#e6edf3;font-family:'Segoe UI',system-ui,sans-serif;
       display:flex;flex-direction:column;align-items:center;padding:16px 8px;}
  h2{font-size:1rem;color:#8b949e;margin-bottom:6px;letter-spacing:.05em;text-align:center}
  #sb{font-size:.8rem;margin-bottom:6px;height:1.3em;color:#3fb950}
  #gf{position:relative;width:100%;max-width:1280px;border:2px solid #30363d;border-radius:8px;overflow:hidden;background:#0d1117;aspect-ratio:16/9}
  #gi{width:100%;height:100%;object-fit:cover;display:block}
  #ov{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;background:rgba(0,0,0,.7);font-size:1.1rem;color:#8b949e}
  #hud{display:flex;gap:16px;margin-top:8px;font-size:.8rem;color:#8b949e;flex-wrap:wrap;justify-content:center}
  #hud b{color:#e6edf3}
  .dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:#3fb950;margin-right:5px;animation:p 1s infinite}
  @keyframes p{0%,100%{opacity:1}50%{opacity:.3}}
</style>
</head>
<body>
<h2><span class="dot"></span>Agar.io RL Bot — Playing on Real agar.io</h2>
<div id="sb">Connecting to server…</div>
<div id="gf">
  <img id="gi" src="" alt="">
  <div id="ov">Waiting for first frame…</div>
</div>
<div id="hud">
  <span>Episode: <b id="ep">—</b></span>
  <span>Step: <b id="st">—</b></span>
  <span>Mass: <b id="ma">—</b></span>
  <span>Model updates: <b id="up">—</b></span>
  <span>State: <b id="so">—</b></span>
</div>
<script>
const ACTION_NAMES=['N','NE','E','SE','S','SW','W','NW','NNE','ENE','ESE','SSE','SSW','WSW','WNW','NNW','SPLIT','EJECT'];
const gi=document.getElementById('gi'), ov=document.getElementById('ov'), sb=document.getElementById('sb');
const ws=new WebSocket(`ws://${location.host}/ws`);
ws.onopen=()=>{sb.textContent='● Connected'; sb.style.color='#3fb950';};
ws.onclose=()=>{sb.textContent='○ Disconnected'; sb.style.color='#f85149';};
ws.onmessage=e=>{
  const d=JSON.parse(e.data);
  if(d.img){gi.src='data:image/jpeg;base64,'+d.img; ov.style.display='none';}
  sb.textContent='● '+(d.status||'playing')+(d.ep?' · ep '+d.ep:'');
  if(d.ep!==undefined) document.getElementById('ep').textContent=d.ep;
  if(d.step!==undefined) document.getElementById('st').textContent=d.step;
  if(d.mass!==undefined) document.getElementById('ma').textContent=d.mass;
  if(d.updates!==undefined) document.getElementById('up').textContent=d.updates;
  if(d.source!==undefined) document.getElementById('so').textContent=d.source;
};
setInterval(()=>{if(ws.readyState===1)ws.send('ping');},5000);
</script>
</body>
</html>
"""


def main():
    global _GLOBAL_ARGS
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="checkpoints/latest.pt")
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--step-delay", type=float, default=0.10)
    p.add_argument("--nickname", default="TheBlobOfDoom")
    p.add_argument("--port", type=int, default=PORT)
    args = p.parse_args()
    _GLOBAL_ARGS = args
    print(f"[watch] Starting — viewer at http://127.0.0.1:{args.port}")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
