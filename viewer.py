#!/usr/bin/env python3
"""
Live game viewer — watch the RL bot play the simulation in your browser.
Streams the full game state over WebSocket at ~12 FPS.

Run:  python3 viewer.py           → opens at http://127.0.0.1:7861
Then open that URL while training is running (or standalone).
"""

import asyncio
import json
import math
import sys
import time
import os
from pathlib import Path
from typing import Set

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

sys.path.insert(0, str(Path(__file__).parent))

PORT = int(os.environ.get("VIEWER_PORT", 7861))
app = FastAPI()

# ── shared state ──────────────────────────────────────────────────────────────
_clients: Set[WebSocket] = set()
_game_state: dict = {}


@app.get("/", response_class=HTMLResponse)
async def index():
    return _HTML


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    _clients.add(ws)
    try:
        while True:
            await ws.receive_text()   # keep alive / client pings
    except WebSocketDisconnect:
        _clients.discard(ws)


async def broadcast(payload: str):
    dead = set()
    for ws in list(_clients):
        try:
            await ws.send_text(payload)
        except Exception:
            dead.add(ws)
    _clients -= dead


# ── game loop ─────────────────────────────────────────────────────────────────

async def game_loop():
    from src.env.agario_sim import AgarIOEnv, mass_to_radius
    from src.agents.ppo import PPOAgent
    from src.env.agario_sim import OBS_DIM, N_ACTIONS
    import numpy as np
    import torch

    env = AgarIOEnv(map_size=3000, num_food=400, num_bots=8, max_steps=4000)
    agent = PPOAgent(obs_dim=OBS_DIM, action_dim=N_ACTIONS)

    model_path = Path("checkpoints/latest.pt")
    last_model_load = 0.0
    ep = 0
    fps_target = 12
    dt = 1.0 / fps_target

    obs, _ = env.reset(seed=0)
    total_reward = 0.0
    ep_start = time.time()

    while True:
        t0 = time.time()

        # Reload model periodically
        if time.time() - last_model_load > 15.0 and model_path.exists():
            try:
                agent.load(str(model_path))
                last_model_load = time.time()
            except Exception:
                pass

        # Agent acts
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            action_arr, _, _ = agent.act(obs_t)
            action = int(action_arr[0]) if hasattr(action_arr, '__len__') else int(action_arr)

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        # Build serialisable snapshot of game state
        pcs = [{"x": pc.x, "y": pc.y, "r": pc.r} for pc in env.player_cells]
        bots = [{"x": b.x, "y": b.y, "r": b.r,
                 "threat": b.mass > env._total_player_mass() * 1.1}
                for b in env.bots]

        # Send food as batched arrays for efficiency
        food_xs = env.food[:, 0].tolist() if len(env.food) else []
        food_ys = env.food[:, 1].tolist() if len(env.food) else []

        payload = json.dumps({
            "player": pcs,
            "bots": bots,
            "food_x": food_xs,
            "food_y": food_ys,
            "map": env.map_size,
            "mass": info.get("mass", 0.0),
            "reward": total_reward,
            "step": env.step_count,
            "ep": ep,
            "updates": agent.total_updates,
            "action": action,
        })

        if _clients:
            await broadcast(payload)

        if terminated or truncated:
            ep += 1
            ep_elapsed = time.time() - ep_start
            ep_start = time.time()
            obs, _ = env.reset()
            total_reward = 0.0

        # Throttle to ~fps_target
        elapsed = time.time() - t0
        await asyncio.sleep(max(0, dt - elapsed))


@app.on_event("startup")
async def startup():
    asyncio.create_task(game_loop())


# ── frontend ──────────────────────────────────────────────────────────────────

_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Agar.io RL — Live Game Viewer</title>
<style>
  body { margin:0; background:#111; display:flex; flex-direction:column; align-items:center; font-family:'Segoe UI',sans-serif; color:#eee; }
  h2 { margin:12px 0 4px; font-size:1.1rem; letter-spacing:.05em; color:#8b949e; }
  canvas { border:2px solid #30363d; border-radius:8px; }
  #hud { display:flex; gap:24px; margin:8px 0; font-size:.85rem; color:#8b949e; }
  #hud strong { color:#e6edf3; }
  #status { font-size:.75rem; color:#3fb950; margin-bottom:6px; }
</style>
</head>
<body>
<h2>🟢 Agar.io RL — Live Simulation</h2>
<div id="status">connecting…</div>
<canvas id="c" width="800" height="600"></canvas>
<div id="hud">
  <span>Episode: <strong id="hep">—</strong></span>
  <span>Step: <strong id="hst">—</strong></span>
  <span>Mass: <strong id="hma">—</strong></span>
  <span>Reward: <strong id="hre">—</strong></span>
  <span>Model updates: <strong id="hup">—</strong></span>
  <span>Action: <strong id="hac">—</strong></span>
</div>
<script>
const W=800, H=600;
const canvas=document.getElementById('c');
const ctx=canvas.getContext('2d');
const status=document.getElementById('status');

const ACTION_NAMES = [
  'N','NE','E','SE','S','SW','W','NW',
  'NNE','ENE','ESE','SSE','SSW','WSW','WNW','NNW',
  'SPLIT','EJECT'
];

let state = null;
let smoothX = null, smoothY = null;

const ws = new WebSocket(`ws://${location.host}/ws`);
ws.onopen = () => { status.textContent = '● live'; status.style.color='#3fb950'; };
ws.onclose = () => { status.textContent = '○ disconnected'; status.style.color='#f85149'; };
ws.onmessage = e => { state = JSON.parse(e.data); };

// Ping every 5s to keep alive
setInterval(() => { if (ws.readyState===1) ws.send('ping'); }, 5000);

function lerp(a, b, t) { return a + (b-a)*t; }

function draw() {
  requestAnimationFrame(draw);
  if (!state) {
    ctx.fillStyle='#111';
    ctx.fillRect(0,0,W,H);
    ctx.fillStyle='#444';
    ctx.font='16px sans-serif';
    ctx.textAlign='center';
    ctx.fillText('Waiting for game data…', W/2, H/2);
    return;
  }

  const { player, bots, food_x, food_y, map, mass, reward, step, ep, updates, action } = state;
  if (!player || !player.length) return;

  // Camera: center on player centroid, smooth
  let cx=0, cy=0, tm=0;
  for (const pc of player) { cx+=pc.x; cy+=pc.y; tm++; }
  cx/=tm; cy/=tm;

  if (smoothX===null) { smoothX=cx; smoothY=cy; }
  smoothX = lerp(smoothX, cx, 0.12);
  smoothY = lerp(smoothY, cy, 0.12);

  // Dynamic zoom based on player mass
  const zoom = Math.min(1.4, Math.max(0.3, 200.0 / Math.max(mass, 10)));
  const scale = Math.min(W, H) / (map * 0.3) * zoom;

  const wx = (wx) => (wx - smoothX) * scale + W/2;
  const wy = (wy) => (wy - smoothY) * scale + H/2;

  // Background
  ctx.fillStyle = '#0d1117';
  ctx.fillRect(0,0,W,H);

  // Grid
  ctx.strokeStyle = '#1a2030';
  ctx.lineWidth = 0.5;
  const gridSize = 200;
  const startX = Math.floor((smoothX - W/scale/2) / gridSize) * gridSize;
  const startY = Math.floor((smoothY - H/scale/2) / gridSize) * gridSize;
  for (let gx=startX; gx < smoothX+W/scale; gx+=gridSize) {
    ctx.beginPath(); ctx.moveTo(wx(gx),0); ctx.lineTo(wx(gx),H); ctx.stroke();
  }
  for (let gy=startY; gy < smoothY+H/scale; gy+=gridSize) {
    ctx.beginPath(); ctx.moveTo(0,wy(gy)); ctx.lineTo(W,wy(gy)); ctx.stroke();
  }

  // Map border
  ctx.strokeStyle='#30363d';
  ctx.lineWidth=2;
  ctx.strokeRect(wx(0), wy(0), map*scale, map*scale);

  // Food
  ctx.fillStyle='#2ea043';
  for (let i=0;i<food_x.length;i++) {
    const sx=wx(food_x[i]), sy=wy(food_y[i]);
    if (sx<-10||sx>W+10||sy<-10||sy>H+10) continue;
    ctx.beginPath();
    ctx.arc(sx,sy,Math.max(2,2*scale),0,Math.PI*2);
    ctx.fill();
  }

  // Bots
  for (const bot of bots) {
    const sx=wx(bot.x), sy=wy(bot.y);
    const sr=Math.max(3, bot.r*scale);
    if (sx+sr<0||sx-sr>W||sy+sr<0||sy-sr>H) continue;
    ctx.beginPath();
    ctx.arc(sx,sy,sr,0,Math.PI*2);
    ctx.fillStyle = bot.threat ? 'rgba(248,81,73,0.85)' : 'rgba(210,153,34,0.85)';
    ctx.fill();
    ctx.strokeStyle = bot.threat ? '#f85149' : '#d29922';
    ctx.lineWidth=1.5;
    ctx.stroke();
  }

  // Player cells
  for (const pc of player) {
    const sx=wx(pc.x), sy=wy(pc.y);
    const sr=Math.max(5, pc.r*scale);

    // Glow
    const grd=ctx.createRadialGradient(sx,sy,sr*0.3,sx,sy,sr*1.1);
    grd.addColorStop(0,'rgba(88,166,255,0.9)');
    grd.addColorStop(1,'rgba(88,166,255,0.1)');
    ctx.beginPath();
    ctx.arc(sx,sy,sr,0,Math.PI*2);
    ctx.fillStyle=grd;
    ctx.fill();
    ctx.strokeStyle='#79c0ff';
    ctx.lineWidth=2;
    ctx.stroke();

    // Mass label
    if (sr > 15) {
      ctx.fillStyle='#e6edf3';
      ctx.font=`bold ${Math.min(16,sr*0.5)}px sans-serif`;
      ctx.textAlign='center';
      ctx.textBaseline='middle';
      ctx.fillText(mass.toFixed(0), sx, sy);
    }
  }

  // HUD
  document.getElementById('hep').textContent = ep;
  document.getElementById('hst').textContent = step;
  document.getElementById('hma').textContent = mass.toFixed(1);
  document.getElementById('hre').textContent = reward.toFixed(2);
  document.getElementById('hup').textContent = updates;
  document.getElementById('hac').textContent = ACTION_NAMES[action] ?? action;
}

draw();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--host", default="127.0.0.1")
    args = p.parse_args()
    print(f"Live viewer → http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
