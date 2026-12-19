#!/usr/bin/env python3
"""
Live game viewer — watch the RL bot play the simulation in your browser.
Streams every physics tick (60 per second) over WebSocket for smooth motion.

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
MODEL = "checkpoints/latest.pt"
LOGS = "logs"
ENV_ARGS = {}  # simulator settings, filled in from the command line
OPPONENTS = []  # trained agents some bots play as (--opponent)
MIX = 0.3       # share of bots that do
app = FastAPI()

# ── shared state ──────────────────────────────────────────────────────────────
_clients: Set[WebSocket] = set()
_game_state: dict = {}


@app.get("/", response_class=HTMLResponse)
async def index():
    return _HTML


@app.get("/metrics")
async def metrics():
    """Training stats of the current run, from the log train.py writes."""
    path = Path(LOGS) / "metrics.jsonl"
    if not path.exists():
        return {"rows": []}
    rows = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue  # half-written last line
        if rows and row["step"] <= rows[-1]["step"]:
            rows = []  # the step count restarted: a new run began
        rows.append(row)
    return {"rows": rows[-300:], "age": time.time() - path.stat().st_mtime}


@app.get("/changes")
async def changes():
    """Newest entries of the "Changes" section in tom_log.md, so log and board agree."""
    path = Path(__file__).parent / "tom_log.md"
    if not path.exists():
        return []
    section = path.read_text().partition("\n## Changes\n")[2].partition("\n## ")[0]
    return [line[2:] for line in section.splitlines() if line.startswith("- ")][:6]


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
    _clients.difference_update(dead)


# ── game loop ─────────────────────────────────────────────────────────────────

async def game_loop():
    from src.env.agario_sim import AgarIOEnv, TICK_DT, TICKS_PER_DECISION, mass_to_radius
    from src.agents.ppo import PPOAgent
    from src.env.agario_sim import (OBS_DIM, N_ACTIONS, N_FOOD_OBS, N_THREAT_OBS,
                                    N_TARGET_OBS, N_VIRUS_OBS, VIRUS_MASS, TURN_ZONES,
                                    TURN_WINDOW, N_DIR, EAT_RATIO, camera_zoom, view_half_size, sight_for)
    import copy
    import numpy as np
    import torch

    env = AgarIOEnv(max_steps=4000, **ENV_ARGS)
    from src.env.agario_sim import PolicyBot

    def mix_opponents():
        """Trained agents playing as bots, as in this agent's training. Reloaded every game."""
        loaded = []
        for path in OPPONENTS:
            try:
                bot = PPOAgent(obs_dim=OBS_DIM, action_dim=N_ACTIONS)
                bot.load(path)
                loaded.append(bot)
            except Exception:
                pass  # mid-copy: left out this game
        env.self_play_agent, env.self_play_frac = loaded or None, MIX if loaded else 1.0

    mix_opponents()
    agent = PPOAgent(obs_dim=OBS_DIM, action_dim=N_ACTIONS)

    model_path = Path(MODEL)
    last_model_load = 0.0
    ep = 0
    dt = TICK_DT * TICKS_PER_DECISION  # real time covered by one env step

    # Record blob positions at every physics tick so the browser can play them back
    frames = []

    def record(e):
        frames.append({
            "player": [{"x": pc.x, "y": pc.y, "r": pc.r} for pc in e.player_cells],
            "bots": [{"x": c.x, "y": c.y, "r": c.r, "kind": e.relation(c), "agent": isinstance(b, PolicyBot)}
                     for b in e.bots for c in b.cells],
            "boss": [{"x": c.x, "y": c.y, "r": c.r, "mass": c.mass, "chasing": e.boss.chasing,
                      "edible": max((p.mass for p in e.player_cells), default=0) > c.mass * EAT_RATIO}
                     for c in (e.boss.cells if e.boss else [])],
            "ejected": [{"x": b.x, "y": b.y, "r": b.r} for b in e.ejected],
            "viruses": e.viruses.tolist(),
        })

    env.on_tick = record

    def action_probs(network, obs_t, even):
        """Chances actually used in training: learned, plus the even share."""
        learned = torch.softmax(network.actor(network.trunk(obs_t))[0], dim=-1)
        return (1 - even) * learned + even / len(learned)

    def what_it_sees(obs, small_r, big_r, half_w):
        """Decode the network's input back into [kind, dx, dy, radius], in half screen widths."""
        out, i = [], 5
        for kind, n in (("food", N_FOOD_OBS), ("threat", N_THREAT_OBS),
                        ("prey", N_TARGET_OBS), ("virus", N_VIRUS_OBS)):
            for dx, dy, third in obs[i:i + n * 3].reshape(n, 3).tolist():
                if dx == dy == third == 0:
                    continue  # empty slot
                r = {"food": 15.0, "virus": mass_to_radius(VIRUS_MASS),
                     "threat": small_r * math.sqrt(third * 10),  # its mass / our smallest piece / 10
                     "prey": big_r * math.sqrt(third)}[kind]
                out.append([kind, round(dx, 3), round(dy, 3), round(r / half_w, 3)])
            i += n * 3
        return out

    def direction():
        """Share of recent headings in each of the 16 zones around the newest one.

        Zones 0-7 run clockwise from straight ahead to straight back, 8-15 the other side.
        """
        past = env.player.trail.past
        share = np.zeros(16)
        if len(past) > 1:
            hx, hy = past[-1]
            old = past[:-1]
            side = np.degrees(np.arctan2(hx * old[:, 1] - hy * old[:, 0], old @ past[-1]))
            zone = np.minimum((np.abs(side) + 1e-3) // 22.5, 7).astype(int)
            share = np.bincount(zone + 8 * (side < 0), minlength=16) / len(old)
        return {
            "zones": TURN_ZONES.tolist(), "share": share.round(3).tolist(),
            "heading": past[-1].tolist() if len(past) else None,
            "straight": float(np.hypot(*past.mean(axis=0))) if len(past) else 0.0,
            "secs": round(TURN_WINDOW * dt),
            "now": turn_now, "total": turn_total,
        }

    turn_now = turn_total = 0.0
    previous = None  # the network before the latest update, for comparison
    previous_even = 0.0

    obs, _ = env.reset(seed=0)
    total_reward = 0.0
    ep_start = time.time()

    next_step = time.perf_counter()
    while True:

        # Reload model periodically
        if time.time() - last_model_load > 5.0 and model_path.exists():
            try:
                old, old_updates = copy.deepcopy(agent.network), agent.total_updates
                old_even = agent.loaded_even_mix
                agent.load(str(model_path))
                if env.view_range != sight_for(agent):  # older models saw a fixed circle
                    env.view_range = sight_for(agent)
                    obs = env._get_obs()
                if last_model_load and agent.total_updates != old_updates:
                    previous, previous_even = old, old_even
                last_model_load = time.time()
            except Exception:
                pass

        # Agent acts
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            probs = action_probs(agent.network, obs_t, agent.loaded_even_mix)
            old_probs = action_probs(previous, obs_t, previous_even).tolist() if previous else None
            value = float(agent.network.get_value(obs_t))
            action = int(torch.multinomial(probs, 1))  # sampled, as in training
        own_r = mass_to_radius(env.player.mass)
        circle = env.view_range is not None
        half_w, half_h = ((env.view_range,) * 2 if circle
                          else view_half_size(camera_zoom(env.player_cells)))
        sx, sy = env.player.centroid()
        mind = {
            "probs": probs.tolist(), "old": old_probs, "value": value,
            "even": agent.loaded_even_mix,
            "sees": what_it_sees(obs, min(c.r for c in env.player_cells), max(c.r for c in env.player_cells), half_w), "own_r": own_r / half_w,
            "sight": {"x": sx, "y": sy, "w": half_w, "h": half_h, "circle": circle},
            "walls": obs[1:5].tolist(),
            "pellets": [] if circle else obs[-1 - N_DIR:-1].tolist(),
        }

        frames.clear()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        turn_now = info["turn_reward"]
        turn_total += turn_now

        # Send food as batched arrays for efficiency
        food_xs = env.food[:, 0].tolist() if len(env.food) else []
        food_ys = env.food[:, 1].tolist() if len(env.food) else []

        payload = json.dumps({
            "frames": frames,
            "food_x": food_xs,
            "food_y": food_ys,
            # Pellets are drawn 15 units in radius, as measured in real agar.io
            "food_r": [15.0 if m <= 1 else mass_to_radius(m) for m in env.food[:, 2]],
            "map": env.map_size,
            "mass": info.get("mass", 0.0),
            "reward": total_reward,
            "step": env.step_count,
            "ep": ep,
            "updates": agent.total_updates,
            "action": action,
            "mind": mind,
            "dir": direction(),
            "bossInfo": {"beaten_bots": info["bots_beaten"], "bots": env.num_bots,
                         "needs": env.boss_needs, "state": info["boss"], "mass": env.boss_mass,
                         "practice": bool(info["practice"]), "on": env.boss_enabled},
        })

        if _clients:
            await broadcast(payload)

        if terminated or truncated:
            ep += 1
            ep_elapsed = time.time() - ep_start
            ep_start = time.time()
            mix_opponents()
            obs, _ = env.reset()
            total_reward = turn_total = 0.0

        # Keep real-time pace without accumulating drift
        next_step = max(next_step + dt, time.perf_counter() - dt)
        await asyncio.sleep(max(0, next_step - time.perf_counter()))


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
  body { margin:0; background:#111; overflow:hidden; font-family:'Segoe UI',sans-serif; color:#eee; }
  canvas { display:block; position:fixed; inset:0; width:100vw; height:100vh; }
  #hud { position:fixed; top:12px; left:12px; display:flex; flex-wrap:wrap; gap:6px 20px; padding:8px 14px;
         background:rgba(13,17,23,.8); border:1px solid #30363d; border-radius:8px; font-size:.85rem; color:#8b949e; pointer-events:none; }
  #hud strong { color:#e6edf3; }
  #status { color:#3fb950; }
  #panel { position:fixed; top:0; right:0; bottom:0; width:320px; box-sizing:border-box; padding:12px 16px; overflow:auto;
           background:rgba(13,17,23,.92); border-left:1px solid #30363d; font-size:.8rem; color:#8b949e; }
  #panel h3 { margin:0 0 6px; font-size:.85rem; font-weight:600; color:#e6edf3; }
  #panel strong { color:#e6edf3; font-weight:600; }
  #panel canvas { position:static; width:288px; }
  #radar { height:162px; }
  .legend { display:flex; flex-wrap:wrap; gap:2px 12px; margin:4px 0 8px; font-size:.72rem; }
  .legend i { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:4px; }
  .bar { display:grid; grid-template-columns:52px 1fr 46px; gap:8px; align-items:center; margin:3px 0; }
  .bar div { height:8px; background:#21262d; border-radius:4px; overflow:hidden; }
  .bar div b { display:block; height:100%; background:#58a6ff; }
  .bar span:last-child { text-align:right; color:#e6edf3; font-variant-numeric:tabular-nums; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:3px 16px; margin:6px 0; font-variant-numeric:tabular-nums; }
  .grid span { display:flex; justify-content:space-between; }
  #visited { height:150px; width:150px !important; flex:none; }
  #changes { margin:0; padding-left:16px; } #changes li { margin:3px 0; }
  .spark { height:34px; margin:2px 0 6px; }
  hr { border:0; border-top:1px solid #30363d; margin:12px 0; }
  body.nopanel #panel { display:none; }
  body.small #hud, body.small #help { display:none; }
  #help { position:fixed; bottom:10px; left:14px; font-size:.75rem; color:#8b949e; pointer-events:none; }
</style>
</head>
<body>
<canvas id="c"></canvas>
<div id="hud">
  <span id="status">connecting…</span>
  <span>Episode: <strong id="hep">—</strong></span>
  <span>Step: <strong id="hst">—</strong></span>
  <span>Mass: <strong id="hma">—</strong></span>
  <span>Reward: <strong id="hre">—</strong></span>
  <span>Model updates: <strong id="hup">—</strong></span>
  <span>Action: <strong id="hac">—</strong></span>
</div>
<div id="help">Scroll to zoom · double-click to reset · F for full screen · P to hide the panel</div>
<div id="panel">
  <h3>What it sees, and where it wants to go</h3>
  <canvas id="radar"></canvas>
  <div class="legend">
    <span><i style="background:#58a6ff"></i>chance of each direction</span>
    <span><i style="background:none;border:1px solid #fff;box-sizing:border-box"></i>before last update</span>
    <span><i style="background:#f85149"></i>threat</span>
    <span><i style="background:#d29922"></i>prey</span>
    <span><i style="background:#2ea043"></i>pellet</span>
    <span><i style="background:#33ff33"></i>virus</span>
    <span><i style="background:none;border:1px dashed #efefef;box-sizing:border-box"></i>trained agent as a bot</span>
  </div>
  <div style="font-size:.72rem;margin-bottom:8px"><span id="sight">—</span></div>
  <div id="bars"></div>
  <div class="grid">
    <span>Certainty <strong id="mcert">—</strong></span>
    <span>Expected reward <strong id="mval">—</strong></span>
  </div>
  <div style="margin-top:8px">Sampling: <strong id="mlearn">—</strong> learned, <strong id="meven">—</strong> even</div>
  <div class="bar" style="grid-template-columns:1fr"><div style="background:#d29922"><b id="mmix" style="width:100%"></b></div></div>
  <div style="font-size:.72rem;margin-bottom:6px">Blue is the learned share and yellow is the even share, also the dashed circle above.</div>
  <div>Last update changed this choice by <strong id="mdelta">—</strong></div>
  <hr>
  <h3>Direction reward</h3>
  <div style="display:flex;gap:14px">
    <canvas id="visited"></canvas>
    <div style="line-height:1.7">
      Now <strong id="dnow">—</strong><br>This game <strong id="dtot">—</strong><br>
      Straightness, last <span class="secs">5</span> s <strong id="dstr">—</strong><br>Map visited <strong id="dmap">—</strong>
    </div>
  </div>
  <div class="legend">
    <span><i style="background:#3fb950"></i>rewarded</span>
    <span><i style="background:#8b949e"></i>nothing</span>
    <span><i style="background:#d29922"></i>slight penalty</span>
    <span><i style="background:#f85149"></i>penalty</span>
  </div>
  <div>Ring around the blob: centred on its current heading, brighter where more of its last <span class="secs">5</span> s of headings lie.</div>
  <hr>
  <h3>Final boss <span id="bstate" style="font-weight:400;color:#8b949e"></span></h3>
  <div class="bar" style="grid-template-columns:1fr 70px"><div><b id="bbar" style="width:0;background:#bc8cff"></b></div><span id="bcount">—</span></div>
  <div class="grid">
    <span>Boss mass <strong id="bmass">—</strong></span><span>Needed to eat it <strong id="bneed">—</strong></span>
    <span>Reached in <strong id="bseen">—</strong></span><span>Fights won <strong id="bwon">—</strong></span>
    <span>Practice won <strong id="bprac">—</strong></span><span>Bots eaten <strong id="bbots">—</strong></span>
    <span>Splits per game <strong id="bspl">—</strong></span><span>Led to a kill <strong id="bhit">—</strong></span>
  </div>
  <hr>
  <h3>Training <span id="tstate" style="font-weight:400;color:#8b949e"></span></h3>
  <div class="bar" style="grid-template-columns:1fr 46px"><div><b id="tbar" style="width:0"></b></div><span id="tpct">—</span></div>
  <div class="grid">
    <span>step <strong id="tstep">—</strong></span><span>ETA <strong id="teta">—</strong></span>
    <span>sps <strong id="tsps">—</strong></span><span>ep_r <strong id="trew">—</strong></span>
    <span>pg <strong id="tpg">—</strong></span><span>vf <strong id="tvf">—</strong></span>
    <span>ent <strong id="tent">—</strong></span><span>kl <strong id="tkl">—</strong></span>
  </div>
  <div>Survival, steps: <strong id="slen">—</strong></div><canvas class="spark" id="clen"></canvas>
  <div>Reward per game: <strong id="srew">—</strong></div><canvas class="spark" id="crew"></canvas>
  <div>Randomness (ent): <strong id="sent">—</strong></div><canvas class="spark" id="cent"></canvas>
  <hr>
  <h3>Recent changes</h3>
  <ul id="changes"></ul>
</div>
<script>
let W=0, H=0;
const canvas=document.getElementById('c');
const ctx=canvas.getContext('2d');
const status=document.getElementById('status');

// Canvas always fills the window, at native resolution on high-DPI screens
function resize() {
  const dpr = window.devicePixelRatio || 1;
  W = window.innerWidth; H = window.innerHeight;
  canvas.width = Math.round(W*dpr); canvas.height = Math.round(H*dpr);
  ctx.setTransform(dpr,0,0,dpr,0,0);
}
window.addEventListener('resize', resize);
resize();

let userZoom = 1;
window.addEventListener('wheel', e => {
  if (e.target.closest && e.target.closest('#panel')) return;  // let the panel scroll
  e.preventDefault();
  userZoom = Math.min(6, Math.max(0.3, userZoom * Math.exp(-e.deltaY*0.0015)));
}, {passive:false});
window.addEventListener('dblclick', () => { userZoom = 1; });
window.addEventListener('keydown', e => {
  if (e.key.toLowerCase() === 'p' && !e.metaKey && !e.ctrlKey) document.body.classList.toggle('nopanel');
  if (e.key.toLowerCase() !== 'f' || e.metaKey || e.ctrlKey) return;
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen();
});

// Same order as DIR_VECTORS: clockwise from east (screen y points down)
const ACTION_NAMES = [
  'E','ESE','SE','SSE','S','SSW','SW','WSW',
  'W','WNW','NW','NNW','N','NNE','NE','ENE',
  'SPLIT','EJECT'
];

const TICK_MS = 1000/60;
const queue = [];        // physics ticks waiting to be shown
let playTime = 0, lastDraw = null;
let state = null;
let smoothX = null, smoothY = null, smoothZoom = null;

if (location.hash === '#small') document.body.classList.add('nopanel', 'small');  // on the dashboard's live wall
const ws = new WebSocket(`ws://${location.host}/ws`);
ws.onopen = () => { status.textContent = '● live'; status.style.color='#3fb950'; };
ws.onclose = () => { status.textContent = '○ disconnected'; status.style.color='#f85149'; };
ws.onmessage = e => {
  const msg = JSON.parse(e.data);
  for (const f of msg.frames) queue.push({...msg, ...f});
  if (queue.length > 30) queue.splice(0, queue.length - 10);  // e.g. tab was hidden
};

// Play ticks back at 60 per second regardless of display rate or network jitter
function advancePlayback(now) {
  if (lastDraw === null) {
    if (queue.length < 10) return;  // short buffer before starting
    lastDraw = now;
  }
  playTime += Math.min(now - lastDraw, 100);
  lastDraw = now;
  while (playTime >= TICK_MS && queue.length) { state = queue.shift(); playTime -= TICK_MS; }
  if (!queue.length) { playTime = 0; lastDraw = null; }  // ran dry: rebuffer
}

// Ping every 5s to keep alive
setInterval(() => { if (ws.readyState===1) ws.send('ping'); }, 5000);

function lerp(a, b, t) { return a + (b-a)*t; }

// ── Decision panel ────────────────────────────────────────────────────────────
const el = id => document.getElementById(id);
const KIND_COLOR = { food:'#2ea043', threat:'#f85149', prey:'#d29922', virus:'#33ff33' };

function sized(id) {  // canvas context at native resolution, cleared
  const c = el(id), dpr = window.devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
  if (c.width !== Math.round(w*dpr)) { c.width = Math.round(w*dpr); c.height = Math.round(h*dpr); }
  const g = c.getContext('2d');
  g.setTransform(dpr,0,0,dpr,0,0);
  g.clearRect(0,0,w,h);
  return [g, w, h];
}

let shownMind = null;
function drawMind(mind, action) {
  if (!mind || mind === shownMind || document.body.classList.contains('nopanel')) return;
  shownMind = mind;
  const S = mind.sight, tall = S.circle ? '288px' : '162px';
  if (el('radar').style.height !== tall) el('radar').style.height = tall;
  if (el('radar').clientWidth < 10) { shownMind = null; return; }  // hidden
  const [g, w, h] = sized('radar'), cx = w/2, cy = h/2, R = w/2 - 1;
  const outline = () => {
    g.beginPath();
    if (S.circle) g.arc(cx,cy,R,0,7); else g.rect(1, cy - R*S.h/S.w, w-2, 2*R*S.h/S.w);
  };
  g.save();
  outline(); g.fillStyle='#0d1117'; g.fill(); g.clip();
  // Pellets in each direction, counting everything on screen
  mind.pellets.forEach((n,i) => {
    g.globalAlpha = 0.45*n; g.fillStyle = KIND_COLOR.food;
    g.beginPath(); g.moveTo(cx,cy); g.arc(cx,cy,2*R,(i-0.5)*Math.PI/8,(i+0.5)*Math.PI/8); g.fill();
  });
  g.globalAlpha = 1; g.strokeStyle = '#8b949e'; g.lineWidth = 2;  // map edges it can see
  const [up,right,down,left] = mind.walls;
  for (const [d,x0,y0,x1,y1] of [[up,0,cy-up*R,w,cy-up*R],[down,0,cy+down*R,w,cy+down*R],
                                 [left,cx-left*R,0,cx-left*R,h],[right,cx+right*R,0,cx+right*R,h]])
    if (d < 1) { g.beginPath(); g.moveTo(x0,y0); g.lineTo(x1,y1); g.stroke(); }
  for (const [kind, dx, dy, r] of [...mind.sees].sort((a,b) => b[3]-a[3])) {
    g.globalAlpha = kind === 'food' ? 0.9 : 0.55;
    g.fillStyle = KIND_COLOR[kind];
    g.beginPath(); g.arc(cx+dx*R, cy+dy*R, Math.max(2, r*R), 0, 7); g.fill();
  }
  // Even share of the sampling: the part of every wedge that isn't learned
  if (mind.even > 0) {
    g.globalAlpha = 0.9; g.strokeStyle = '#d29922'; g.lineWidth = 1.5; g.setLineDash([4,4]);
    g.beginPath(); g.arc(cx,cy,R*Math.sqrt(mind.even/18),0,7); g.stroke(); g.setLineDash([]);
  }
  // Wedge area is proportional to probability, so length is its square root
  const half = Math.PI/16, len = p => R*Math.sqrt(p);
  for (let i=0; i<16; i++) {
    const a = i*Math.PI/8;
    g.globalAlpha = i === action ? 0.95 : 0.5;
    g.fillStyle = '#58a6ff';
    g.beginPath(); g.moveTo(cx,cy); g.arc(cx,cy,len(mind.probs[i]),a-half,a+half); g.fill();
  }
  g.globalAlpha = 0.8; g.strokeStyle = '#fff'; g.lineWidth = 1;
  if (mind.old) {
    g.beginPath();
    for (let i=0; i<16; i++) g.arc(cx,cy,len(mind.old[i]),i*Math.PI/8-half,i*Math.PI/8+half);
    g.closePath(); g.stroke();
  }
  g.globalAlpha = 1;
  g.beginPath(); g.arc(cx,cy,Math.max(3, mind.own_r*R),0,7); g.lineWidth=2; g.strokeStyle='#79c0ff'; g.stroke();
  g.restore();
  outline(); g.strokeStyle='#484f58'; g.lineWidth=1; g.stroke();
  el('sight').textContent = S.circle
    ? `Old model: sees a fixed circle of ${S.w} units around it`
    : `Sees a ${Math.round(2*S.w).toLocaleString()} × ${Math.round(2*S.h).toLocaleString()} screen, growing with its size. Dots: nearest 20 pellets. Green shading: all pellets that way.`;

  // Chosen action, its most likely direction, and the two special actions
  let best = 0;
  for (let i=1; i<16; i++) if (mind.probs[i] > mind.probs[best]) best = i;
  el('bars').innerHTML = [['Picked '+ACTION_NAMES[action], action], ['Top '+ACTION_NAMES[best], best], ['Split',16], ['Eject',17]]
    .map(([name,i]) => `<div class="bar" style="grid-template-columns:86px 1fr 46px"><span>${name}</span><div><b style="width:${100*mind.probs[i]}%"></b></div><span>${(100*mind.probs[i]).toFixed(1)}%</span></div>`).join('');
  const ent = -mind.probs.reduce((s,p) => s + (p > 0 ? p*Math.log(p) : 0), 0);
  el('mcert').textContent = (100*(1 - ent/Math.log(18))).toFixed(0) + '%';
  const learned = Math.round(100*(1 - mind.even));
  el('mlearn').textContent = learned + '%'; el('meven').textContent = (100-learned) + '%';
  el('mmix').style.width = learned + '%';
  el('mval').textContent = mind.value.toFixed(2);
  el('mdelta').textContent = mind.old
    ? (50*mind.probs.reduce((s,p,i) => s + Math.abs(p - mind.old[i]), 0)).toFixed(1) + '%' : '—';
}

// ── Direction reward: path, zones and places visited ─────────────────────────
const TILE = 250;
let path = [], visited = new Set(), pathEp = null, shownDir = null;
function zoneColor(v, zones) {
  return v > 0 ? '#3fb950' : v === 0 ? '#8b949e' : v <= Math.min(...zones) ? '#f85149' : '#d29922';
}

function trackPath(s, x, y) {  // once per drawn tick
  if (pathEp !== s.ep) { path = []; visited = new Set(); pathEp = s.ep; }
  const last = path[path.length-1];
  if (last && last[0] === x && last[1] === y) return;
  path.push([x, y]);
  if (path.length > 600) path.shift();  // 10 s at 60 ticks per second
  visited.add(Math.floor(x/TILE) + ',' + Math.floor(y/TILE));
}

function drawPath(wx, wy) {
  ctx.save();
  ctx.lineWidth = 3; ctx.lineCap = 'round'; ctx.strokeStyle = '#58a6ff';
  for (let i=10; i<path.length; i+=10) {  // fades with age
    ctx.globalAlpha = 0.7 * i / path.length;
    ctx.beginPath();
    for (let k=i-10; k<=i; k++) ctx.lineTo(wx(path[k][0]), wy(path[k][1]));
    ctx.stroke();
  }
  ctx.restore();
}

function drawSight(S, wx, wy, scale) {  // dims what the bot can't see; zoom out to see the edge
  ctx.save();
  ctx.beginPath(); ctx.rect(0,0,W,H);
  const x = wx(S.x), y = wy(S.y);
  const edge = () => S.circle ? (ctx.moveTo(x+S.w*scale,y), ctx.arc(x,y,S.w*scale,0,2*Math.PI))
                              : ctx.rect(x-S.w*scale, y-S.h*scale, 2*S.w*scale, 2*S.h*scale);
  edge(); ctx.fillStyle = 'rgba(0,0,0,.45)'; ctx.fill('evenodd');
  ctx.beginPath(); edge(); ctx.strokeStyle = '#58a6ff'; ctx.globalAlpha = 0.6; ctx.lineWidth = 1.5; ctx.stroke();
  ctx.restore();
}

function drawZones(d, x, y, r) {
  if (!d || !d.heading) return;
  const a0 = Math.atan2(d.heading[1], d.heading[0]), w = Math.PI/8;
  ctx.save();
  ctx.lineWidth = 12;
  for (let i=0; i<16; i++) {
    const k = i % 8, a = i < 8 ? a0 + k*w : a0 - (k+1)*w;
    ctx.globalAlpha = 0.18 + 0.82 * Math.min(1, d.share[i] * 3);
    ctx.strokeStyle = zoneColor(d.zones[k], d.zones);
    ctx.beginPath(); ctx.arc(x, y, r+14, a+0.02, a+w-0.02); ctx.stroke();
  }
  ctx.globalAlpha = 1; ctx.fillStyle = '#fff';  // arrow: current heading
  ctx.translate(x, y); ctx.rotate(a0);
  ctx.beginPath(); ctx.moveTo(r+38,0); ctx.lineTo(r+24,-7); ctx.lineTo(r+24,7); ctx.fill();
  ctx.restore();
}

function drawDirection(s) {
  if (!s.dir || s.dir === shownDir || document.body.classList.contains('nopanel')) return;
  shownDir = s.dir;
  const sign = (v,n) => (v > 0 ? '+' : '') + v.toFixed(n), n = Math.ceil(s.map/TILE);
  document.querySelectorAll('.secs').forEach(e => e.textContent = s.dir.secs);
  el('dnow').textContent = sign(s.dir.now, 4);
  el('dtot').textContent = sign(s.dir.total, 2);
  el('dstr').textContent = Math.round(100*s.dir.straight) + '%';
  el('dmap').textContent = Math.round(100*visited.size/(n*n)) + '%';
  const [g, w] = sized('visited'), c = w/n;
  g.fillStyle = '#0d1117'; g.fillRect(0,0,w,w);
  g.fillStyle = '#1f6feb';
  for (const t of visited) { const [i,j] = t.split(','); g.fillRect(i*c, j*c, c-0.5, c-0.5); }
  if (path.length) {
    const [x,y] = path[path.length-1];
    g.fillStyle = '#fff'; g.beginPath(); g.arc(x/s.map*w, y/s.map*w, 3, 0, 7); g.fill();
  }
  g.strokeStyle = '#30363d'; g.strokeRect(0.5,0.5,w-1,w-1);
}

function drawBossPanel(b) {
  if (!b || document.body.classList.contains('nopanel')) return;
  el('bstate').textContent = !b.on ? '· off' : b.state === 2 ? '· beaten!' :
    b.state === 1 ? (b.practice ? '· practice fight' : '· it is here') : '· not yet';
  el('bbar').style.width = Math.min(100, 100*b.beaten_bots/Math.max(1,b.needs)) + '%';
  el('bcount').textContent = `${b.beaten_bots}/${b.needs} bots`;
  el('bmass').textContent = Math.round(b.mass).toLocaleString();
  el('bneed').textContent = Math.ceil(1.1*b.mass).toLocaleString();
}

function drawBoss(boss, wx, wy, scale) {
  for (const b of boss) {
    const x = wx(b.x), y = wy(b.y), r = b.r*scale;
    ctx.beginPath(); ctx.arc(x, y, r, 0, 7);
    ctx.fillStyle = 'rgba(137,87,229,.85)'; ctx.fill();
    ctx.lineWidth = Math.max(3, 10*scale); ctx.strokeStyle = b.chasing ? '#f85149' : b.edible ? '#3fb950' : '#d2a8ff';
    ctx.stroke();
    ctx.fillStyle = '#fff'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.font = `bold ${Math.max(12, r*0.22)}px sans-serif`;
    ctx.fillText('BOSS', x, y - r*0.12);
    ctx.font = `${Math.max(11, r*0.14)}px sans-serif`;
    if (r > 45) ctx.fillText(Math.round(b.mass).toLocaleString(), x, y + r*0.14);
  }
}

function drawBossArrow(boss, wx, wy, scale, cx, cy) {  // points at it while it is off screen
  for (const b of boss) {
    const x = wx(b.x), y = wy(b.y), r = b.r*scale, right = document.body.classList.contains('nopanel') ? W : W-320;
    if (x+r > 0 && x-r < right && y+r > 0 && y-r < H) continue;
    const px = wx(cx), py = wy(cy), a = Math.atan2(y-py, x-px);
    const t = Math.min((right/2-40)/Math.abs(Math.cos(a)), (H/2-60)/Math.abs(Math.sin(a)));
    ctx.save(); ctx.translate(right/2 + t*Math.cos(a), H/2 + t*Math.sin(a));
    ctx.fillStyle = '#d2a8ff'; ctx.font = 'bold 12px sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('BOSS', -22*Math.cos(a), -22*Math.sin(a));
    ctx.rotate(a); ctx.beginPath(); ctx.moveTo(14,0); ctx.lineTo(-4,-9); ctx.lineTo(-4,9); ctx.fill();
    ctx.restore();
  }
}

async function pollChanges() {
  try {
    const items = await (await fetch('/changes')).json();
    el('changes').replaceChildren(...items.map(t => {
      const li = document.createElement('li'); li.textContent = t; return li;
    }));
  } catch (e) {}
}
pollChanges();
setInterval(pollChanges, 10000);

function spark(id, rows, key) {
  const [g, w, h] = sized(id), v = rows.map(r => r[key]).filter(x => x !== undefined);
  if (v.length < 2) return;
  const lo = Math.min(...v), hi = Math.max(...v), span = hi - lo || 1;
  g.beginPath();
  v.forEach((y,i) => g.lineTo(i/(v.length-1)*(w-2)+1, h-3-(y-lo)/span*(h-6)));
  g.strokeStyle = '#58a6ff'; g.lineWidth = 1.5; g.stroke();
}

async function pollTraining() {
  try {
    const { rows, age } = await (await fetch('/metrics')).json();
    if (!rows.length) { el('tstate').textContent = '· no log yet'; return; }
    const m = rows[rows.length-1], f = (x,n) => x === undefined ? '—' : x.toFixed(n);
    const sps = m.sps || m.step / m.time;
    el('tstate').textContent = age > 180 ? `· no new data for ${Math.round(age/60)} min` : '';
    el('tstep').textContent = m.step.toLocaleString();
    el('tsps').textContent = Math.round(sps).toLocaleString();
    el('tpct').textContent = m.total_steps ? Math.round(100*m.step/m.total_steps)+'%' : '—';
    el('tbar').style.width = m.total_steps ? 100*m.step/m.total_steps+'%' : '0';
    el('teta').textContent = m.total_steps ? ((m.total_steps-m.step)/sps/60).toFixed(1)+'m' : '—';
    el('tpg').textContent = f(m.policy_loss,4); el('tvf').textContent = f(m.value_loss,4);
    el('tent').textContent = f(m.entropy,3);    el('tkl').textContent = f(m.approx_kl,5);
    el('trew').textContent = el('srew').textContent = f(m.ep_reward_mean,2);
    el('slen').textContent = f(m.ep_length_mean,0); el('sent').textContent = f(m.entropy,2);
    const pct = x => x === undefined ? '—' : Math.round(100*x) + '%';
    el('bseen').textContent = m.ep_boss_seen_mean === undefined ? '—' : pct(m.ep_boss_seen_mean) + ' of games';
    el('bwon').textContent = pct(m.boss_win_rate); el('bprac').textContent = pct(m.practice_win_rate);
    el('bspl').textContent = m.ep_splits_mean == null ? '—' : m.ep_splits_mean.toFixed(1);
    el('bhit').textContent = pct(m.split_hit_rate);
    el('bbots').textContent = pct(m.ep_bots_beaten_mean);
    spark('clen', rows, 'ep_length_mean'); spark('crew', rows, 'ep_reward_mean'); spark('cent', rows, 'entropy');
  } catch (e) { el('tstate').textContent = '· disconnected'; }
}
pollTraining();
setInterval(pollTraining, 3000);

function draw(now) {
  requestAnimationFrame(draw);
  advancePlayback(now);
  if (innerWidth < 50 || innerHeight < 50) return;  // hidden, for example in a closed dashboard tab
  if (!state) {
    ctx.fillStyle='#111';
    ctx.fillRect(0,0,W,H);
    ctx.fillStyle='#444';
    ctx.font='16px sans-serif';
    ctx.textAlign='center';
    ctx.fillText('Waiting for game data…', W/2, H/2);
    return;
  }

  const { player, bots, ejected, viruses, food_x, food_y, food_r, map, mass, reward, step, ep, updates, action, mind, boss, bossInfo } = state;
  drawMind(mind, action);
  drawBossPanel(bossInfo);
  if (!player || !player.length) return;

  // Camera: center on player centroid, smooth
  let cx=0, cy=0, tm=0;
  for (const pc of player) { cx+=pc.x; cy+=pc.y; tm++; }
  cx/=tm; cy/=tm;

  trackPath(state, cx, cy);
  drawDirection(state);

  if (smoothX===null) { smoothX=cx; smoothY=cy; }
  smoothX = lerp(smoothX, cx, 0.12);
  smoothY = lerp(smoothY, cy, 0.12);

  // Real agar.io camera (checked against a screen recording): 1920x1080 world
  // units, zooming out once the summed radius of our cells passes 64
  let radiusSum = 0;
  for (const pc of player) radiusSum += pc.r;
  const zoom = Math.pow(Math.min(1, 64 / radiusSum), 0.4);
  smoothZoom = smoothZoom === null ? zoom : lerp(smoothZoom, zoom, 0.12);
  const scale = Math.max(W/1920, H/1080) * smoothZoom * userZoom;

  const midX = (document.body.classList.contains('nopanel') ? W : W - 320) / 2;
  const wx = (wx) => (wx - smoothX) * scale + midX;
  const wy = (wy) => (wy - smoothY) * scale + H/2;

  // Background
  ctx.fillStyle = '#0d1117';
  ctx.fillRect(0,0,W,H);

  // Grid
  ctx.strokeStyle = '#1a2030';
  ctx.lineWidth = 0.5;
  const gridSize = 50;
  const startX = Math.floor((smoothX - W/scale/2) / gridSize) * gridSize;
  const startY = Math.floor((smoothY - H/scale/2) / gridSize) * gridSize;
  for (let gx=startX; wx(gx) < W; gx+=gridSize) {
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
    ctx.arc(sx,sy,Math.max(2, food_r[i]*scale),0,Math.PI*2);
    ctx.fill();
  }

  // Ejected mass still in flight
  for (const e of ejected) {
    ctx.beginPath();
    ctx.arc(wx(e.x), wy(e.y), e.r*scale, 0, Math.PI*2);
    ctx.fill();
  }

  if (mind) drawSight(mind.sight, wx, wy, scale);
  drawPath(wx, wy);
  let reach = 0;  // circle that holds every piece of us
  for (const pc of player) reach = Math.max(reach, Math.hypot(pc.x-cx, pc.y-cy) + pc.r);
  drawZones(state.dir, wx(cx), wy(cy), reach*scale);

  // Cells flatten against the map edge, like in the real game
  ctx.save();
  ctx.beginPath();
  ctx.rect(wx(0), wy(0), map*scale, map*scale);
  ctx.clip();

  drawBoss(boss, wx, wy, scale);

  // Bots (small ones first so big ones cover them)
  bots.sort((a, b) => a.r - b.r);
  for (const bot of bots) {
    const sx=wx(bot.x), sy=wy(bot.y);
    const sr=Math.max(3, bot.r*scale);
    if (sx+sr<0||sx-sr>W||sy+sr<0||sy-sr>H) continue;
    ctx.beginPath();
    ctx.arc(sx,sy,sr,0,Math.PI*2);
    ctx.fillStyle = {threat:'rgba(248,81,73,0.85)', prey:'rgba(210,153,34,0.85)', even:'rgba(156,156,156,0.85)'}[bot.kind];
    ctx.fill();
    ctx.strokeStyle = {threat:'#f85149', prey:'#d29922', even:'#9c9c9c'}[bot.kind];
    ctx.lineWidth=1.5;
    ctx.stroke();
    if (bot.agent) {   // an earlier trained agent playing as a bot
      ctx.setLineDash([5,4]); ctx.strokeStyle='#efefef'; ctx.lineWidth=2; ctx.stroke(); ctx.setLineDash([]);
    }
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

  // Viruses: spiky, and big cells slide over them
  ctx.fillStyle='rgba(51,255,51,0.75)';
  ctx.strokeStyle='#22c522';
  ctx.lineWidth=Math.max(1, 6*scale);
  for (const [vx, vy] of viruses) {
    ctx.beginPath();
    for (let i=0; i<100; i++) {
      const rr=(i%2 ? 100 : 108)*scale, a=i*Math.PI/50;
      ctx.lineTo(wx(vx)+Math.cos(a)*rr, wy(vy)+Math.sin(a)*rr);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();
  drawBossArrow(boss, wx, wy, scale, cx, cy);

  // HUD
  document.getElementById('hep').textContent = ep;
  document.getElementById('hst').textContent = step;
  document.getElementById('hma').textContent = mass.toFixed(1);
  document.getElementById('hre').textContent = reward.toFixed(2);
  document.getElementById('hup').textContent = updates;
  document.getElementById('hac').textContent = ACTION_NAMES[action] ?? action;
}

requestAnimationFrame(draw);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    import argparse
    from src.env.agario_sim import parse_bots
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--model", default=MODEL, help="Checkpoint to watch; reloaded as it changes")
    p.add_argument("--logs", default=LOGS, help="Folder with the training metrics")
    p.add_argument("--num-bots", type=parse_bots, help="A number, or a range such as 6-12")
    p.add_argument("--boss-practice", type=float, help="Share of games that start at the boss fight")
    p.add_argument("--num-food", type=int)
    p.add_argument("--map-size", type=int)
    p.add_argument("--open", action="store_true", help="Open the view in your browser")
    p.add_argument("--opponent", action="append", default=[],
                   help="A trained agent some bots play as (repeat it for several); bots get a dashed white ring")
    p.add_argument("--mix", type=float, default=0.3, help="Share of bots playing as --opponent models")
    args = p.parse_args()
    MODEL = args.model
    LOGS = args.logs
    OPPONENTS, MIX = args.opponent, args.mix
    ENV_ARGS = {k: v for k, v in vars(args).items()
                if k in ("num_bots", "num_food", "map_size", "boss_practice") and v is not None}
    if args.open:
        import threading
        import webbrowser
        threading.Timer(3.0, webbrowser.open, [f"http://{args.host}:{args.port}"]).start()
    print(f"Live viewer → http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
