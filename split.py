#!/usr/bin/env python3
"""
Split screen: the agents of the newest cluster job playing side by side, live.

    python split.py            # opens http://127.0.0.1:7870
    python split.py 8391981    # a certain job

Each square shows the agent's newest model playing a game on this Mac, its training stats, and the
shape of its policy: the chance it gives each direction. hpc/watch.sh has to be running, because
it copies the models and logs here every minute.
"""
import argparse
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI

from src.utils.opponents import opponent_models
from fastapi.responses import HTMLResponse

ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / "checkpoints"
MAX_AGENTS = 9
JOB = None       # array job id, or None for the newest
_games = {}      # folder name -> (process, port, bots)


@asynccontextmanager
async def lifespan(_):
    yield
    for process, *_rest in _games.values():
        process.terminate()


app = FastAPI(lifespan=lifespan)


def agents():
    """Folders of one array job's agents, in order."""
    found = {}
    for path in CHECKPOINTS.glob("hpc_job_*_*"):
        m = re.fullmatch(r"hpc_job_(\d+)_(\d+)", path.name)
        if m and (path / "latest.pt").exists():
            found.setdefault(int(m[1]), {})[int(m[2])] = path
    job = int(JOB) if JOB else max(found, default=None)
    return job, [p for _, p in sorted(found.get(job, {}).items())][:MAX_AGENTS]


def label(folder: Path) -> str:
    """agents_5 and so on. Runs from before agents had numbers are in agent_names.json."""
    try:
        old = json.loads((CHECKPOINTS / "agent_names.json").read_text())
    except (OSError, ValueError):
        old = {}
    job = folder.name.removeprefix("hpc_job_")
    return last_row(folder / "job.json").get("agent") or old.get(job) or "Agent " + job


def last_row(path: Path):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 8192))
            lines = f.read().decode(errors="ignore").splitlines()
    except OSError:
        return {}
    for line in reversed(lines):
        try:
            return json.loads(line)
        except ValueError:
            continue  # half-written
    return {}


def game(folder: Path, bots: str) -> int:
    """Port of the game playing this agent's newest model, started if needed."""
    process, port, playing = _games.get(folder.name, (None, None, None))
    if process and process.poll() is None and playing == bots:
        return port
    if process:
        process.terminate()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    process = subprocess.Popen(
        [sys.executable, str(ROOT / "viewer.py"), "--port", str(port), "--model", str(folder / "latest.pt"),
         "--logs", str(folder), "--num-bots", bots,
         *[a for path in opponent_models(folder) for a in ("--opponent", str(path))]],
        cwd=ROOT, env={**os.environ, "OMP_NUM_THREADS": "1"}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _games[folder.name] = (process, port, bots)
    return port


@app.get("/api/agents")
def get_agents():
    job, folders = agents()
    out = []
    for folder in folders:
        row = last_row(folder / "metrics.jsonl")
        try:
            stage = (folder / "stage.txt").read_text().strip()
            age = time.time() - (folder / "metrics.jsonl").stat().st_mtime
        except OSError:
            stage, age = "", None
        guide = last_row(folder / "pool.jsonl")
        out.append({"name": label(folder), "stage": stage, "age": age, "row": row,
                    "guide": (guide.get("from") or "").rsplit("_", 1)[-1] or None,
                    "port": game(folder, str(row.get("num_bots", "3-6")))})
    return {"job": job, "agents": out}


@app.get("/", response_class=HTMLResponse)
def index():
    return _HTML


_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Agents live</title>
<style>
  * { box-sizing: border-box; margin: 0; }
  html, body { height: 100%; background: #08090c; color: #efefef; font: 13px/1.35 system-ui, sans-serif; overflow: hidden; }
  #grid { display: grid; gap: 6px; height: 100%; padding: 6px; }
  .agent { position: relative; overflow: hidden; border-radius: 6px; border-top: 3px solid var(--c); background: #0d1117; min-width: 0; min-height: 0; }
  canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
  .box { position: absolute; background: #0b0d12d9; border-radius: 6px; padding: 8px 12px; }
  .title { top: 10px; left: 10px; }
  .title b { font-size: 17px; color: var(--c); margin-right: 8px; }
  .title span { color: #b4b4b4; }
  .mass { top: 10px; right: 10px; text-align: right; }
  .mass b { display: block; font-size: 26px; line-height: 1.1; font-variant-numeric: tabular-nums; }
  .mass span { color: #b4b4b4; font-size: 11px; }
  .stats { left: 10px; bottom: 10px; display: grid; grid-template-columns: auto auto; gap: 1px 14px; font-variant-numeric: tabular-nums; }
  .stats dt { color: #b4b4b4; } .stats dd { text-align: right; font-weight: 600; }
  .policy { right: 10px; bottom: 10px; width: 176px; padding: 8px; }
  .policy canvas { position: static; width: 160px; height: 160px; }
  .policy p { color: #b4b4b4; font-size: 11px; display: flex; justify-content: space-between; }
  .policy p b { color: #efefef; font-variant-numeric: tabular-nums; }
  #note { position: absolute; inset: 0; display: grid; place-items: center; color: #b4b4b4; font-size: 16px; }
  #note[hidden] { display: none; }
</style></head><body>
<div id="grid"></div><div id="note" role="status">Starting the games…</div>
<script>
const COLORS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263', '#9c9c9c'];
const TICK = 1000 / 60, views = {};
const num = (v, d = 0) => v == null || !isFinite(v) ? '—' : v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const big = v => v == null ? '—' : v >= 1e6 ? (v / 1e6).toFixed(1) + 'M' : num(v);
const STATS = [
  ['Level', a => (a.stage || '—').replace(/^\d_/, '').replace(/_/g, ' ')],
  ['Steps in level', a => big(a.row.step) + ' / ' + big(a.row.total_steps)],
  ['Steps/s', a => num(a.row.sps)],
  ['Peak mass', a => num(a.row.ep_peak_mass_mean)],
  ['Survives', a => a.row.ep_length_mean == null ? '—' : num(a.row.ep_length_mean / 12) + ' s'],
  ['Cells eaten', a => num(a.row.ep_cells_eaten_mean, 2)],
  ['Boss practice won', a => a.row.practice_win_rate == null ? '—' : num(100 * a.row.practice_win_rate) + '%'],
  ['Guided by', a => a.guide ? 'agent ' + a.guide : 'nobody'],
  ['Log age', a => a.age == null ? '—' : a.age < 120 ? num(a.age) + ' s' : num(a.age / 60) + ' min'],
];

function fit(c) {
  const d = devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
  if (c.width !== Math.round(w * d) || c.height !== Math.round(h * d)) { c.width = Math.round(w * d); c.height = Math.round(h * d); }
  const g = c.getContext('2d'); g.setTransform(d, 0, 0, d, 0, 0); return [g, w, h];
}

// A soft glow around the blob that bulges towards the directions it is likely to pick.
// One filled curve through 16 points, eased over time, so it costs next to nothing to draw.
const DIRS = Array.from({ length: 16 }, (_, i) => [Math.cos(i * Math.PI / 8), Math.sin(i * Math.PI / 8)]);
function aura(g, glow, probs, dt, x, y, r, color) {
  let top = 1e-6; for (let i = 0; i < 16; i++) top = Math.max(top, probs[i]);
  const ease = glow ? 1 - Math.exp(-dt / 220) : 1; glow = glow || new Float32Array(16);
  for (let i = 0; i < 16; i++) glow[i] += (probs[i] / top - glow[i]) * ease;
  const reach = Math.max(16, Math.min(r * 0.9, 70)), pts = DIRS.map(([c, s], i) => {
    const v = (glow[(i + 15) % 16] + 2 * glow[i] + glow[(i + 1) % 16]) / 4, d = r + 3 + reach * v; return [x + c * d, y + s * d]; });
  const mid = i => [(pts[i % 16][0] + pts[(i + 1) % 16][0]) / 2, (pts[i % 16][1] + pts[(i + 1) % 16][1]) / 2];
  g.beginPath(); g.moveTo(...mid(15)); for (let i = 0; i < 16; i++) g.quadraticCurveTo(...pts[i], ...mid(i));
  g.globalAlpha = 0.3; g.fillStyle = color; g.fill(); g.globalAlpha = 1; return glow;
}

class View {
  constructor(a, color) {
    this.root = document.createElement('section'); this.root.className = 'agent'; this.root.style.setProperty('--c', color); this.color = color;
    this.root.innerHTML = `<canvas role="img" aria-label="${a.name} playing"></canvas>
      <div class="box title"><b>${a.name}</b><span></span></div>
      <div class="box mass"><b>—</b><span>mass now</span></div>
      <dl class="box stats"></dl>
      <div class="box policy"><canvas role="img" aria-label="Chance of each direction"></canvas>
        <p>Split <b>—</b></p><p>Eject <b>—</b></p><p>Sure of itself <b>—</b></p></div>`;
    const q = s => this.root.querySelector(s);
    this.canvas = q('canvas'); this.rose = q('.policy canvas'); this.crowd = q('.title span'); this.mass = q('.mass b'); this.stats = q('.stats');
    this.small = this.root.querySelectorAll('.policy b');
    this.queue = []; this.state = null; this.time = 0; this.last = null; this.avg = null; this.cam = null;
  }
  connect(port) {
    if (this.port === port && this.ws && this.ws.readyState < 2) return;
    if (this.ws) { this.ws.onmessage = null; this.ws.close(); }
    this.port = port; const ws = this.ws = new WebSocket(`ws://127.0.0.1:${port}/ws`);
    ws.onmessage = e => {
      const m = JSON.parse(e.data);
      this.shape(m.mind.probs);
      for (const f of m.frames) this.queue.push({ ...m, ...f });
      if (this.queue.length > 30) this.queue.splice(0, this.queue.length - 10);
    };
  }
  update(a) {
    this.crowd.textContent = `${a.row.num_bots ?? '?'} bots`;
    this.stats.replaceChildren(...STATS.flatMap(([k, f]) => [Object.assign(document.createElement('dt'), { textContent: k }), Object.assign(document.createElement('dd'), { textContent: f(a) })]));
    this.connect(a.port);
  }
  shape(p) {  // solid: this decision. Outline: average of about the last 10 seconds
    this.avg = this.avg ? this.avg.map((v, i) => v + (p[i] - v) / 120) : p.slice();
    const [g, w, h] = fit(this.rose), cx = w / 2, cy = h / 2, R = w / 2 - 12;
    g.clearRect(0, 0, w, h); g.strokeStyle = '#39404c'; g.lineWidth = 1;
    for (const f of [0.5, 1]) { g.beginPath(); g.arc(cx, cy, R * f, 0, 7); g.stroke(); }
    const top = Math.max(...p.slice(0, 16), 0.01), len = v => R * Math.sqrt(Math.min(v / top, 1)), half = Math.PI / 16;
    g.fillStyle = this.color;
    for (let i = 0; i < 16; i++) { const t = i * Math.PI / 8; g.beginPath(); g.moveTo(cx, cy); g.arc(cx, cy, len(p[i]), t - half * .85, t + half * .85); g.fill(); }
    g.strokeStyle = '#efefef'; g.lineWidth = 1.5; g.beginPath();
    for (let i = 0; i <= 16; i++) { const t = i * Math.PI / 8, r = len(this.avg[i % 16]); g[i ? 'lineTo' : 'moveTo'](cx + r * Math.cos(t), cy + r * Math.sin(t)); }
    g.stroke();
    g.fillStyle = '#b4b4b4'; g.font = '10px system-ui'; g.textAlign = 'center'; g.fillText(`longest bar ${(100 * top).toFixed(0)}%`, cx, h - 3);
    const ent = -p.reduce((s, v) => s + (v > 0 ? v * Math.log(v) : 0), 0);
    const pc = v => (100 * v).toFixed(v < 0.1 ? 1 : 0) + '%';
    [pc(p[16]), pc(p[17]), pc(1 - ent / Math.log(p.length))].forEach((t, i) => this.small[i].textContent = t);
  }
  draw(now) {
    if (this.last === null) { if (this.queue.length < 10 && !this.state) return; this.last = now; }
    const dt = Math.min(now - this.last, 100);
    this.time = Math.min(this.time + Math.min(now - this.last, 100), 200); this.last = now;
    while (this.time >= TICK && this.queue.length) { this.state = this.queue.shift(); this.time -= TICK; }
    const s = this.state; if (!s || !s.player.length) return;
    const [g, W, H] = fit(this.canvas);
    let cx = 0, cy = 0, sum = 0; for (const c of s.player) { cx += c.x; cy += c.y; sum += c.r; }
    cx /= s.player.length; cy /= s.player.length;
    const zoom = Math.pow(Math.min(1, 64 / sum), 0.4), C = this.cam;
    if (!C || Math.hypot(C.x - cx, C.y - cy) > 1500) this.cam = { x: cx, y: cy, z: zoom };
    else { C.x += (cx - C.x) * .12; C.y += (cy - C.y) * .12; C.z += (zoom - C.z) * .12; }
    const k = Math.max(W / 1920, H / 1080) * this.cam.z, X = x => (x - this.cam.x) * k + W / 2, Y = y => (y - this.cam.y) * k + H / 2;
    const dot = (x, y, r, fill, line) => {
      x = X(x); y = Y(y); r = Math.max(1.5, r * k); if (x + r < 0 || x - r > W || y + r < 0 || y - r > H) return;
      g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = fill; g.fill(); if (line) { g.strokeStyle = line; g.lineWidth = 2; g.stroke(); }
    };
    g.fillStyle = '#08090c'; g.fillRect(0, 0, W, H);
    g.fillStyle = '#10151d'; g.fillRect(X(0), Y(0), s.map * k, s.map * k);
    g.strokeStyle = '#1b2330'; g.lineWidth = 1; g.beginPath();
    for (let v = 0; v <= s.map; v += 250) { g.moveTo(X(v), Y(0)); g.lineTo(X(v), Y(s.map)); g.moveTo(X(0), Y(v)); g.lineTo(X(s.map), Y(v)); } g.stroke();
    for (let i = 0; i < s.food_x.length; i++) dot(s.food_x[i], s.food_y[i], s.food_r[i], '#2ea043');
    for (const e of s.ejected) dot(e.x, e.y, e.r, '#2ea043');
    const main = s.player.reduce((a, b) => b.r > a.r ? b : a);
    this.glow = aura(g, this.glow, s.mind.probs, dt, X(main.x), Y(main.y), main.r * k, this.color);
    for (const b of s.boss) { dot(b.x, b.y, b.r, '#7d3cb5cc', b.edible ? '#ffd24a' : '#c07bff'); g.fillStyle = '#fff'; g.font = '600 14px system-ui'; g.textAlign = 'center'; g.fillText('BOSS', X(b.x), Y(b.y)); }
    for (const b of [...s.bots].sort((a, b) => a.r - b.r)) dot(b.x, b.y, b.r, { threat: '#f85149d9', prey: '#d29922d9', even: '#9c9c9cd9' }[b.kind]);
    for (const [x, y] of s.viruses) dot(x, y, 100, '#33ff3355', '#33ff33');
    for (const c of s.player) dot(c.x, c.y, c.r, this.color, '#fff');
    this.mass.textContent = num(s.mass);
  }
}

async function refresh() {
  try {
    const { job, agents } = await (await fetch('/api/agents')).json();
    const note = document.getElementById('note'), grid = document.getElementById('grid');
    note.hidden = agents.length > 0; note.textContent = 'No cluster agents copied yet. Run ./hpc/watch.sh and wait a minute.';
    document.title = job ? `Job ${job}: ${agents.length} agents live` : 'Agents live';
    const cols = Math.ceil(Math.sqrt(agents.length || 1));
    grid.style.gridTemplateColumns = `repeat(${cols}, minmax(0, 1fr))`; grid.style.gridTemplateRows = `repeat(${Math.ceil(agents.length / cols) || 1}, minmax(0, 1fr))`;
    agents.forEach((a, i) => {
      const id = job + '_' + a.name;
      if (!views[id]) { views[id] = new View(a, COLORS[i]); grid.append(views[id].root); }
      views[id].update(a);
    });
    for (const id in views) if (!agents.some(a => job + '_' + a.name === id)) { views[id].ws?.close(); views[id].root.remove(); delete views[id]; }
  } catch (err) { console.warn(err); }
}
refresh(); setInterval(refresh, 3000);
(function loop(now) { for (const id in views) views[id].draw(now ?? performance.now()); requestAnimationFrame(loop); })();
</script></body></html>
"""


def main():
    global JOB
    p = argparse.ArgumentParser()
    p.add_argument("job", nargs="?", help="Array job id (default: the newest)")
    p.add_argument("--port", type=int, default=7870)
    p.add_argument("--no-open", action="store_true", help="Don't open the browser")
    args = p.parse_args()
    JOB = args.job
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_open:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Split screen → {url}   (Ctrl+C to stop)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
