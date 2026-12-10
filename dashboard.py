#!/usr/bin/env python3
"""
Web dashboard for monitoring Agar.io RL training in real time.

Serves a React-free single-page app at http://127.0.0.1:PORT.

Usage:
    python dashboard.py           # default port 7860
    python dashboard.py --port 8787

Then open http://127.0.0.1:7860 in a browser while training.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import AsyncGenerator

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

PORT = int(os.environ.get("DASHBOARD_PORT", 7860))

app = FastAPI(title="Agar.io RL Dashboard")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

LOGS_DIR = Path("logs")
CHECKPOINTS_DIR = Path("checkpoints")


@app.get("/", response_class=HTMLResponse)
async def index():
    return _HTML


@app.get("/api/metrics")
async def get_metrics(last_n: int = 200):
    path = LOGS_DIR / "metrics.jsonl"
    if not path.exists():
        return JSONResponse({"rows": [], "status": "no_data"})
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return JSONResponse({"rows": rows[-last_n:], "total": len(rows)})


@app.get("/api/summary")
async def get_summary():
    path = LOGS_DIR / "summary.json"
    if not path.exists():
        return JSONResponse({"running": False, "latest": {}})
    with open(path) as f:
        return JSONResponse(json.load(f))


@app.get("/api/checkpoints")
async def list_checkpoints():
    if not CHECKPOINTS_DIR.exists():
        return JSONResponse({"checkpoints": []})
    ckpts = sorted(
        [p.name for p in CHECKPOINTS_DIR.glob("*.pt")],
        key=lambda n: CHECKPOINTS_DIR.joinpath(n).stat().st_mtime,
        reverse=True,
    )
    return JSONResponse({"checkpoints": ckpts})


@app.get("/api/stream")
async def stream_metrics():
    """Server-Sent Events stream of new metric rows."""
    async def _gen() -> AsyncGenerator[str, None]:
        path = LOGS_DIR / "metrics.jsonl"
        last_pos = 0
        while True:
            if path.exists():
                with open(path) as f:
                    f.seek(last_pos)
                    new = f.read()
                    last_pos = f.tell()
                    if new.strip():
                        for line in new.strip().splitlines():
                            if line:
                                yield f"data: {line}\n\n"
            yield ":\n\n"  # heartbeat
            await __import__("asyncio").sleep(1.0)

    return StreamingResponse(_gen(), media_type="text/event-stream")


# ─── Frontend HTML (single file, no build step) ──────────────────────────────

_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Agar.io RL Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  :root {
    --bg: #0d1117; --card: #161b22; --border: #30363d;
    --text: #e6edf3; --muted: #8b949e; --accent: #58a6ff;
    --green: #3fb950; --red: #f85149; --yellow: #d29922;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: 'Segoe UI', system-ui, sans-serif; min-height: 100vh; }
  header { padding: 16px 24px; border-bottom: 1px solid var(--border); display: flex; align-items: center; gap: 12px; }
  header h1 { font-size: 1.25rem; font-weight: 600; }
  .badge { padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; font-weight: 600; }
  .badge-green { background: rgba(63,185,80,.2); color: var(--green); }
  .badge-red   { background: rgba(248,81,73,.2);  color: var(--red); }
  .badge-muted { background: rgba(139,148,158,.15); color: var(--muted); }

  main { max-width: 1400px; margin: 0 auto; padding: 24px; }
  .stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 24px; }
  .stat-card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 16px; }
  .stat-card label { font-size: .75rem; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; }
  .stat-card .value { font-size: 1.75rem; font-weight: 700; margin-top: 4px; }
  .stat-card .sub   { font-size: .75rem; color: var(--muted); margin-top: 2px; }

  .charts-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media(max-width: 900px) { .charts-grid { grid-template-columns: 1fr; } }

  .chart-card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 16px; }
  .chart-card h3 { font-size: .875rem; font-weight: 600; margin-bottom: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; }

  .info-bar { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 12px 16px;
              font-size: .8rem; color: var(--muted); display: flex; gap: 24px; flex-wrap: wrap; margin-bottom: 24px; }
  .info-bar span strong { color: var(--text); }

  canvas { max-height: 240px !important; }
</style>
</head>
<body>
<header>
  <span style="font-size:1.5rem">🟢</span>
  <h1>Agar.io RL Dashboard</h1>
  <span id="status-badge" class="badge badge-muted">connecting…</span>
</header>
<main>
  <div class="info-bar" id="info-bar">
    <span>Steps: <strong id="ib-steps">—</strong></span>
    <span>Episodes: <strong id="ib-eps">—</strong></span>
    <span>Elapsed: <strong id="ib-elapsed">—</strong></span>
    <span>LR: <strong id="ib-lr">—</strong></span>
    <span>Clip frac: <strong id="ib-clip">—</strong></span>
    <span>Approx KL: <strong id="ib-kl">—</strong></span>
  </div>

  <div class="stats-grid">
    <div class="stat-card">
      <label>Avg Reward (100 ep)</label>
      <div class="value" id="st-reward">—</div>
      <div class="sub">episode return</div>
    </div>
    <div class="stat-card">
      <label>Avg Mass (100 ep)</label>
      <div class="value" id="st-mass">—</div>
      <div class="sub">peak cell mass</div>
    </div>
    <div class="stat-card">
      <label>Avg Ep Length</label>
      <div class="value" id="st-length">—</div>
      <div class="sub">steps</div>
    </div>
    <div class="stat-card">
      <label>Entropy</label>
      <div class="value" id="st-entropy">—</div>
      <div class="sub">policy entropy</div>
    </div>
    <div class="stat-card">
      <label>Value Loss</label>
      <div class="value" id="st-vloss">—</div>
      <div class="sub">critic MSE</div>
    </div>
    <div class="stat-card">
      <label>Policy Loss</label>
      <div class="value" id="st-ploss">—</div>
      <div class="sub">PPO surrogate</div>
    </div>
  </div>

  <div class="charts-grid">
    <div class="chart-card">
      <h3>Episode Reward</h3>
      <canvas id="ch-reward"></canvas>
    </div>
    <div class="chart-card">
      <h3>Episode Mass</h3>
      <canvas id="ch-mass"></canvas>
    </div>
    <div class="chart-card">
      <h3>Policy &amp; Value Loss</h3>
      <canvas id="ch-loss"></canvas>
    </div>
    <div class="chart-card">
      <h3>Entropy &amp; KL Divergence</h3>
      <canvas id="ch-ent"></canvas>
    </div>
  </div>
</main>

<script>
const C = Chart;
const makeChart = (id, datasets, yLabel) => new C(document.getElementById(id), {
  type: 'line',
  data: { labels: [], datasets },
  options: {
    animation: false,
    responsive: true,
    interaction: { mode: 'index', intersect: false },
    plugins: { legend: { labels: { color: '#8b949e', boxWidth: 12 } } },
    scales: {
      x: { ticks: { color: '#8b949e', maxTicksLimit: 8 }, grid: { color: '#21262d' } },
      y: { ticks: { color: '#8b949e' }, grid: { color: '#21262d' }, title: { display: !!yLabel, text: yLabel, color: '#8b949e' } }
    }
  }
});

const MAX_POINTS = 200;
const push = (chart, label, ...vals) => {
  chart.data.labels.push(label);
  vals.forEach((v, i) => chart.data.datasets[i].data.push(v));
  if (chart.data.labels.length > MAX_POINTS) {
    chart.data.labels.shift();
    chart.data.datasets.forEach(d => d.data.shift());
  }
  chart.update('none');
};

const green = '#3fb950', blue = '#58a6ff', orange = '#d29922', red = '#f85149', purple = '#bc8cff';

const chReward = makeChart('ch-reward', [
  { label: 'Mean Reward', data: [], borderColor: green, backgroundColor: green+'22', tension: .3, pointRadius: 0, fill: true }
]);
const chMass = makeChart('ch-mass', [
  { label: 'Avg Mass', data: [], borderColor: blue, backgroundColor: blue+'22', tension: .3, pointRadius: 0, fill: true }
]);
const chLoss = makeChart('ch-loss', [
  { label: 'Policy', data: [], borderColor: orange, tension: .3, pointRadius: 0 },
  { label: 'Value', data: [], borderColor: purple, tension: .3, pointRadius: 0 }
]);
const chEnt = makeChart('ch-ent', [
  { label: 'Entropy', data: [], borderColor: green, tension: .3, pointRadius: 0 },
  { label: 'KL Div', data: [], borderColor: red, tension: .3, pointRadius: 0 }
]);

function fmt(n) {
  if (n === undefined || n === null || isNaN(n)) return '—';
  return n >= 1e6 ? (n/1e6).toFixed(1)+'M' : n >= 1e3 ? (n/1e3).toFixed(1)+'k' : n.toFixed(2);
}

function applyRow(row) {
  const label = fmt(row.step);
  if (row.ep_reward_mean !== undefined) push(chReward, label, row.ep_reward_mean);
  if (row.ep_mass_mean !== undefined)   push(chMass,   label, row.ep_mass_mean);
  if (row.policy_loss !== undefined)    push(chLoss,   label, row.policy_loss, row.value_loss);
  if (row.entropy !== undefined)        push(chEnt,    label, row.entropy, row.approx_kl ?? 0);

  document.getElementById('ib-steps').textContent   = fmt(row.step) || '—';
  document.getElementById('ib-eps').textContent     = row.n_episodes ?? '—';
  document.getElementById('ib-elapsed').textContent = row.time ? (row.time/60).toFixed(1)+'m' : '—';
  document.getElementById('ib-lr').textContent      = row.lr ? row.lr.toExponential(2) : '—';
  document.getElementById('ib-clip').textContent    = row.clip_frac ? row.clip_frac.toFixed(3) : '—';
  document.getElementById('ib-kl').textContent      = row.approx_kl ? row.approx_kl.toFixed(5) : '—';

  if (row.ep_reward_mean !== undefined) document.getElementById('st-reward').textContent  = row.ep_reward_mean.toFixed(2);
  if (row.ep_mass_mean !== undefined)   document.getElementById('st-mass').textContent    = row.ep_mass_mean.toFixed(1);
  if (row.ep_length_mean !== undefined) document.getElementById('st-length').textContent  = Math.round(row.ep_length_mean);
  if (row.entropy !== undefined)        document.getElementById('st-entropy').textContent = row.entropy.toFixed(3);
  if (row.value_loss !== undefined)     document.getElementById('st-vloss').textContent   = row.value_loss.toFixed(4);
  if (row.policy_loss !== undefined)    document.getElementById('st-ploss').textContent   = row.policy_loss.toFixed(4);
}

// Load historical data first
fetch('/api/metrics?last_n=200').then(r => r.json()).then(d => {
  d.rows.forEach(applyRow);
});

// Then stream live updates
const sse = new EventSource('/api/stream');
sse.onmessage = e => { try { applyRow(JSON.parse(e.data)); } catch(_) {} };
sse.onopen  = () => { document.getElementById('status-badge').className = 'badge badge-green'; document.getElementById('status-badge').textContent = 'live'; };
sse.onerror = () => { document.getElementById('status-badge').className = 'badge badge-red';   document.getElementById('status-badge').textContent = 'disconnected'; };

// Poll summary for running state
setInterval(() => {
  fetch('/api/summary').then(r => r.json()).then(d => {
    if (!d.running && d.latest && d.latest.step) {
      document.getElementById('status-badge').className = 'badge badge-muted';
      document.getElementById('status-badge').textContent = 'done';
    }
  }).catch(() => {});
}, 5000);
</script>
</body>
</html>
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--host", default="127.0.0.1")
    args = p.parse_args()
    print(f"Dashboard → http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
