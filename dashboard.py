#!/usr/bin/env python3
"""
Web dashboard for comparing Agar.io RL training runs, live and finished.

Usage:
    python dashboard.py           # default port 7860
    python dashboard.py --port 8787

Then open http://127.0.0.1:7860. It shows every run it finds in:
    logs/                     the run train.py writes from this folder, and earlier ones
    checkpoints/*/            saved trials that kept their metrics.jsonl
    checkpoints/hpc_job_*/    cluster jobs, copied here by hpc/watch.sh. Each is one run with its
                              own tab, however many stages it has been through
    logs/runs.json            runs elsewhere on this Mac (optional), as a list of
                              {"name": ..., "path": folder holding metrics.jsonl, "group": ...}

    checkpoints/mac_run_*/    runs started on this Mac from the page's "New run" tab

Runs in the same group are repeats of one setup and share a colour. Every cluster job gets its own.
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from src.utils.opponents import opponent_models

PORT = int(os.environ.get("DASHBOARD_PORT", 7860))
ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
CHECKPOINTS_DIR = ROOT / "checkpoints"

JOB_PREFIX = "hpc_job_"                           # folders hpc/watch.sh makes
QUEUE_FILE = CHECKPOINTS_DIR / "hpc_queue.json"  # the cluster's queue, from hpc/watch.sh

MAC_PREFIX = "mac_run_"                          # folders for runs started here from the page
NAMES_FILE = CHECKPOINTS_DIR / "run_names.json"  # run id -> name given on the page
BOARD_FILE = CHECKPOINTS_DIR / "leaderboard.json"
HOSTS = {"127.0.0.1", "localhost"}

_trainers = {}  # pid -> process, for runs started since the dashboard opened
_players = {}  # run id -> (process, port, bots): games being watched


@asynccontextmanager
async def lifespan(_):
    yield
    for process, *_rest in _players.values():
        process.terminate()


app = FastAPI(title="Agar.io RL Dashboard", lifespan=lifespan)


@app.middleware("http")
async def only_this_page(request: Request, call_next):
    """The page can start and stop jobs, so refuse such requests from any other website."""
    if request.method != "GET" and (request.headers.get("x-dashboard") != "1"
                                    or request.url.hostname not in HOSTS):
        return JSONResponse({"error": "Only the dashboard page can do this"}, status_code=403)
    return await call_next(request)


# ─── Finding runs ────────────────────────────────────────────────────────────

_cache = {}  # metrics path -> ((mtime, size), segments)


def read_segments(path: Path):
    """Rows of a metrics file, split into the separate runs appended to it."""
    stat = path.stat()
    key = (stat.st_mtime_ns, stat.st_size)
    if path in _cache and _cache[path][0] == key:
        return _cache[path][1]
    segments = []
    with open(path) as f:
        for line in f:
            try:
                row = json.loads(line)
                step = row["step"]
            except (ValueError, KeyError, TypeError):
                continue  # blank or half-written line
            prev = segments[-1][-1] if segments else None
            if prev is None or step <= prev["step"] or row.get("started") != prev.get("started"):
                segments.append([])
            segments[-1].append(row)
    _cache[path] = (key, segments)
    return segments


def recent_speed(rows):
    """Steps per second lately. The median ignores gaps such as the Mac sleeping."""
    tail = rows[-12:]
    rates = [(b["step"] - a["step"]) / (b["time"] - a["time"])
             for a, b in zip(tail, tail[1:]) if b["time"] > a["time"]]
    return statistics.median(rates) if rates else None


def run_status(rows, folder: Path, age: float, is_last: bool):
    """live, finished, or stopped (ended before its last step)."""
    total = rows[-1].get("total_steps")
    # Logging is periodic, so the last row lands up to about one interval before the end
    interval = rows[-1]["step"] - rows[-2]["step"] if len(rows) > 1 else 0
    reached_end = bool(total) and rows[-1]["step"] + 1.5 * interval >= total
    ended = False
    if is_last:
        try:
            ended = json.loads((folder / "summary.json").read_text()).get("running") is False
        except (OSError, ValueError):
            pass  # absent, or caught mid-write
        gaps = [b["time"] - a["time"] for a, b in zip(rows[-12:], rows[-11:])]
        # hpc/watch.sh copies the cluster's log only once a minute
        patience = max(150.0, 5 * statistics.median(gaps)) if gaps else 150.0
        if not ended and age < patience:
            return "live"
    if reached_end or (ended and not total):
        return "finished"
    return "stopped"


_joined = {}  # metrics path -> (segments, rows, stages)


def join_stages(path: Path, segments):
    """A cluster job's stages as one run: steps keep counting up from stage to stage."""
    if path not in _joined or _joined[path][0] is not segments:
        rows, stages, offset = [], [], 0
        for seg in segments:
            stages.append({"start": offset, "bots": str(seg[-1].get("num_bots", "?"))})
            rows += [{**r, "step": r["step"] + offset} for r in seg]
            offset = rows[-1]["step"]
        _joined[path] = (segments, rows, stages)
    return _joined[path][1:]


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def read_exchanges(folder: Path, stages):
    """When a run compared itself with the others in its job array, and what it did. Steps are
    turned into steps of the whole job, like the charts."""
    out = []
    try:
        lines = (folder / "pool.jsonl").read_text().splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            e = json.loads(line)
            stage, step = str(e["stage"]), int(e["step"])
            # Stage names are 1_easy, 2_medium, 3_normal, 4_selfplay_01, 4_selfplay_02 ...
            first, last = int(stage.split("_")[0]), re.search(r"_(\d+)$", stage)
            index = first - 1 + (int(last.group(1)) - 1 if last else 0)
            if index < len(stages):
                out.append({"step": stages[index]["start"] + step, "action": e["action"], "from": e.get("from"),
                            "score": e.get("score"), "rank": e.get("rank"), "of": e.get("of")})
        except (ValueError, KeyError, TypeError):
            continue
    return out


def cluster_jobs():
    """Every cluster job as (summary, rows), including those still waiting in the queue."""
    queue = read_json(QUEUE_FILE, {})
    states = queue.get("jobs", {}) if time.time() - queue.get("time", 0) < 600 else None
    found = []
    ids = {p.name[len(JOB_PREFIX):] for p in CHECKPOINTS_DIR.glob(JOB_PREFIX + "*") if p.is_dir()}
    for job in sorted(ids | set(states or {}), key=lambda j: [int(n) for n in re.findall(r"\d+", j)]):
        folder = CHECKPOINTS_DIR / (JOB_PREFIX + job)
        path = folder / "metrics.jsonl"
        try:
            segments = read_segments(path)
            modified = path.stat().st_mtime
        except OSError:
            segments, modified = [], time.time()
        rows, stages = join_stages(path, segments) if segments else ([], [])
        about = read_json(folder / "job.json", {})
        try:
            stage = (folder / "stage.txt").read_text().strip()
        except OSError:
            stage = None
        state = (states or {}).get(job)
        age = time.time() - modified if rows else None
        if stage == "finished":
            status = "finished"
        elif state == "PENDING":
            status = "waiting"
        elif states is not None:
            status = ("live" if rows else "starting") if state else "stopped"
        else:  # the queue is unknown, so go by how fresh the log is
            status = "live" if rows and age < 600 else "stopped"
        ends = about["started"] + about["hours"] * 3600 if "started" in about and "hours" in about else None
        agent = about.get("agent") or read_json(CHECKPOINTS_DIR / "agent_names.json", {}).get(job)
        if agent:  # agents_5 and so on; the run's name only if it adds something
            name = agent + (f" ({about['name']})" if about.get("name") not in (None, "", "main", "test", "trial") else "")
        else:
            name = f"{about['name']} ({job})" if about.get("name") else f"Job {job}"
        latest = {k: v for k, v in rows[-1].items() if k != "total_steps"} if rows else {"step": 0}
        found.append(({
            "id": "job-" + job, "name": name, "group": name, "job": job, "status": status,
            "n_rows": len(rows), "latest": latest, "age": age, "modified": modified,
            "speed": recent_speed(rows), "stage": stage, "stages": stages,
            "eta": max(ends - time.time(), 0) if ends and status == "live" else None,
            "games": about.get("games"), "model": (folder / "latest.pt").exists(),
            "exchanges": read_exchanges(folder, stages),
        }, rows))
    return found


def is_training(pid) -> bool:
    if pid in _trainers:
        return _trainers[pid].poll() is None
    out = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout
    return "train.py" in out


def mac_runs():
    """Runs started on this Mac from the page, as (summary, rows)."""
    found = []
    for folder in sorted(CHECKPOINTS_DIR.glob(MAC_PREFIX + "*")):
        about = read_json(folder / "logs" / "job.json", None)
        if about is None:
            continue
        path = folder / "logs" / "metrics.jsonl"
        try:
            segments, modified = read_segments(path), path.stat().st_mtime
        except OSError:
            segments, modified = [], about["started"]
        rows = segments[-1] if segments else []
        total, age = about["total_steps"], time.time() - modified
        if is_training(about["pid"]):
            status = "live" if rows else "starting"
        else:
            interval = rows[-1]["step"] - rows[-2]["step"] if len(rows) > 1 else 0
            status = "finished" if rows and rows[-1]["step"] + 1.5 * interval >= total else "stopped"
        speed, latest = recent_speed(rows), rows[-1] if rows else {"step": 0, "total_steps": total}
        found.append(({
            "id": folder.name, "name": about["name"], "group": about["name"], "mac": True, "status": status,
            "n_rows": len(rows), "latest": latest, "age": age if rows else None, "modified": modified,
            "speed": speed, "games": about["games"], "model": model_path(folder / "logs") is not None,
            "eta": (total - latest["step"]) / speed if status == "live" and speed else None,
        }, rows))
    return found


def sources():
    """(folder, name, group) for every place runs are kept. Saved trials come first,
    so a copy still sitting in logs/ is recognised as the same run."""
    for path in sorted(CHECKPOINTS_DIR.glob("*/metrics.jsonl")):
        if path.parent.name.startswith(JOB_PREFIX):
            continue  # see cluster_jobs()
        name = re.sub(r"\b0+(\d)", r"\1", path.parent.name.replace("_", " "))
        yield path.parent, name[:1].upper() + name[1:], None
    try:
        extra = json.loads((LOGS_DIR / "runs.json").read_text())
        for e in extra:
            yield Path(e["path"]).expanduser(), e["name"], e.get("group")
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError, TypeError) as err:
        print(f"[dashboard] Ignoring the rest of logs/runs.json: {err!r}")
    yield LOGS_DIR, None, None


def find_runs():
    """Every run as (summary for the page, rows)."""
    found, seen = [], {}  # seen: run id -> rows in the copy kept
    for folder, name, group in sources():
        path = folder / "metrics.jsonl"
        try:
            segments = read_segments(path)
            modified = path.stat().st_mtime
        except OSError:
            continue
        age = time.time() - modified
        for i, rows in enumerate(segments):
            first, last = rows[0], rows[-1]
            # The first row's timings are unique to a run and survive copying the file
            run_id = hashlib.sha1(f"{first['step']}|{first['time']}".encode()).hexdigest()[:12]
            if len(rows) <= seen.get(run_id, 0):
                continue  # another copy has at least as much
            found = [f for f in found if f[0]["id"] != run_id]
            seen[run_id] = len(rows)
            is_last = i == len(segments) - 1
            started = first.get("started") or (modified - last["time"] if is_last else None)
            label = name
            if label is None:
                when = time.strftime("%b %-d, %-I:%M %p", time.localtime(started)) if started else f"#{i + 1}"
                bots = f", {last['num_bots']} bots" if "num_bots" in last else ""
                speed_up = last.get("game_speed", 1.0)
                label = f"Main run {when}{bots}" + (f", {speed_up:g}x game speed" if speed_up != 1 else "")
            elif len(segments) > 1:
                label = f"{label} (part {i + 1})"
            status = run_status(rows, folder, age, is_last)
            speed = recent_speed(rows)
            total = last.get("total_steps")
            found.append(({
                "id": run_id, "name": label, "group": group or label,
                "status": status, "n_rows": len(rows), "latest": last,
                "age": age if is_last else None, "modified": modified, "speed": speed,
                "eta": (total - last["step"]) / speed if status == "live" and total and speed else None,
                "model": model_path(folder) is not None,
            }, rows))
    found += mac_runs() + cluster_jobs()
    names = read_json(NAMES_FILE, {})
    for info, _ in found:
        if info["id"] in names:
            if info["group"] == info["name"]:
                info["group"] = names[info["id"]]
            info["name"] = names[info["id"]]
    return found


def model_path(folder: Path):
    """The newest model saved with a run's log, if there is one."""
    for p in (folder / "latest.pt", folder.parent / "checkpoints" / "latest.pt"):
        if p.exists() and not (folder == LOGS_DIR):
            return p
    live = CHECKPOINTS_DIR / "live.pt"
    return live if folder == LOGS_DIR and live.exists() else None


def run_folder(run_id: str):
    if run_id.startswith(MAC_PREFIX):
        return CHECKPOINTS_DIR / run_id / "logs"
    if run_id.startswith("job-"):
        return CHECKPOINTS_DIR / (JOB_PREFIX + run_id[len("job-"):])
    for folder, *_rest in sources():
        try:
            for rows in read_segments(folder / "metrics.jsonl"):
                first = rows[0]
                if hashlib.sha1(f"{first['step']}|{first['time']}".encode()).hexdigest()[:12] == run_id:
                    return folder
        except OSError:
            continue
    return None


@app.post("/api/runs/{run_id}/play")
def play(run_id: str):
    """Start a live view of the run's newest model and say which port it is on."""
    info = next((i for i, _ in find_runs() if i["id"] == run_id), None)
    model = model_path(run_folder(run_id)) if info else None
    if model is None:
        return JSONResponse({"error": "No model saved for this run yet"}, status_code=404)
    bots = str(info["latest"].get("num_bots", "10"))
    if run_id in _players:
        process, port, playing = _players[run_id]
        if process.poll() is None and playing == bots:
            return JSONResponse({"port": port})
        process.terminate()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    process = subprocess.Popen(
        [sys.executable, str(ROOT / "viewer.py"), "--port", str(port), "--model", str(model),
         "--logs", str(run_folder(run_id)), "--num-bots", bots,
         *[a for path in opponent_models(run_folder(run_id)) for a in ("--opponent", str(path))]],
        cwd=ROOT, env={**os.environ, "OMP_NUM_THREADS": "1"})
    _players[run_id] = (process, port, bots)
    for _ in range(100):  # wait until it answers
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return JSONResponse({"port": port})
        if process.poll() is not None:
            break
        time.sleep(0.1)
    process.terminate()
    return JSONResponse({"error": "The live view did not start"}, status_code=500)


@app.post("/api/runs/{run_id}/stop")
def stop_playing(run_id: str):
    if run_id in _players:
        _players.pop(run_id)[0].terminate()
    return JSONResponse({})


def find_run(run_id: str):
    return next((info for info, _ in find_runs() if info["id"] == run_id), None)


def problem(text: str, code: int = 400):
    return JSONResponse({"error": text}, status_code=code)


@app.post("/api/runs/{run_id}/rename")
async def rename(run_id: str, request: Request):
    name = str((await request.json()).get("name", "")).strip()[:60]
    if not find_run(run_id):
        return problem("No such run", 404)
    names = read_json(NAMES_FILE, {})
    if name:
        names[run_id] = name
    else:
        names.pop(run_id, None)  # back to its original name
    write_json(NAMES_FILE, names)
    return JSONResponse({})


def write_json(path: Path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


@app.get("/api/runs/{run_id}/model")
def download(run_id: str):
    info = find_run(run_id)
    model = model_path(run_folder(run_id)) if info else None
    if model is None:
        return problem("No model saved for this run yet", 404)
    name = re.sub(r"[^\w-]+", "_", info["name"]).strip("_")
    return FileResponse(model, filename=f"{name}_{info['latest']['step']}.pt")


# ─── Starting and stopping runs ──────────────────────────────────────────────

def cluster():
    """(host, folder) while hpc/watch.sh is connected, otherwise None."""
    q = read_json(QUEUE_FILE, {})
    return (q["host"], q["dir"]) if "host" in q and time.time() - q["time"] < 600 else None


def on_cluster(command: str):
    """Run a command through the login hpc/watch.sh already has open."""
    host, folder = cluster()
    control = f"ControlPath={Path.home()}/.ssh/agar-%C"
    done = subprocess.run(["ssh", "-o", control, "-o", "BatchMode=yes", host,
                           f"cd {shlex.quote(folder)} && {command}"],
                          capture_output=True, text=True, timeout=60)
    if done.returncode:
        raise RuntimeError(done.stderr.strip()[-300:] or "The cluster did not answer")
    return done.stdout.strip()


@app.get("/api/winners")
def winners():
    """The best final model of each job array, once its runs have finished."""
    found = []
    for path in sorted(CHECKPOINTS_DIR.glob("hpc_pool_*/best.json")):
        best = read_json(path, None)
        if best and path.with_name("best.pt").exists():
            found.append({**best, "group": path.parent.name[len("hpc_pool_"):]})
    return JSONResponse({"winners": found})


@app.get("/api/winners/{group}/model")
def download_winner(group: str):
    path = CHECKPOINTS_DIR / f"hpc_pool_{group}" / "best.pt"
    if not re.fullmatch(r"\d+", group) or not path.exists():
        return problem("No such model", 404)
    return FileResponse(path, filename=f"best_of_{group}.pt")


@app.get("/api/options")
def options():
    """What the New run form can offer right now."""
    where = cluster()
    return JSONResponse({"cores": os.cpu_count(), "cluster": where and where[0].split("@")[-1],
                         "models": [{"id": i["id"], "name": i["name"]} for i, _ in find_runs() if i["model"]]})


def number(data, key, low, high, kind=float):
    try:
        value = kind(data[key])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"Fill in {key.replace('_', ' ')}")
    if not low <= value <= high:
        raise ValueError(f"{key.replace('_', ' ').capitalize()} must be from {low:g} to {high:g}")
    return value


@app.post("/api/launch")
async def launch(request: Request):
    data = await request.json()
    try:
        name = str(data.get("name", "")).strip() or "run"
        if not re.fullmatch(r"[\w .+-]{1,40}", name):
            raise ValueError("Use only letters, numbers, spaces and . + - _ in the name")
        runs = number(data, "runs", 1, 16, int)
        lr = number(data, "learning_rate", 1e-6, 1e-2)
        boss = number(data, "boss_practice", 0, 1)
        if data.get("where") == "cluster":
            return await asyncio.to_thread(launch_on_cluster, name, runs, lr, boss, data)
        return await asyncio.to_thread(launch_here, name, runs, lr, boss, data)
    except ValueError as err:
        return problem(str(err))
    except (OSError, RuntimeError, subprocess.SubprocessError) as err:
        return problem(f"Could not start it: {err}", 500)


def launch_on_cluster(name, runs, lr, boss, data):
    if cluster() is None:
        raise ValueError("Not connected to the cluster. Run ./hpc/watch.sh first")
    cores = number(data, "cores", 3, 64, int)
    hours = number(data, "hours", 0.1, 47)
    env = {"NAME": name, "LR": f"{lr:g}", "BOSS_PRACTICE": f"{boss:g}", "RUN_HOURS": f"{hours:g}"}
    settings = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    out = on_cluster(f"first=$(bash hpc/reserve.sh {runs}) && {settings} sbatch --array=$first-$((first + {runs} - 1)) --cpus-per-task={cores} "
                     f"--time={int(hours * 60) + 30} hpc/submit.sh")
    return JSONResponse({"message": out + ". It shows here within a minute"})


def launch_here(name, runs, lr, boss, data):
    total = int(number(data, "million_steps", 0.01, 200) * 1e6)
    games = number(data, "games", 1, 32, int)
    bots = str(data.get("bots", "")).strip()
    if not re.fullmatch(r"\d{1,2}(-\d{1,2})?", bots) or (("-" in bots) and int(bots.split("-")[0]) > int(bots.split("-")[1])):
        raise ValueError("Bots must be a number or a range such as 3-6")
    resume = []
    start = data.get("start", "scratch")
    if start != "scratch":
        model = model_path(run_folder(start)) if find_run(start) else None
        if model is None:
            raise ValueError("The model to continue from is gone")
        resume = ["--resume", "start.pt"]
    first, stamp = None, time.strftime("%m%d_%H%M%S")
    for i in range(runs):
        folder = CHECKPOINTS_DIR / f"{MAC_PREFIX}{stamp}_{i + 1}"
        for sub in ("logs", "checkpoints", "models"):
            (folder / sub).mkdir(parents=True)
        # Its own copy of the code, so later edits can't change a run that is going
        shutil.copytree(ROOT / "src", folder / "src", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(ROOT / "train.py", folder)
        if resume:
            shutil.copy(model, folder / "start.pt")
        with open(folder / "train.txt", "w") as log:
            process = subprocess.Popen(
                [sys.executable, "-u", "train.py", "--no-viewer", "--device", "cpu", "--total-steps", str(total),
                 "--save-interval", "100000", "--n-envs", str(games), "--n-steps", str(4096 // games), "--async-envs",
                 "--num-bots", bots, "--lr", f"{lr:g}", "--boss-practice", f"{boss:g}", "--entropy-coef", "0.01", *resume],
                cwd=folder, env={**os.environ, "OMP_NUM_THREADS": "1"}, stdout=log, stderr=log,
                stdin=subprocess.DEVNULL, start_new_session=True)  # carries on if the dashboard closes
        _trainers[process.pid] = process
        if sys.platform == "darwin":  # keep the Mac awake until it ends
            subprocess.Popen(["caffeinate", "-i", "-w", str(process.pid)], start_new_session=True)
        write_json(folder / "logs" / "job.json", {
            "name": name if runs == 1 else f"{name} {i + 1}", "pid": process.pid, "started": time.time(),
            "total_steps": total, "games": games, "bots": bots, "lr": lr, "boss_practice": boss, "start": start})
        first = first or folder.name
    return JSONResponse({"message": f"Started {runs} run{'s' if runs > 1 else ''} on this Mac", "open": first})


@app.post("/api/runs/{run_id}/cancel")
def cancel(run_id: str):
    info = find_run(run_id)
    if info is None or info["status"] not in ("live", "starting", "waiting"):
        return problem("This run is not training")
    try:
        if info.get("mac"):
            pid = read_json(CHECKPOINTS_DIR / run_id / "logs" / "job.json", {})["pid"]
            os.kill(pid, signal.SIGINT)  # it finishes its update, saves and ends
            return JSONResponse({"message": "Stopping. It saves its model first"})
        if info.get("job") and re.fullmatch(r"\d+(_\d+)?", info["job"]):
            if cluster() is None:
                return problem("Not connected to the cluster. Run ./hpc/watch.sh first")
            on_cluster(f"scancel {info['job']}")
            return JSONResponse({"message": "Cancelled. Its tab updates within a minute"})
    except (OSError, RuntimeError, subprocess.SubprocessError) as err:
        return problem(f"Could not stop it: {err}", 500)
    return problem("This run was not started from the page, so it can't be stopped here")


# ─── Leaderboard ─────────────────────────────────────────────────────────────

_board = None  # the process playing the games


@app.get("/api/leaderboard")
def leaderboard():
    data = read_json(BOARD_FILE, None)
    running = _board is not None and _board.poll() is None
    if data:
        data["cut_short"] = data["running"] and not running
        data["running"] = running
    return JSONResponse(data or {"running": running, "rows": []})


@app.post("/api/leaderboard")
async def rank(request: Request):
    global _board
    data = await request.json()
    if _board is not None and _board.poll() is None:
        return problem("A comparison is already running")
    try:
        games = number(data, "games", 5, 200, int)
    except ValueError as err:
        return problem(str(err))
    if data.get("bots") not in ("3-6", "6-12", "10-20", "16-30"):
        return problem("Pick a crowd size")
    entries = []
    for run_id in list(dict.fromkeys(data.get("runs", [])))[:16]:
        info = find_run(run_id)
        model = model_path(run_folder(run_id)) if info else None
        if model:
            entries.append({"id": run_id, "name": info["name"], "model": str(model), "step": info["latest"]["step"]})
    if not entries:
        return problem("Tick at least one run")
    BOARD_FILE.unlink(missing_ok=True)
    _board = subprocess.Popen(["nice", "-n", "10", sys.executable, str(ROOT / "leaderboard.py")],
                              cwd=ROOT, stdin=subprocess.PIPE, text=True, start_new_session=True)
    _board.stdin.write(json.dumps({"bots": data["bots"], "games": games, "out": str(BOARD_FILE), "entries": entries}))
    _board.stdin.close()
    return JSONResponse({})


@app.post("/api/leaderboard/stop")
def stop_ranking():
    if _board is not None and _board.poll() is None:
        os.killpg(_board.pid, signal.SIGTERM)
    return JSONResponse({})


@app.get("/", response_class=HTMLResponse)
def index():
    return _HTML


@app.get("/api/runs")
def get_runs():
    return JSONResponse({"runs": [info for info, _ in find_runs()]})


@app.get("/api/runs/{run_id}")
def get_rows(run_id: str, start: int = 0):
    """A run's rows from `start` on, so the page only fetches what is new."""
    for info, rows in find_runs():
        if info["id"] == run_id:
            return JSONResponse({"rows": rows[max(start, 0):]})
    return JSONResponse({"error": "no such run"}, status_code=404)


# ─── Frontend HTML (single file, no build step) ──────────────────────────────

_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Agar.io training runs</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  :root {
    color-scheme: dark;
    --bg: #111111; --card: #191919; --border: #303030;
    --text: #efefef; --muted: #9c9c9c;
    --good: #0aac23; --critical: #dc3c3d;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font: 14px/1.45 system-ui, sans-serif; }
  header { padding: 16px 24px; border-bottom: 1px solid var(--border); display: flex; align-items: baseline; gap: 16px; }
  h1 { font-size: 18px; font-weight: 600; }
  h2 { font-size: 15px; font-weight: 600; margin: 28px 0 10px; }
  #state { color: var(--muted); }
  #state.bad { color: var(--text); }
  #state.bad::before { content: "⚠ "; color: var(--critical); }
  main { max-width: 1500px; margin: 0 auto; padding: 20px 24px 40px; }

  .scroll { overflow-x: auto; background: var(--card); border: 1px solid var(--border); border-radius: 8px; }
  table { width: 100%; border-collapse: collapse; white-space: nowrap; font-variant-numeric: tabular-nums; }
  th, td { padding: 7px 12px; text-align: right; }
  th { color: var(--muted); font-weight: 500; font-size: 12px; border-bottom: 1px solid var(--border); }
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
  tbody tr:hover { background: #222; }
  td label { display: flex; align-items: center; gap: 8px; cursor: pointer; }
  tr.off td { color: var(--muted); }
  .key { width: 16px; height: 3px; border-radius: 2px; background: transparent; flex: none; }
  .live::before { content: "● "; color: var(--good); }
  .stopped::before { content: "■ "; color: var(--muted); }
  .finished::before { content: "✓ "; color: var(--muted); }
  .waiting::before, .starting::before { content: "○ "; color: var(--muted); }
  [role=tablist] { display: flex; gap: 4px; overflow-x: auto; padding: 0 24px; border-bottom: 1px solid var(--border); }
  [role=tab] { background: none; border: 0; border-bottom: 2px solid transparent; color: var(--muted); font: inherit;
               padding: 10px 12px; cursor: pointer; white-space: nowrap; flex: none; }
  [role=tab]:hover { color: var(--text); }
  [role=tab][aria-selected=true] { color: var(--text); border-bottom-color: var(--text); }
  [role=tab]:focus-visible, button:focus-visible { outline: 2px solid #338ced; outline-offset: -2px; }
  [hidden] { display: none !important; }
  .tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 10px; }
  .tiles div { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; }
  .tiles dt { color: var(--muted); font-size: 12px; }
  .tiles dd { font-size: 18px; font-weight: 600; }
  .watch { margin-top: 14px; display: flex; align-items: center; gap: 12px; color: var(--muted); }
  .watch button { background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 14px; font: inherit; cursor: pointer; }
  .watch button:disabled { color: var(--muted); cursor: default; }
  button, .button { background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 14px; font: inherit; cursor: pointer; text-decoration: none; display: inline-block; }
  button.main { background: #1f5fa8; border-color: #1f5fa8; }
  button:disabled { color: var(--muted); cursor: default; }
  input, select { background: var(--bg); color: var(--text); border: 1px solid #555; border-radius: 6px; padding: 7px 10px; font: inherit; width: 100%; }
  input[type=checkbox], input[type=radio] { width: auto; }
  .wall { display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr)); gap: 14px; }
  .wall .card { padding: 0; overflow: hidden; }
  .wall iframe { width: 100%; aspect-ratio: 16 / 10; border: 0; display: block; background: #0b0f14; }
  .wall header { border: 0; padding: 10px 14px; gap: 10px; justify-content: space-between; }
  .wall header button { padding: 3px 10px; }
  .wall p { padding: 8px 14px 12px; color: var(--text); font-size: 13px; }
  form .fields { display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 14px 18px; margin: 16px 0; }
  form label.field { display: block; } form label.field > span { display: block; margin-bottom: 4px; }
  form small { display: block; color: var(--muted); margin-top: 4px; }
  fieldset { border: 0; display: flex; flex-wrap: wrap; gap: 8px 20px; } legend { margin-bottom: 8px; }
  fieldset label { display: flex; gap: 8px; align-items: center; cursor: pointer; }
  .row { display: flex; flex-wrap: wrap; gap: 12px; align-items: end; margin: 16px 0; } .row label { width: 170px; }
  .winner { display: flex; align-items: center; gap: 14px; margin-bottom: 14px; background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 12px 16px; }
  .winner span { flex: 1; }
  .muted { color: var(--muted); }
  #game { width: 100%; height: 760px; border: 1px solid var(--border); border-radius: 8px; margin-top: 12px; background: var(--card); }
  #notice { color: var(--muted); margin-top: 8px; min-height: 1.45em; }

  .legend { display: flex; flex-wrap: wrap; gap: 6px 20px; margin-top: 12px; }
  .legend span { display: flex; align-items: center; gap: 8px; }
  .charts { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
  @media (max-width: 900px) { .charts { grid-template-columns: minmax(0, 1fr); } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; min-width: 0; }
  .card h3 { font-size: 14px; font-weight: 600; }
  .card p { color: var(--muted); font-size: 12px; min-height: 1.45em; }
  .plot { position: relative; height: 230px; margin-top: 8px; }
  .small .plot { height: 170px; }
  .empty { position: absolute; inset: 0; display: grid; place-items: center; color: var(--muted); background: var(--card); text-align: center; }
  .empty[hidden] { display: none; }
</style>
</head>
<body>
<header><h1>Agar.io training runs</h1><span id="state" role="status">Connecting…</span></header>
<div role="tablist" aria-label="Runs" id="tabs"></div>
<main id="panel" role="tabpanel">
  <section id="one" hidden>
    <dl class="tiles" id="tiles"></dl>
    <div class="watch"><button id="play-button" type="button">Watch it play</button><button id="rename" type="button">Rename</button><a class="button" id="download">Download model</a><button id="cancel" type="button">Stop this run</button><span id="play-note" role="status"></span></div>
    <p class="muted" id="copied" style="margin-top:10px"></p>
    <iframe id="game" title="The newest model playing" hidden></iframe>
  </section>
  <section id="wall" hidden>
    <p class="muted" id="wall-note"></p>
    <div class="wall" id="games"></div>
  </section>
  <section id="board" hidden>
    <form id="board-form">
      <fieldset><legend>Runs to compare</legend><div id="board-runs" style="display:contents"></div></fieldset>
      <div class="row">
        <label class="field"><span>Bots per game</span><select name="bots"><option>3-6<option>6-12<option>10-20<option>16-30</select></label>
        <label class="field"><span>Games per run</span><input name="games" type="number" min="5" max="200" value="40" required></label>
        <button class="main" id="board-go">Play the games</button><button type="button" id="board-stop" hidden>Stop</button>
      </div>
    </form>
    <p id="board-note" role="status" class="muted"></p>
    <div class="scroll" id="board-table" hidden><table><thead><tr><th>Run<th>Against the leader<th>Peak mass<th>Time survived<th>Games survived<th>Cells eaten<th>Reached the boss<th>Beat the boss<th>Steps trained</tr></thead><tbody id="board-rows"></tbody></table></div>
    <p class="muted" style="margin-top:10px">Every run's newest model plays the same starting positions. ± is the uncertainty from the number of games; more games shrink it.</p>
  </section>
  <section id="new" hidden>
    <form id="new-form">
      <fieldset><legend>Where to train</legend>
        <label><input type="radio" name="where" value="mac" checked>This Mac</label>
        <label><input type="radio" name="where" value="cluster">Tufts cluster</label>
      </fieldset>
      <div class="fields">
        <label class="field"><span>Name</span><input name="name" maxlength="40" placeholder="lower learning rate"></label>
        <label class="field"><span>Number of runs</span><input name="runs" type="number" min="1" max="16" value="1" required><small id="runs-note"></small></label>
        <label class="field"><span>Start from</span><select name="start"></select></label>
        <label class="field"><span>Learning rate</span><input name="learning_rate" type="number" step="any" min="0.000001" max="0.01" value="0.0003" required><small>0.0003 from scratch, 0.0001 to continue a model</small></label>
        <label class="field"><span>Boss practice</span><input name="boss_practice" type="number" step="0.05" min="0" max="1" value="0.3" required><small>Share of games that start at the boss fight</small></label>
        <label class="field" data-for="mac"><span>Steps, in millions</span><input name="million_steps" type="number" step="any" min="0.01" max="200" value="2" required></label>
        <label class="field" data-for="mac"><span>Bots per game</span><input name="bots" value="3-6" pattern="\d{1,2}(-\d{1,2})?" required><small>A number, or a range such as 3-6</small></label>
        <label class="field" data-for="mac"><span>Games in parallel, per run</span><input name="games" type="number" min="1" max="32" value="8" required><small id="cores-note"></small></label>
        <label class="field" data-for="cluster"><span>Cores per run</span><input name="cores" type="number" min="3" max="64" value="24" required><small>One game per core, 2 for the trainer</small></label>
        <label class="field" data-for="cluster"><span>Hours per run</span><input name="hours" type="number" step="any" min="0.1" max="47" value="15" required></label>
      </div>
      <button class="main" id="new-go">Start</button>
      <p id="new-note" role="status" style="margin-top:12px"></p>
    </form>
  </section>
  <section id="all">
  <div id="winners"></div>
  <div class="scroll"><table>
    <thead><tr id="head"></tr></thead>
    <tbody id="runs"></tbody>
  </table></div>
  <p id="notice"></p>
  <div class="legend" id="legend"></div>
  </section>
  <div id="charts">
  <h2>How well it plays</h2>
  <div class="charts" id="play"></div>
  <h2>How the learning is going</h2>
  <div class="charts small" id="learn"></div>
  </div>
</main>

<script>
// One colour per group of runs. Validated as a set on this dark surface, in this order.
const COLORS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'];
const $ = id => document.getElementById(id);
const num = (v, d = 0) => v == null || !isFinite(v) ? '—'
  : v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const steps = v => v >= 1e6 ? (v / 1e6).toFixed(2) + 'M' : v >= 1e3 ? Math.round(v / 1e3) + 'k' : num(v);
const mins = s => s == null ? '—' : s < 3600 ? Math.ceil(s / 60) + ' min' : (s / 3600).toFixed(1) + ' h';

const METRICS = [
  { key: 'ep_length_mean', at: 'play', title: 'Episode length', sub: 'Steps survived, average of the last 100 episodes', d: 0 },
  { key: 'ep_peak_mass_mean', at: 'play', title: 'Peak mass', sub: 'Largest mass reached, average of the last 100 episodes', d: 1 },
  { key: 'ep_cells_eaten_mean', at: 'play', title: 'Opponent cells eaten', sub: 'Per episode, average of the last 100 episodes', d: 2 },
  { key: 'ep_reward_mean', at: 'play', title: 'Episode reward', sub: 'Only comparable between runs that use the same reward rules', d: 2 },
  { key: 'ep_bots_beaten_mean', at: 'play', title: 'Starting bots finished off', sub: 'Share of the starting bots, average of the last 100 episodes. The boss needs about 0.4', d: 2 },
  { key: 'practice_win_rate', at: 'play', title: 'Boss practice win rate', sub: 'Share of the last 100 games that started at the boss fight', d: 2 },
  { key: 'practice_level', at: 'play', title: 'Boss practice difficulty', sub: '0 is easiest, 1 is a real boss fight. It follows the agent, aiming for 55% wins', d: 2 },
  { key: 'real_peak_mass_mean', at: 'play', title: 'Peak mass, real-game conditions', sub: 'Average of the last 100 games with the map edge hidden and late actions (group B)', d: 0 },
  { key: 'ep_splits_mean', at: 'play', title: 'Splits per game', sub: 'Average of the last 100 episodes', d: 1 },
  { key: 'split_hit_rate', at: 'play', title: 'Splits that led to a kill', sub: 'Share of splits in the last 100 episodes followed by a kill within a second', d: 3 },
  { key: 'entropy', at: 'learn', title: 'Entropy', sub: 'How random its choices are', d: 3 },
  { key: 'approx_kl', at: 'learn', title: 'KL divergence', sub: 'How much the policy changes per update', d: 4 },
  { key: 'value_loss', at: 'learn', title: 'Value loss', sub: 'Error in predicting future reward', d: 3 },
  { key: 'policy_loss', at: 'learn', title: 'Policy loss', sub: 'PPO objective', d: 4 },
];
const COLUMNS = [
  ['Run'], ['Status'],
  ['Steps', r => steps(r.latest.step) + (r.latest.total_steps ? ' / ' + steps(r.latest.total_steps) : '')],
  ['Steps/s', r => num(r.speed)],
  ['Time left', r => mins(r.eta)],
  ['Episodes', r => num(r.latest.episodes)],
  ['Episode length', r => num(r.latest.ep_length_mean)],
  ['Peak mass', r => num(r.latest.ep_peak_mass_mean, 1)],
  ['Cells eaten', r => num(r.latest.ep_cells_eaten_mean, 2)],
  ['Reward', r => num(r.latest.ep_reward_mean, 2)],
  ['Entropy', r => num(r.latest.entropy, 3)],
  ['KL', r => num(r.latest.approx_kl, 4)],
  ['Clip fraction', r => num(r.latest.clip_frac, 3)],
  ['Learning rate', r => r.latest.lr == null ? '—' : r.latest.lr.toExponential(1)],
];

// ── State ──
let runs = [];
const rows = {};       // run id -> rows fetched so far
const colorOf = {};    // group -> colour, kept for as long as the group is shown
let shown = {};        // run id -> true/false, remembered between visits
try { shown = JSON.parse(localStorage.getItem('shownRuns')) || {}; } catch (_) {}
let hovered = null;

const PAGES = { all: 'All runs', wall: 'Live wall', board: 'Leaderboard', new: 'New run' };
let view = location.hash.slice(1) || 'all';  // one of PAGES, or the id of the run whose tab is open

const active = () => runs.filter(r => shown[r.id]);
const opened = () => runs.find(r => r.id === view);
const charted = () => view === 'all' ? active() : runs.filter(r => r.id === view);

function show(run, on) {
  if (on && !colorOf[run.group]) {
    const free = COLORS.find(c => !Object.values(colorOf).includes(c));
    if (!free) return false;
    colorOf[run.group] = free;
  }
  shown[run.id] = on;
  if (!on && !active().some(r => r.group === run.group)) delete colorOf[run.group];
  return true;
}

function save() {
  try { localStorage.setItem('shownRuns', JSON.stringify(shown)); } catch (_) {}
}

// ── Charts ──
// For the hovered x, pick each run's nearest point, skipping runs that had ended by then
Chart.Interaction.modes.perRun = (chart, e) => {
  const x = chart.scales.x.getValueForPixel(e.x), hits = [];
  chart.data.datasets.forEach((ds, datasetIndex) => {
    const pts = ds.data;
    if (!pts.length) return;
    let lo = 0, hi = pts.length - 1;
    while (lo < hi) { const m = (lo + hi) >> 1; pts[m].x < x ? lo = m + 1 : hi = m; }
    if (lo && x - pts[lo - 1].x < pts[lo].x - x) lo--;
    const spacing = pts.length > 1 ? (pts[pts.length - 1].x - pts[0].x) / (pts.length - 1) : Infinity;
    if (Math.abs(pts[lo].x - x) <= 2 * spacing)
      hits.push({ element: chart.getDatasetMeta(datasetIndex).data[lo], datasetIndex, index: lo });
  });
  return hits;
};
// In a run's own tab, mark where each stage began and how many bots it has
const stageLines = { id: 'stageLines', beforeDatasetsDraw(chart) {
  const stages = view === 'all' ? [] : opened()?.stages || [];
  if (stages.length < 2 && !guided(opened()).length) return;
  const { ctx, chartArea: a, scales: { x } } = chart;
  ctx.save(); ctx.font = '11px system-ui'; ctx.fillStyle = '#9c9c9c'; ctx.strokeStyle = '#555'; ctx.setLineDash([3, 3]);
  let last = -Infinity;
  stages.forEach((s, i) => {
    const px = x.getPixelForValue(s.start);
    if (px < a.left - 1 || px > a.right) return;
    if (i) { ctx.beginPath(); ctx.moveTo(px, a.top); ctx.lineTo(px, a.bottom); ctx.stroke(); }
    const text = s.bots + ' bots', w = ctx.measureText(text).width;
    if (px > last + 6 && px + w + 4 < a.right && s.bots !== stages[i - 1]?.bots) { ctx.fillText(text, px + 4, a.top + 10); last = px + w + 4; }
  });
  // A triangle where the run started taking guidance from a better run
  ctx.setLineDash([]); ctx.fillStyle = '#efefef';
  for (const e of guided(opened())) {
    const px = x.getPixelForValue(e.step);
    if (px < a.left || px > a.right) continue;
    ctx.beginPath(); ctx.moveTo(px - 5, a.bottom); ctx.lineTo(px + 5, a.bottom); ctx.lineTo(px, a.bottom - 8); ctx.fill();
  }
  ctx.restore();
} };
const guided = r => (r?.exchanges || []).filter(e => e.action === 'guided');
const crosshair = { id: 'crosshair', beforeDatasetsDraw(chart) {
  const hit = chart.tooltip?.getActiveElements()[0];
  if (!hit) return;
  const { ctx, chartArea: a } = chart;
  ctx.save(); ctx.strokeStyle = '#666'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(hit.element.x, a.top); ctx.lineTo(hit.element.x, a.bottom); ctx.stroke(); ctx.restore();
} };

for (const m of METRICS) {
  const card = document.createElement('div');
  card.className = 'card';
  card.innerHTML = '<h3></h3><p></p><div class="plot"><canvas role="img"></canvas><div class="empty" hidden>Not recorded by the runs shown</div></div>';
  card.querySelector('h3').textContent = m.title;
  m.note = card.querySelector('p');
  m.empty = card.querySelector('.empty');
  const canvas = card.querySelector('canvas');
  canvas.setAttribute('aria-label', m.title + ' by training step. Latest values are at the top of the page.');
  $(m.at).append(card);
  m.chart = new Chart(canvas, {
    type: 'line', data: { datasets: [] }, plugins: [stageLines, crosshair],
    options: {
      animation: false, maintainAspectRatio: false, parsing: false, normalized: true,
      interaction: { mode: 'perRun', intersect: false },
      elements: { line: { borderWidth: 2 }, point: { radius: 0, hoverRadius: 4 } },
      plugins: {
        legend: { display: false },
        tooltip: {
          usePointStyle: true, boxHeight: 2, itemSort: (a, b) => b.parsed.y - a.parsed.y,
          callbacks: {
            title: items => items.length ? 'Step ' + num(items[0].parsed.x) : '',
            label: i => ' ' + num(i.parsed.y, m.d) + '   ' + i.dataset.label,
            labelPointStyle: () => ({ pointStyle: 'line', rotation: 0 }),
          },
        },
      },
      scales: {
        x: { type: 'linear', min: 0, ticks: { color: '#9c9c9c', maxTicksLimit: 7, callback: steps }, grid: { display: false }, border: { color: '#444' } },
        y: { ticks: { color: '#9c9c9c', maxTicksLimit: 6 }, grid: { color: '#2a2a2a' }, border: { display: false } },
      },
    },
  });
}

let drawn = '';
function drawCharts() {
  const on = charted();
  const now = JSON.stringify([view, hovered, guided(opened()).length, on.map(r => [r.id, r.name, colorOf[r.group], rows[r.id]?.length])]);
  if (now === drawn) return;  // nothing new: redrawing many long runs is slow
  drawn = now;
  for (const m of METRICS) {
    const missing = [];
    m.chart.data.datasets = on.flatMap(r => {
      const data = (rows[r.id] || []).filter(p => p[m.key] != null).map(p => ({ x: p.step, y: p[m.key] }));
      if (!data.length) { if (rows[r.id]?.length) missing.push(r.name); return []; }
      const color = colorOf[r.group] || COLORS[0], dim = hovered && hovered !== r.id;
      return [{ label: r.name, data, borderColor: dim ? color + '33' : color,
                pointHoverBackgroundColor: color, borderWidth: hovered === r.id ? 3 : 2,
                pointRadius: data.length === 1 ? 4 : 0, backgroundColor: color }];
    });
    const any = m.chart.data.datasets.length > 0;
    m.empty.hidden = any || !missing.length;
    m.note.textContent = m.sub + (any && missing.length ? '. Not recorded by: ' + missing.join('; ') : '');
    m.chart.update('none');
  }
}

// ── Table and legend ──
$('head').append(...COLUMNS.map(([title]) => Object.assign(document.createElement('th'), { textContent: title, scope: 'col' })));

const tableRows = {};  // run id -> its <tr>, reused so a click is never lost to a refresh
function tableRow(r) {
  if (tableRows[r.id]) return tableRows[r.id];
  const tr = document.createElement('tr');
  COLUMNS.forEach(() => tr.insertCell());
  const label = document.createElement('label'), box = document.createElement('input');
  const key = document.createElement('span'), name = document.createElement('span');
  box.type = 'checkbox'; key.className = 'key';
  label.append(box, key, name);
  tr.cells[0].append(label);
  box.onchange = () => {
    const run = runs.find(x => x.id === r.id);
    const ok = run && show(run, box.checked);
    $('notice').textContent = ok ? '' : 'Only 8 groups fit on the charts at once. Untick one first.';
    save(); draw(); if (ok) refresh();
  };
  tr.onmouseenter = () => { if (shown[r.id]) { hovered = r.id; drawCharts(); } };
  tr.onmouseleave = () => { if (hovered) { hovered = null; drawCharts(); } };
  return tableRows[r.id] = tr;
}

// ── Tabs: every cluster job from the last 3 days, and anything training now ──
const STATUS = { live: 'Training', finished: 'Finished', stopped: 'Stopped early', waiting: 'Waiting in the queue', starting: 'Starting' };
const tabOf = {};
function drawTabs() {
  const recent = r => Date.now() / 1000 - r.modified < 3 * 86400;
  const tabbed = runs.filter(r => r.id === view || (r.status === 'live' || r.status === 'starting' || ((r.job || r.mac) && recent(r))))
    .sort((a, b) => !(a.job || a.mac) - !(b.job || b.mac) || a.name.localeCompare(b.name, undefined, { numeric: true }));
  if (!PAGES[view] && !opened()) view = 'all';
  const list = [...Object.entries(PAGES).map(([id, name]) => ({ id, name })), ...tabbed].map(r => {
    let t = tabOf[r.id];
    if (!t) {
      t = tabOf[r.id] = document.createElement('button');
      t.type = 'button'; t.setAttribute('role', 'tab'); t.setAttribute('aria-controls', 'panel'); t.id = 'tab-' + r.id;
      t.append(document.createElement('span'));
      t.onclick = () => openTab(r.id);
    }
    const span = t.firstChild, selected = r.id === view;
    span.className = r.status || ''; span.title = STATUS[r.status] || ''; span.textContent = r.name;
    t.setAttribute('aria-label', r.status ? `${r.name}, ${STATUS[r.status]}` : r.name);
    t.setAttribute('aria-selected', selected); t.tabIndex = selected ? 0 : -1;
    return t;
  });
  const bar = $('tabs');
  if (list.length !== bar.children.length || list.some((t, i) => bar.children[i] !== t)) bar.replaceChildren(...list);
  $('panel').setAttribute('aria-labelledby', 'tab-' + view);
}
function openTab(id) {
  if (id === view) return;
  hideGame(); hideWall(); view = id; hovered = null; $('play-note').textContent = '';
  history.replaceState(null, '', id === 'all' ? location.pathname : '#' + id);
  window.scrollTo(0, 0); draw(); refresh();
}
$('tabs').onkeydown = e => {
  const all = [...$('tabs').children], i = all.indexOf(document.activeElement);
  const j = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: all.length - 1 }[e.key];
  if (i < 0 || j === undefined) return;
  e.preventDefault();
  const t = all[(j + all.length) % all.length];
  t.click(); t.focus();
};

// ── One run's tab ──
const pct = v => v == null ? '—' : num(100 * v, v && v < 0.1 ? 1 : 0) + '%';
const TILES = [
  ['Status', r => STATUS[r.status]],
  ['Stage', r => r.stage && r.stage !== 'finished' ? r.stage.replace(/_/g, ' ') : r.stages?.length ? r.stages.length + ' done' : '—', r => r.job],
  ['Bots', r => r.latest.num_bots ?? '—'],
  ['Games in parallel', r => num(r.games), r => r.games],
  ['Steps', r => steps(r.latest.step) + (r.latest.total_steps ? ' / ' + steps(r.latest.total_steps) : '')],
  ['Steps/s', r => num(r.speed)],
  ['Time left', r => mins(r.eta)],
  ['Last update', r => r.age == null ? '—' : r.age < 90 ? Math.round(r.age) + ' s ago' : mins(r.age) + ' ago'],
  ['Peak mass', r => num(r.latest.ep_peak_mass_mean, 1)],
  ['Episode length', r => num(r.latest.ep_length_mean)],
  ['Cells eaten per game', r => num(r.latest.ep_cells_eaten_mean, 2)],
  ['Boss practice wins', r => pct(r.latest.practice_win_rate)],
  ['Games reaching the boss', r => pct(r.latest.ep_boss_seen_mean)],
  ['Learning rate', r => r.latest.lr == null ? '—' : r.latest.lr.toExponential(1)],
  ['Place among its runs', r => { const e = r.exchanges.at(-1); return e.rank ? `${e.rank} of ${e.of}` : '—'; }, r => r.exchanges?.length],
  ['Guided by a better run', r => { const n = guided(r).length; return n + (n === 1 ? ' time' : ' times'); }, r => r.exchanges?.length],
];
function drawOne() {
  const r = opened();
  $('one').hidden = !r; $('charts').hidden = !r && view !== 'all';
  for (const page in PAGES) $(page).hidden = view !== page;
  if (!r) return;
  $('tiles').replaceChildren(...TILES.filter(([, , when]) => !when || when(r)).map(([title, value]) => {
    const box = document.createElement('div');
    box.append(Object.assign(document.createElement('dt'), { textContent: title }), Object.assign(document.createElement('dd'), { textContent: value(r) }));
    return box;
  }));
  const took = guided(r);
  $('copied').hidden = !took.length;
  $('copied').textContent = took.length ? '▲ Guided by a better run: ' + took.slice(-4).reverse().map(e => `${runs.find(x => x.job === e.from)?.name || e.from} at ${steps(e.step)} steps`).join(', ') + (took.length > 4 ? `, and ${took.length - 4} earlier` : '') : '';
  $('cancel').hidden = !(r.mac || r.job) || !['live', 'starting', 'waiting'].includes(r.status);
  $('download').hidden = !r.model; $('download').href = `/api/runs/${r.id}/model`;
  if (autoplay && r.model && !playing && !starting && !playError) watchGame();
  if (!playing) {
    $('play-button').disabled = !r.model || starting;
    const soon = 'The game shows here once its first model is saved', note = $('play-note');
    if (!r.model && !note.textContent) note.textContent = soon;
    else if (r.model && note.textContent === soon) note.textContent = '';
  }
}
let autoplay = true;  // open the game with the tab, until it is stopped by hand
let playing = null, starting = false, playError = false;
function hideGame() {
  if (playing) stopGame(playing);
  playing = null; playError = false;
  $('game').hidden = true; $('game').src = 'about:blank';
  $('play-button').textContent = 'Watch it play'; $('play-note').textContent = '';
}
$('play-button').onclick = () => playing ? (autoplay = false, hideGame()) : (autoplay = true, watchGame());
async function watchGame() {
  const id = view;
  starting = true; playError = false; $('play-button').disabled = true; $('play-note').textContent = 'Starting the live view…';
  try {
    const data = await send(`/api/runs/${id}/play`);
    if (id !== view) { if (!wall[id]) stopGame(id); return; }
    playing = id;
    $('game').src = `http://${location.hostname}:${data.port}`; $('game').hidden = false;
    $('play-button').textContent = 'Stop watching'; $('play-note').textContent = 'Playing the newest saved model';
  } catch (err) {
    playError = true; $('play-note').textContent = err.message;
  } finally { starting = false; $('play-button').disabled = false; }
}
window.addEventListener('pagehide', () => { if (playing) stopGame(playing); hideWall(); });

// Every change goes through here. The header proves the request came from this page.
async function send(url, data) {
  const r = await fetch(url, { method: 'POST', headers: { 'x-dashboard': '1', 'content-type': 'application/json' }, body: JSON.stringify(data || {}) });
  const reply = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(reply.error || 'That did not work');
  return reply;
}
const stopGame = id => fetch(`/api/runs/${id}/stop`, { method: 'POST', headers: { 'x-dashboard': '1' }, keepalive: true }).catch(() => {});

$('rename').onclick = async () => {
  const r = opened(), name = r && prompt('New name for this run. Leave it empty to go back to the original.', r.name);
  if (name == null) return;
  try { await send(`/api/runs/${r.id}/rename`, { name }); refresh(); } catch (err) { $('play-note').textContent = err.message; }
};
$('cancel').onclick = async () => {
  const r = opened();
  if (!r || !confirm(r.mac ? `Stop "${r.name}"? It saves its model first.`
    : `Cancel "${r.name}" on the cluster? It keeps the last model it saved, which can be up to 1 million steps old.`)) return;
  $('cancel').disabled = true;
  try { $('play-note').textContent = (await send(`/api/runs/${r.id}/cancel`)).message; refresh(); }
  catch (err) { $('play-note').textContent = err.message; }
  $('cancel').disabled = false;
};

// ── Live wall: every run that is training, playing side by side ──
const WALL_MAX = 9;
const wall = {};  // run id -> { card, bots }
function hideWall() {
  for (const id in wall) { stopGame(id); wall[id].card.remove(); delete wall[id]; }
}
async function wallGame(r) {
  const w = wall[r.id];
  w.bots = r.latest.num_bots;
  try {
    const { port } = await send(`/api/runs/${r.id}/play`);
    if (wall[r.id] !== w) { if (playing !== r.id) stopGame(r.id); return; }
    w.card.querySelector('iframe').src = `http://${location.hostname}:${port}/#small`;
  } catch (err) { w.error = err.message; }
}
function drawWall() {
  if (view !== 'wall') return;
  const live = runs.filter(r => r.status === 'live');
  const list = live.filter(r => r.model).slice(0, WALL_MAX);
  $('wall-note').textContent = !live.length ? 'Nothing is training. Start something in the New run tab.'
    : !list.length ? 'The games show here once the first models are saved.'
    : live.length > list.length ? `Showing ${list.length} of ${live.length} runs. ${live.filter(r => r.model).length > WALL_MAX ? 'More would slow this Mac down.' : 'The rest have not saved a model yet.'}` : '';
  for (const id in wall) if (!list.some(r => r.id === id)) { stopGame(id); wall[id].card.remove(); delete wall[id]; }
  for (const r of list) {
    if (!wall[r.id]) {
      const card = document.createElement('div');
      card.className = 'card';
      card.innerHTML = '<header><h3></h3><button type="button">Open</button></header><iframe></iframe><p></p>';
      card.querySelector('button').onclick = () => openTab(r.id);
      card.querySelector('iframe').title = r.name + ' playing';
      $('games').append(card);
      wall[r.id] = { card };
      wallGame(r);
    } else if (wall[r.id].bots !== r.latest.num_bots) wallGame(r);  // a new stage: show its crowd
    const { card, error } = wall[r.id];
    card.querySelector('h3').textContent = r.name;
    card.querySelector('button').setAttribute('aria-label', 'Open ' + r.name);
    card.querySelector('p').textContent = error || [`Peak mass ${num(r.latest.ep_peak_mass_mean)}`,
      `${steps(r.latest.step)} steps`, `${r.latest.num_bots ?? '?'} bots`,
      r.stage && r.stage.replace(/_/g, ' '), r.eta != null && mins(r.eta) + ' left',
      guided(r).length && `▲ guided by a better run ${guided(r).length}×`].filter(Boolean).join(' · ');
  }
}

// ── The best final model of each group of runs ──
async function drawWinners() {
  if (view !== 'all') return;
  const list = (await getJSON('/api/winners')).winners;
  $('winners').replaceChildren(...list.map(w => {
    const box = document.createElement('div'), text = document.createElement('span'), link = document.createElement('a');
    box.className = 'winner';
    text.textContent = `Best of job ${w.group}: ${runs.find(r => r.job === w.from)?.name || w.from}, peak mass ${num(w.score)}`
      + (w.error != null ? ` ± ${num(w.error)}` : '') + (w.games ? ` over ${w.games} games` : '');
    link.className = 'button'; link.textContent = 'Download model'; link.href = `/api/winners/${w.group}/model`;
    box.append(text, link);
    return box;
  }));
}

// ── Leaderboard ──
const boxes = {};
function cell(tr, text) { tr.insertCell().textContent = text; }
async function drawBoard() {
  if (view !== 'board') return;
  const usable = runs.filter(r => r.model);
  for (const r of usable) if (!boxes[r.id]) {
    const label = document.createElement('label'), box = document.createElement('input');
    box.type = 'checkbox'; box.value = r.id; box.checked = !!(r.job || r.mac || r.status === 'live');
    label.append(box, document.createElement('span'));
    $('board-runs').append(label); boxes[r.id] = label;
  }
  for (const id in boxes) {
    const r = usable.find(x => x.id === id);
    if (r) boxes[id].lastChild.textContent = r.name; else { boxes[id].remove(); delete boxes[id]; }
  }
  const b = await getJSON('/api/leaderboard');
  $('board-go').disabled = b.running; $('board-stop').hidden = !b.running;
  $('board-table').hidden = !b.rows.length;
  if (!b.total) { if (b.running) $('board-note').textContent = 'Starting…'; return; }
  $('board-note').textContent = b.running ? `Played ${b.done} of ${b.total} games with ${b.bots} bots. The order can still change.`
    : `${b.cut_short ? `Stopped after ${b.done} of ${b.total} games` : `${b.games} games per run`}, ${b.bots} bots, ${new Date(b.started * 1000).toLocaleString()}`;
  const top = b.rows[0];
  $('board-rows').replaceChildren(...b.rows.map((r, i) => {
    const tr = document.createElement('tr');
    const close = r.error == null || top.error == null || top.peak - r.peak < 2 * Math.hypot(r.error, top.error);
    cell(tr, r.name); cell(tr, !i ? 'Leader' : close ? 'Too close to call' : 'Behind');
    cell(tr, num(r.peak) + (r.error == null ? '' : ' ± ' + num(r.error))); cell(tr, num(r.secs) + ' s'); cell(tr, pct(r.survived));
    cell(tr, num(r.kills, 2)); cell(tr, `${r.boss} of ${r.games}`); cell(tr, `${r.boss_won} of ${r.games}`);
    cell(tr, r.step == null ? '—' : steps(r.step));
    return tr;
  }));
}
$('board-form').onsubmit = async e => {
  e.preventDefault();
  const f = e.target;
  try {
    await send('/api/leaderboard', { bots: f.bots.value, games: f.games.value, runs: [...$('board-runs').querySelectorAll('input:checked')].map(x => x.value) });
    $('board-note').textContent = 'Starting…'; $('board-table').hidden = true; refresh();
  } catch (err) { $('board-note').textContent = err.message; }
};
$('board-stop').onclick = () => send('/api/leaderboard/stop').then(refresh);

// ── New run ──
const form = $('new-form');
let offers = null, lrTouched = false;
async function drawNew() {
  if (view !== 'new') return;
  offers = await getJSON('/api/options');
  const onMac = form.where.value === 'mac';
  const choices = onMac ? [['scratch', 'From scratch'], ...offers.models.map(m => [m.id, m.name])]
    : [['scratch', 'From scratch']];
  const key = JSON.stringify(choices);
  if (form.start.dataset.key !== key) {
    const before = form.start.value;
    form.start.replaceChildren(...choices.map(([v, t]) => new Option(t, v)));
    if (choices.some(c => c[0] === before)) form.start.value = before;
    form.start.dataset.key = key;
    suggestRate();
  }
  form.querySelectorAll('[data-for]').forEach(l => {
    const on = l.dataset.for === form.where.value;
    l.hidden = !on; l.querySelector('input').disabled = !on;
  });
  $('runs-note').textContent = onMac || form.runs.value < 4 ? 'Same settings, but each learns its own separate model'
    : 'Every million steps, runs outside the top quarter are guided by a clearly better one';
  const want = form.runs.value * form.games.value;
  $('cores-note').textContent = `${num(want)} games on ${offers.cores} cores` + (want > offers.cores - 2 ? '. More than this Mac can run at full speed' : '');
  $('new-go').disabled = sending || (!onMac && !offers.cluster);
  if (!onMac && !offers.cluster) $('new-note').textContent = 'Not connected to Tufts. Upload the zip, then run ./hpc/watch.sh in the project folder.';
  else if ($('new-note').textContent.startsWith('Not connected')) $('new-note').textContent = '';
}
function suggestRate() { if (!lrTouched) form.learning_rate.value = form.start.value === 'scratch' ? 0.0003 : 0.0001; }
let sending = false;
form.learning_rate.oninput = () => { lrTouched = true; };
form.start.onchange = suggestRate;
form.onchange = form.oninput = () => drawNew().catch(() => {});
form.onsubmit = async e => {
  e.preventDefault();
  const data = Object.fromEntries(new FormData(form));
  const n = +data.runs, many = `${n} run${n > 1 ? 's' : ''}`;
  if (data.where === 'cluster' && !confirm(`Submit ${many} to Tufts, with ${data.cores} cores each for ${data.hours} hours?`)) return;
  sending = true; $('new-go').disabled = true; $('new-note').textContent = 'Starting…';
  try {
    const reply = await send('/api/launch', data);
    $('new-note').textContent = reply.message;
    if (reply.open && n === 1) { await refresh(); openTab(reply.open); } else if (reply.open) openTab('wall');
  } catch (err) { $('new-note').textContent = err.message; }
  sending = false; refresh();
};

function draw() {
  drawTabs(); drawOne(); drawWall();
  for (const page of [drawBoard, drawNew, drawWinners]) page().catch(err => console.error(err));
  const list = runs.map(r => {
    const tr = tableRow(r), [box, key, name] = tr.cells[0].firstChild.children;
    tr.className = shown[r.id] ? '' : 'off';
    box.checked = !!shown[r.id];
    key.style.background = shown[r.id] ? colorOf[r.group] : '';
    name.textContent = r.name;
    tr.cells[1].innerHTML = '<span></span>';
    tr.cells[1].firstChild.className = r.status;
    tr.cells[1].firstChild.textContent = STATUS[r.status];
    COLUMNS.forEach(([, value], i) => { if (value) tr.cells[i].textContent = value(r); });
    return tr;
  });
  const body = $('runs');
  if (list.length !== body.children.length || list.some((tr, i) => body.children[i] !== tr)) body.replaceChildren(...list);

  $('legend').replaceChildren(...[...new Set(active().map(r => r.group))].map(g => {
    const item = document.createElement('span'), key = document.createElement('i');
    const n = active().filter(r => r.group === g).length;
    key.className = 'key'; key.style.background = colorOf[g];
    item.append(key, g + (n > 1 ? ` (${n} runs)` : ''));
    return item;
  }));
  drawCharts();
}

// ── Polling ──
const getJSON = async url => {
  const r = await fetch(url, { signal: AbortSignal.timeout(10000) });
  if (!r.ok) throw new Error(url + ' returned ' + r.status);
  return r.json();
};

let busy = false, again = false;
async function refresh() {
  if (busy) { again = true; return; }
  busy = true;
  try {
    const order = { live: 0, starting: 0, waiting: 0, finished: 1, stopped: 1 };
    runs = (await getJSON('/api/runs')).runs.sort((a, b) =>
      order[a.status] - order[b.status] || (!order[a.status] ? a.name.localeCompare(b.name, undefined, { numeric: true }) : b.modified - a.modified));
    // A run seen for the first time is shown if it is training
    for (const r of runs) if (!(r.id in shown) && r.n_rows) shown[r.id] = r.status === 'live';
    if (runs.length && !active().length && !Object.keys(colorOf).length && !refresh.ran) shown[runs[0].id] = true;
    refresh.ran = true;
    for (const r of active()) if (!show(r, true)) shown[r.id] = false;
    save();
    await Promise.all(charted().map(async r => {
      const have = rows[r.id]?.length || 0;
      if (have === r.n_rows) return;
      const start = have < r.n_rows ? have : 0;  // fewer rows than before: the file was rewritten
      const fresh = (await getJSON(`/api/runs/${r.id}?start=${start}`)).rows;
      rows[r.id] = (start ? rows[r.id] : []).concat(fresh);
    }));
    const live = runs.filter(r => r.status === 'live');
    $('state').className = '';
    $('state').textContent = live.length
      ? `${live.length} training, last update ${Math.round(Math.min(...live.map(r => r.age)))} s ago`
      : runs.length ? 'Nothing is training' : 'No runs found yet';
    draw();
  } catch (err) {
    console.error(err);
    $('state').className = 'bad';
    $('state').textContent = 'Lost contact with dashboard.py. Numbers below are out of date.';
  } finally {
    busy = false;
    if (again) { again = false; refresh(); }
  }
}
refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--host", default="127.0.0.1")
    args = p.parse_args()
    HOSTS.add(args.host)
    print(f"Dashboard → http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
