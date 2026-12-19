#!/bin/bash
# watch.sh - follow every training job on the cluster from this Mac.
#
#   ./hpc/watch.sh
#
# Copies each job's log and newest model into checkpoints/hpc_job_<id> every minute and opens
# the dashboard, http://127.0.0.1:7860, with a tab per job. Jobs still in the queue show too.
# You log in once; Ctrl+C stops watching, and training carries on regardless.
HPC_HOST="${HPC_HOST:-login-prod.pax.tufts.edu}"
HPC_DIR="${HPC_DIR:-agar-boss}"
EVERY="${EVERY:-60}"
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
URL=http://127.0.0.1:7860
mkdir -p checkpoints

SSH_OPTS="-o ControlMaster=auto -o ControlPath=$HOME/.ssh/agar-%C -o ControlPersist=12h -o ServerAliveInterval=60"
echo "Logging in to $HPC_HOST..."
ssh $SSH_OPTS "$HPC_HOST" true || { echo "Login failed"; exit 1; }
# BatchMode: if the login expires, report it instead of hanging on a prompt
QUIET="$SSH_OPTS -o BatchMode=yes"

DASH=""
trap 'kill $DASH 2>/dev/null; exit 0' INT TERM
# Leave a dashboard that is already open alone
if ! curl -s -o /dev/null "$URL"; then
    $PY dashboard.py &
    DASH=$!
    sleep 3
fi
command -v open > /dev/null && open "$URL"

while true; do
    # First the queue as "Q <array job> <task> <id> <state>", then one "R <folder>" per job
    if LIST=$(ssh $QUIET "$HPC_HOST" "squeue -h -r -u \$USER -n rl-agario -o 'Q %F %K %A %T' && echo OK; cd $HPC_DIR/runs 2>/dev/null && ls -d job_* 2>/dev/null | sed 's/^/R /'; ls -d pool_*/best.json 2>/dev/null | sed 's#^#B #; s#/best.json##'; true"); then
        if grep -q '^OK$' <<< "$LIST"; then
            $PY - "$LIST" "$HPC_HOST" "$HPC_DIR" <<'PY'
import json, os, sys, time
jobs = {}
for line in sys.argv[1].splitlines():
    if line.startswith("Q "):
        _, array, task, job, state = line.split()
        jobs[f"{array}_{task}" if task.isdigit() else job] = state
tmp = "checkpoints/hpc_queue.tmp"
json.dump({"time": time.time(), "jobs": jobs, "host": sys.argv[2], "dir": sys.argv[3]}, open(tmp, "w"))
os.replace(tmp, "checkpoints/hpc_queue.json")
PY
        fi
        COPIED=0 FAILED=0
        for JOB in $(sed -n 's/^R //p' <<< "$LIST"); do
            LOCAL="checkpoints/hpc_$JOB"
            [ "$(cat "$LOCAL/stage.txt" 2>/dev/null)" = finished ] && [ -f "$LOCAL/.done" ] && continue
            mkdir -p "$LOCAL"
            # The log is the part that matters; the model only exists after the first save
            if rsync -a -e "ssh $QUIET" "$HPC_HOST:$HPC_DIR/runs/$JOB/logs/" "$LOCAL/" 2> /dev/null; then
                COPIED=$((COPIED + 1))
                rsync -a -e "ssh $QUIET" "$HPC_HOST:$HPC_DIR/runs/$JOB/checkpoints/latest.pt" "$LOCAL/" 2> /dev/null \
                    && [ "$(cat "$LOCAL/stage.txt" 2>/dev/null)" = finished ] && touch "$LOCAL/.done"
            else
                FAILED=$((FAILED + 1))
            fi
        done
        for GROUP in $(sed -n 's/^B //p' <<< "$LIST"); do   # the best final model of a job array
            mkdir -p "checkpoints/hpc_$GROUP"
            for F in best.pt best.json; do
                rsync -a -e "ssh $QUIET" "$HPC_HOST:$HPC_DIR/runs/$GROUP/$F" "checkpoints/hpc_$GROUP/" 2> /dev/null
            done
        done
        echo "$(date +%H:%M)  $(grep -c '^Q .*RUNNING' <<< "$LIST") running, $(grep -c '^Q .*PENDING' <<< "$LIST") waiting, $COPIED updated$([ $FAILED -gt 0 ] && echo ", $FAILED could not be copied")"
    else
        echo "$(date +%H:%M)  Connection lost. Press Ctrl+C and run this again to log back in."
    fi
    sleep "$EVERY" & wait $!
done
