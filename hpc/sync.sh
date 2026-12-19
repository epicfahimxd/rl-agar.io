#!/bin/bash
# sync.sh — Pull the cluster jobs' models and logs into checkpoints/hpc_job_<id> on this Mac
#
# Usage:
#   ./hpc/sync.sh                    # every job's newest model and training log
#   ./hpc/sync.sh --all              # every saved model too
#   ./hpc/sync.sh --all 123456_1     # just that job
#   ./hpc/sync.sh --push             # push the code UP to HPC (no checkpoints)
#
# Set HPC_HOST in your ~/.zshrc or here:
#   export HPC_HOST="yournetid@cluster.university.edu"

HPC_HOST="${HPC_HOST:-login-prod.pax.tufts.edu}"
HPC_DIR="${HPC_DIR:-agar-boss}"
LOCAL_DIR="$(cd "$(dirname "$0")/.." && pwd)"

if [ -z "$HPC_HOST" ]; then
    echo "ERROR: set HPC_HOST first, e.g.:"
    echo "  export HPC_HOST=\"yournetid@login.hpc.uni.edu\""
    exit 1
fi

case "${1:-}" in ""|--all|--push|[0-9]*) ;; *) echo "Unknown option: $1"; sed -n "3,9p" "$0"; exit 1;; esac

if [ "$1" = "--push" ]; then
    echo "⬆️  Pushing local project to HPC…"
    rsync -avz --exclude='.venv' --exclude='.venv-hpc' \
        --exclude='__pycache__' --exclude='*.pyc' \
        --exclude='.git' --exclude='*.mov' --exclude='runs/' --exclude='logs/' \
        --exclude='checkpoints/' --exclude='models/' --exclude='.DS_Store' \
        "$LOCAL_DIR/" "${HPC_HOST}:${HPC_DIR}/"
    ssh "$HPC_HOST" "mkdir -p ${HPC_DIR}/hpc/logs"   # sbatch needs this folder for its log
    echo "✅ Push complete"
else
    # Each job keeps its results in runs/job_<id>
    WHAT="latest.pt"
    [ "$1" = "--all" ] && { WHAT=""; shift; }
    JOBS="${1:+job_$1}"
    [ -z "$JOBS" ] && JOBS=$(ssh "$HPC_HOST" "ls ${HPC_DIR}/runs | grep '^job_'")
    [ -z "$JOBS" ] && { echo "ERROR: no jobs found in ${HPC_DIR}/runs on $HPC_HOST"; exit 1; }
    CODE=0
    for JOB in $JOBS; do
        DEST="$LOCAL_DIR/checkpoints/hpc_$JOB"
        mkdir -p "$DEST"
        echo "⬇️  Pulling $JOB from HPC…"
        rsync -avz "${HPC_HOST}:${HPC_DIR}/runs/$JOB/checkpoints/$WHAT" "$DEST/" \
            && rsync -avz "${HPC_HOST}:${HPC_DIR}/runs/$JOB/logs/" "$DEST/" \
            && echo "✅ Saved in $DEST" \
            || { echo "ERROR: could not pull $JOB"; CODE=1; }
    done
    # The best final model of each job array
    if [ -z "${1:-}" ]; then
        for GROUP in $(ssh "$HPC_HOST" "cd ${HPC_DIR}/runs && ls -d pool_*/best.pt 2>/dev/null" | xargs -n1 dirname 2>/dev/null); do
            mkdir -p "$LOCAL_DIR/checkpoints/hpc_$GROUP"
            rsync -avz "${HPC_HOST}:${HPC_DIR}/runs/$GROUP/best.pt" "$LOCAL_DIR/checkpoints/hpc_$GROUP/" \
                && rsync -avz "${HPC_HOST}:${HPC_DIR}/runs/$GROUP/best.json" "$LOCAL_DIR/checkpoints/hpc_$GROUP/" \
                && echo "✅ Best of $GROUP saved in checkpoints/hpc_$GROUP/best.pt"
        done
    fi
    exit $CODE
fi
