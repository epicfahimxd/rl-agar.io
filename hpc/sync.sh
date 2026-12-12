#!/bin/bash
# sync.sh — Pull latest checkpoints from HPC to local Mac
#
# Usage:
#   ./hpc/sync.sh                    # pull latest checkpoint only
#   ./hpc/sync.sh --all              # pull all checkpoints
#   ./hpc/sync.sh --push             # push local checkpoints UP to HPC
#
# Set HPC_HOST in your ~/.zshrc or here:
#   export HPC_HOST="yournetid@cluster.university.edu"

HPC_HOST="${HPC_HOST:-}"
HPC_DIR="${HPC_DIR:-~/rl-agar.io}"
LOCAL_DIR="$(cd "$(dirname "$0")/.." && pwd)"

if [ -z "$HPC_HOST" ]; then
    echo "ERROR: set HPC_HOST first, e.g.:"
    echo "  export HPC_HOST=\"yournetid@login.hpc.uni.edu\""
    exit 1
fi

if [ "$1" = "--push" ]; then
    echo "⬆️  Pushing local project to HPC…"
    rsync -avz --exclude='.venv' --exclude='.venv-hpc' \
        --exclude='__pycache__' --exclude='*.pyc' \
        --exclude='checkpoints/pool/' \
        "$LOCAL_DIR/" "${HPC_HOST}:${HPC_DIR}/"
    echo "✅ Push complete"
elif [ "$1" = "--all" ]; then
    echo "⬇️  Pulling all checkpoints from HPC…"
    rsync -avz \
        "${HPC_HOST}:${HPC_DIR}/checkpoints/" \
        "$LOCAL_DIR/checkpoints/"
    rsync -avz \
        "${HPC_HOST}:${HPC_DIR}/models/" \
        "$LOCAL_DIR/models/"
    echo "✅ Pull complete"
else
    echo "⬇️  Pulling latest checkpoint from HPC…"
    # Get the name of the newest checkpoint on HPC
    LATEST=$(ssh "$HPC_HOST" "ls -t ${HPC_DIR}/checkpoints/step_*.pt 2>/dev/null | head -1")
    if [ -z "$LATEST" ]; then
        LATEST="${HPC_DIR}/models/final.pt"
    fi
    echo "   Latest: $LATEST"
    rsync -avz "${HPC_HOST}:${LATEST}" "$LOCAL_DIR/checkpoints/"
    rsync -avz "${HPC_HOST}:${HPC_DIR}/models/final.pt" "$LOCAL_DIR/models/"
    echo "✅ Done — run autoloop to eval on real agar.io"
fi
