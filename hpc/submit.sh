#!/bin/bash
#SBATCH --job-name=rl-agario
#SBATCH --output=hpc/logs/train_%j.out
#SBATCH --error=hpc/logs/train_%j.err
#SBATCH --time=47:00:00          # Tufts max is 2 days (48h), leave 1h buffer
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32       # pax nodes have 40 CPUs; grab 32, leave headroom
#SBATCH --mem=32G
#SBATCH --partition=batch        # Tufts batch partition (stable, 2-day limit)

# ── Environment setup ──────────────────────────────────────────────────────────
module purge
module load python/3.13.2              # Tufts HPC Python module

WORKDIR="$HOME/rl-agar.io"
cd "$WORKDIR" || { echo "ERROR: $WORKDIR not found"; exit 1; }

# Create venv on first run
if [ ! -d ".venv-hpc" ]; then
    echo "[setup] Creating virtualenv…"
    python -m venv .venv-hpc
    .venv-hpc/bin/pip install --upgrade pip
    .venv-hpc/bin/pip install -r requirements-hpc.txt
fi

source .venv-hpc/bin/activate

# ── Always resume from the latest final model ─────────────────────────────────
LATEST="models/final.pt"
echo "[train] Resuming from: $LATEST"

# ── Launch training ────────────────────────────────────────────────────────────
# PYTHONUNBUFFERED=1 flushes print() immediately so logs appear in real time
# n-envs 8: SyncVectorEnv is sequential so more envs = more data per update,
#            not more parallelism. 8 is a sweet spot on a 32-core node.
PYTHONUNBUFFERED=1 python -u train.py \
    --resume      "$LATEST" \
    --total-steps 10_000_000 \
    --n-envs      8 \
    --n-steps     512 \
    --num-bots    20 \
    --num-food    400 \
    --map-size    3000 \
    --max-steps   2500 \
    --device      cpu \
    --self-play \
    --self-play-frac 0.75

echo "[train] Job done — checkpoint saved"
