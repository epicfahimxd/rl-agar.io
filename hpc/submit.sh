#!/bin/bash
#SBATCH --job-name=rl-agario
#SBATCH --output=hpc/logs/train_%j.out
#SBATCH --error=hpc/logs/train_%j.err
#SBATCH --time=23:00:00          # adjust to your cluster's max wall time
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32       # 32 cores → run 32 parallel envs
#SBATCH --mem=32G
#SBATCH --partition=cpu          # change to your cluster's CPU partition name

# ── Environment setup ──────────────────────────────────────────────────────────
module purge
module load python/3.11                # adjust version if needed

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

# ── Find latest checkpoint ─────────────────────────────────────────────────────
LATEST=$(ls -t checkpoints/step_*.pt 2>/dev/null | head -1)
if [ -z "$LATEST" ]; then
    LATEST="models/final.pt"
fi
echo "[train] Resuming from: $LATEST"

# ── Launch training ────────────────────────────────────────────────────────────
# Self-play ON, 32 parallel envs, 10M steps per job
python train.py \
    --resume      "$LATEST" \
    --total-steps 10_000_000 \
    --n-envs      32 \
    --n-steps     512 \
    --num-bots    20 \
    --num-food    400 \
    --map-size    3000 \
    --max-steps   2500 \
    --self-play \
    --self-play-frac 0.75

echo "[train] Job done — checkpoint saved"
