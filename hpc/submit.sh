#!/bin/bash
#SBATCH --job-name=rl-agario
#SBATCH --output=hpc/logs/train_%j.out
#SBATCH --error=hpc/logs/train_%j.out
#SBATCH --time=15:45:00          # 15 h of training plus setup and final save
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24       # 22 games in parallel, plus 2 for the trainer
#SBATCH --mem=32G
#SBATCH --partition=batch        # Tufts batch partition (2-day limit)
#
# Submit from the project folder:  sbatch hpc/submit.sh
# Trains from zero. To continue from a model instead:  CONTINUE=model.pt sbatch hpc/submit.sh
# Several at once:  NAME=test sbatch --array=1-4 hpc/submit.sh   (NAME is optional)
# Each job has its own folder, runs/job_<id>, so nothing is overwritten.

module purge
module load python/3.13.2

PROJECT="${SLURM_SUBMIT_DIR:-$HOME/rl-agar.io}"
cd "$PROJECT" || { echo "ERROR: $PROJECT not found"; exit 1; }

# Create the virtualenv on first run (CPU-only torch: much smaller download).
# Jobs that start together take turns, so only the first one installs.
exec 9>.setup.lock
command -v flock > /dev/null && flock 9
if [ ! -f .venv-hpc/.ready ]; then
    echo "[setup] Creating virtualenv..."
    python -m venv .venv-hpc \
        && .venv-hpc/bin/pip install --upgrade pip \
        && .venv-hpc/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu \
        && .venv-hpc/bin/pip install -r requirements-hpc.txt \
        && touch .venv-hpc/.ready \
        || { echo "ERROR: setup failed"; exit 1; }
fi
exec 9>&-
source .venv-hpc/bin/activate

JOB="${SLURM_JOB_ID:-manual}"
[ -n "${SLURM_ARRAY_JOB_ID:-}" ] && JOB="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
RUN="runs/job_$JOB"   # hpc/watch.sh matches this id with the queue
# What it is called everywhere else. start.sh makes the task id a number no other agent has
export AGENT="$([ -n "${TEST:-}" ] && echo test || echo agents)_${SLURM_ARRAY_TASK_ID:-$JOB}"
mkdir -p "$RUN/logs"
cp -R src train.py hpc/stages.sh hpc/selftest.py hpc/pick_best.py "$RUN/"
ln -sfn "$(basename "$RUN")" runs/live 2> /dev/null     # the job that started last
ln -sfn "$(basename "$RUN")" "runs/$AGENT"  # so it can be found by name
if [ -n "${TRIAL:-}" ]; then   # trial.sh: odd numbers meet weaker models, even ones only scripted bots
    export NAME=scripted-bots TEST_MODELS="$PROJECT/trial/test" BEST_BOTS=6-12
    [ $(( SLURM_ARRAY_TASK_ID % 2 )) = 1 ] && export NAME=weaker-models RL_SELFPLAY_OPPONENT="$PROJECT/trial/opponents"
fi
GROUP=""
if [ -n "${AB:-}" ]; then   # start.sh: the first half of the agents is group A, the rest group B
    GROUP=A; export NAME="A normal" REAL_TEST=1
    if [ $(( (SLURM_ARRAY_TASK_ID - SLURM_ARRAY_TASK_MIN) * 2 )) -ge "$SLURM_ARRAY_TASK_COUNT" ]; then
        GROUP=B; export NAME="B real-game" REAL_GAMES="${REAL_GAMES:-0.3}"
    fi
    echo "[setup] $AGENT is in group $NAME"
fi
if [ -n "${CONTINUE_LIST:-}" ]; then   # start.sh continue: line n is "parent model real-share" for the nth agent
    read -r PARENT CONTINUE PARENT_REAL < <(sed -n "$(( SLURM_ARRAY_TASK_ID - SLURM_ARRAY_TASK_MIN + 1 ))p" "$CONTINUE_LIST")
    [ -n "${CONTINUE:-}" ] || { echo "ERROR: no line for this agent in $CONTINUE_LIST"; exit 1; }
    export NAME="from $PARENT" REAL_GAMES="$PARENT_REAL" REAL_TEST=1
    echo "[setup] $AGENT continues $PARENT, real-game share $PARENT_REAL, opponents from ${RL_SELFPLAY_OPPONENT:-nowhere}"
fi
if [ -n "${CONTINUE:-}" ]; then
    mkdir -p "$RUN/checkpoints"
    cp "$CONTINUE" "$RUN/checkpoints/latest.pt" || { echo "ERROR: could not copy $CONTINUE"; exit 1; }
    export LR="${LR:-0.0001}"              # 0.0003 undid some of what it had learned
    echo "[setup] Continuing from $CONTINUE, learning rate $LR"
else
    echo "[setup] Training from zero"
fi
cd "$RUN" || exit 1

export OMP_NUM_THREADS=2   # the network is small, and the games need the cores
python selftest.py || { echo "ERROR: self-test failed, not training"; exit 1; }
# Runs started together share a folder. The best finished one is kept there as best.pt, and
# the top quarter guides the rest, unless SHARE=0. Groups A and B never guide each other
if [ "${SLURM_ARRAY_TASK_COUNT:-1}" -ge 2 ]; then
    export POOL_DIR="$PROJECT/runs/pool_$SLURM_ARRAY_JOB_ID${GROUP:+_$GROUP}" POOL_NAME="$AGENT"
    echo "[setup] Sharing $POOL_DIR with ${SLURM_ARRAY_TASK_COUNT} runs"
fi
export RUN_HOURS="${RUN_HOURS:-15}"
export N_ENVS="${N_ENVS:-$(( ${SLURM_CPUS_PER_TASK:-10} > 2 ? ${SLURM_CPUS_PER_TASK:-10} - 2 : 1 ))}"   # one game per core, 2 for the trainer
# For the dashboard's tab
python - <<'PY'
import json, os, time
json.dump({"name": os.environ.get("NAME", ""), "agent": os.environ["AGENT"], "started": time.time(), "games": int(os.environ["N_ENVS"]),
           "hours": float(os.environ["RUN_HOURS"])}, open("logs/job.json", "w"))
PY
bash stages.sh
