#!/bin/bash
# Does training against earlier, weaker models help? Run it in the agar-boss folder:
#
#   bash trial.sh quick     10-minute test of everything
#   bash trial.sh           the real trial: 4 agents, 20M steps each, 5 hours at most
#   bash trial.sh results   compare the finished agents
#
# All four train from zero: 5M steps with 3-6 bots, then 15M with 6-12. For the two odd
# numbers, half of those bots are earlier models of the agent. For the even ones, all are scripted.
# It runs next to other training without touching it.
cd "$(dirname "$0")" || exit 1
if [ "${1:-}" = results ]; then
    DIR="${2:-$(cat .trial_pool 2> /dev/null)}"
    ls "$DIR"/final_*.json > /dev/null 2>&1 || { echo "No finished agents yet in ${DIR:-runs/}"; exit 1; }
    .venv-hpc/bin/python hpc/compare.py "$DIR"
    exit
fi
command -v sbatch > /dev/null || { echo "ERROR: sbatch not found. Run this on the cluster, not on your Mac."; exit 1; }
[ -d trial/opponents ] || { echo "ERROR: trial/opponents is missing. Unzip agar-boss.zip again."; exit 1; }
mkdir -p hpc/logs
export TRIAL=1 SHARE=0 RUN_HOURS=5
EXTRA=()
case "${1:-}" in
    quick) export TEST=1 M=2000 BEST_GAMES=40; FIRST=1 LABEL=test; EXTRA=(--time=00:40:00) ;;
    "") FIRST=$(bash hpc/reserve.sh 4) LABEL=agents ;;
    *) echo "Unknown option: $1. Use: bash trial.sh [quick|results]"; exit 1 ;;
esac
LAST=$((FIRST + 3)) LOG="hpc/logs/${LABEL}_%a_%A.out"
OPTS=(--parsable --array="$FIRST-$LAST" --time=06:00:00 --output="$LOG" --error="$LOG")
[ -n "${CORES:-}" ] && OPTS+=(--cpus-per-task="$CORES")
OPTS+=(${EXTRA[@]+"${EXTRA[@]}"})
ID=$(sbatch "${OPTS[@]}" hpc/submit.sh) || { echo "ERROR: the cluster did not accept the job"; exit 1; }
ID="${ID%%;*}"
echo "runs/pool_$ID" > .trial_pool
cat <<TXT
Started the trial with ${LABEL}_$FIRST to ${LABEL}_$LAST. Odd numbers meet weaker models, even ones scripted bots.
  Waiting (PD) or running (R):  squeue -u $USER
  Compare them when finished:   bash trial.sh results
  Cancel only this trial:       scancel $ID
TXT
