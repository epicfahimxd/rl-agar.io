#!/bin/bash
# Start training on the cluster. Run it in the agar-boss folder:
#
#   bash start.sh trial     10-minute test of everything, with 4 agents
#   bash start.sh           the real 15-hour training, with 8 agents
#   bash start.sh results   compare groups A and B when agents have finished
#   bash start.sh continue  4 new agents continuing agents_2, 3, 5 and 9 for 70M more steps
#   bash start.sh continue quick   the same as a 10-minute test
#
# continue: each new agent starts from a finished agent's final model (PARENTS), keeps that
# agent's real-game share (group B: 0.3), and skips the easy levels: 15M steps with 10-20 bots,
# then 55M with 16-30. 30% of the bots (MIX) play as earlier finished agents (OPPONENTS) or as
# the newest copies of the 4 new agents, which they share and reload every 5M steps (MIX_REFRESH).
# Boss practice 10%, learning rate 0.0001, no guiding. Every runs/pool_*/best.pt is kept
# as best_copy.pt first.
#
# It is an A/B test. The first half of the agents is group A and trains normally. The rest are
# group B: from the medium level on, 30% of their games have real-game conditions (map edge not
# visible, actions 1 or 2 decisions late). Agents are only guided within their group. AB= turns it off.
# Each agent plays 22 games at once on its own 24 cores. The first job installs the Python
# packages. The best agents guide the others, and the best finished one is kept.
# Every agent has its own number, which is never used again: agents_5, agents_6 and so on.
# Change the number of agents or cores:  RUNS=4 CORES=10 bash start.sh
cd "$(dirname "$0")" || exit 1
if [ "${1:-}" = results ]; then
    .venv-hpc/bin/python hpc/compare.py "$(cat .last_pool)"_A "$(cat .last_pool)"_B
    exit
fi
command -v sbatch > /dev/null || { echo "ERROR: sbatch not found. Run this on the cluster, not on your Mac."; exit 1; }
mkdir -p hpc/logs

model_of() {   # a finished agent's final model: agents_5 and up by name, 1 to 4 from job 8391981
    local n=${1#agents_} f
    for f in runs/pool_*/final_agents_$n.pt runs/pool_8391981/final_8391981_$n.pt; do
        [ -f "$f" ] && { echo "$PWD/$f"; return; }
    done
    echo "ERROR: no final model for $1" >&2; return 1
}
if [ "${1:-}" = continue ]; then
    for f in runs/pool_*/best.pt; do   # keep the best models as they are now, whatever happens later
        [ -f "${f%.pt}_copy.pt" ] || cp "$f" "${f%.pt}_copy.pt"
    done
    PARENTS="${PARENTS:-agents_2 agents_3 agents_5 agents_9}"
    OPPONENTS="${OPPONENTS:-agents_1 agents_2 agents_3 agents_4 agents_5 agents_7 agents_8 agents_9 agents_10}"
    set -- "${2:-}"   # quick or nothing
    RUNS=$(wc -w <<< "$PARENTS")
    if [ "$1" = quick ]; then
        FIRST=1 LABEL=test; EXTRA=(--time=00:40:00); export TEST=1 M=10000 RUN_HOURS=0.15 BEST_GAMES="${BEST_GAMES:-40}"
    else
        FIRST=$(bash hpc/reserve.sh "$RUNS") LABEL=agents
    fi
    TAG="${LABEL}_${FIRST}_to_$((FIRST + RUNS - 1))"
    OPP="$PWD/runs/opponents_$TAG" LIST="$PWD/runs/continue_$TAG.txt"
    mkdir -p "$OPP"; : > "$LIST"
    for a in $OPPONENTS; do cp "$(model_of "$a")" "$OPP/$a.pt" || exit 1; done
    for a in $PARENTS; do   # group B agents keep their real-game share
        real=0; grep -q '"B real-game"' "runs/pool_"*"/final_$a.json" 2> /dev/null && real=0.3
        echo "$a $(model_of "$a") $real" >> "$LIST" || exit 1
    done
    export CONTINUE_LIST="$LIST" RL_SELFPLAY_OPPONENT="$OPP" CONT=1 SHARE=0 AB="" \
        BOSS_PRACTICE="${BOSS_PRACTICE:-0.1}" LR="${LR:-0.0001}" MIX="${MIX:-0.3}"
    LAST=$((FIRST + RUNS - 1)) LOG="hpc/logs/${LABEL}_%a_%A.out"
    ID=$(sbatch --parsable --array="$FIRST-$LAST" --output="$LOG" --error="$LOG" ${CORES:+--cpus-per-task="$CORES"} \
        ${EXTRA[@]+"${EXTRA[@]}"} hpc/submit.sh) || { echo "ERROR: the cluster did not accept the job"; exit 1; }
    ID="${ID%%;*}"
    echo "Started ${LABEL}_$FIRST to ${LABEL}_$LAST (job $ID), continuing:"
    paste -d' ' <(seq "$FIRST" "$LAST" | sed "s/^/  ${LABEL}_/") <(awk '{print "from", $1 ($3 > 0 ? ", real-game share " $3 : "")}' "$LIST")
    echo "Opponents: $OPPONENTS"
    echo "Follow:  tail -F hpc/logs/${LABEL}_*_$ID.out     Cancel:  scancel $ID"
    exit
fi
export NAME="${NAME:-main}" AB="${AB-1}"
EXTRA=()   # extra sbatch options
case "${1:-}" in
    trial) RUNS="${RUNS:-4}" FIRST=1 LABEL=test; EXTRA=(--time=00:40:00)
        export NAME=test TEST=1 M=10000 RUN_HOURS=0.15 BEST_GAMES="${BEST_GAMES:-40}" ;;
    "") RUNS="${RUNS:-8}" FIRST=$(bash hpc/reserve.sh "${RUNS:-8}") LABEL=agents ;;
    *) echo "Unknown option: $1. Use: bash start.sh [trial|results]"; exit 1 ;;
esac
LAST=$((FIRST + RUNS - 1))
LOG="hpc/logs/${LABEL}_%a_%A.out"
OPTS=(--parsable --array="$FIRST-$LAST" --output="$LOG" --error="$LOG")
[ -n "${CORES:-}" ] && OPTS+=(--cpus-per-task="$CORES")
OPTS+=(${EXTRA[@]+"${EXTRA[@]}"})
ID=$(sbatch "${OPTS[@]}" hpc/submit.sh) || { echo "ERROR: the cluster did not accept the job"; exit 1; }
ID="${ID%%;*}"
echo "runs/pool_$ID" > .last_pool
[ -n "$AB" ] && cat <<TXT
Group A, normal:                ${LABEL}_$FIRST to ${LABEL}_$((FIRST + (RUNS + 1) / 2 - 1))
Group B, real-game conditions:  ${LABEL}_$((FIRST + (RUNS + 1) / 2)) to ${LABEL}_$LAST
TXT
cat <<TXT
Started $RUNS agents: ${LABEL}_$FIRST to ${LABEL}_$LAST.
  Waiting (PD) or running (R):  squeue -u $USER      (the number after _ is the agent's)
  Follow the output:            tail -F hpc/logs/${LABEL}_*_$ID.out
  Cancel all of them:           scancel $ID
  Cancel only one:              scancel ${ID}_$FIRST
Results: runs/${LABEL}_$FIRST and so on.   Best agents at the end: runs/pool_${ID}*/best.pt
Compare the groups when finished:  bash start.sh results
TXT
