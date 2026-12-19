#!/bin/bash
# Staged training, stopping cleanly after RUN_HOURS.
# Run inside a folder holding train.py and src/ (submit.sh sets one up per job).
#
# Every stage writes checkpoints/latest.pt as it goes (hpc/watch.sh shows it live)
# and keeps its result as checkpoints/stage_<name>.pt.
set -u
RUN_HOURS="${RUN_HOURS:-15}"
SAVE_EVERY="${SAVE_EVERY:-1000000}"
BOSS_PRACTICE="${BOSS_PRACTICE:-0.3}"   # share of games that start at the boss fight
LR="${LR:-0.0003}"                     # learning rate at the start of each stage; it falls to 0 by the end
EXPLORE="${EXPLORE:-0.003}"            # exploration bonus after the easy level, which uses 0.01
REAL_GAMES="${REAL_GAMES:-0}"          # share of games with real-game conditions after the easy level
HUNT_PRACTICE="${HUNT_PRACTICE:-0}"     # share that start with prey in splitting range
EASY_M="${EASY_M:-10}"             # stage 1 length
# One game per core, leaving 2 for the trainer. Each learning step still uses about 4,096
# decisions however many games there are, so more cores change the speed, not the learning setup.
N_ENVS="${N_ENVS:-$(( ${SLURM_CPUS_PER_TASK:-10} - 2 ))}"
[ "$N_ENVS" -ge 1 ] || N_ENVS=1
N_STEPS=$(( 4096 / N_ENVS ))
M="${M:-1000000}"                 # steps per "million"; shrink it for a quick test
LOG_EVERY=$(( M / 10 ))           # 10 chart points per million steps
DEADLINE=$(( $(date +%s) + $(awk "BEGIN{print int($RUN_HOURS*3600)}") ))
mkdir -p checkpoints logs
# Runs started together share a folder: every million steps, runs in the top quarter become guides for the rest
POOL=()
[ -n "${POOL_DIR:-}" ] && [ "${SHARE:-1}" != 0 ] && POOL=(--pool "$POOL_DIR" --pool-name "$POOL_NAME" --pool-every "$M")
echo "[stage] $N_ENVS games in parallel"

finish() {
    echo "finished" > logs/stage.txt
    # Runs started together: keep the best finished one. Never a reason to fail the job.
    if [ -n "${POOL_DIR:-}" ] && [ -f checkpoints/latest.pt ]; then
        timeout 900 python pick_best.py checkpoints/latest.pt "$POOL_DIR" "$POOL_NAME" "${BEST_GAMES:-400}" \
            || echo "[best] Could not score this run; its model is still in checkpoints/"
    fi
    echo "[stage] Time is up. Final model: checkpoints/latest.pt"
    exit 0
}

run_stage() {   # name, millions of steps, extra train.py flags...
    local name=$1 millions=$2; shift 2
    local left=$(( DEADLINE - $(date +%s) ))
    [ "$left" -lt "${MIN_LEFT:-120}" ] && return 1
    local resume=()
    [ -f checkpoints/latest.pt ] && resume=(--resume checkpoints/latest.pt)
    echo "$name" > logs/stage.txt
    echo "[stage] $name: ${millions}M steps, $((left / 60)) min left"
    # On timeout, SIGINT makes train.py finish its update and save
    local real=$REAL_GAMES
    case "$name" in *1_easy) real=0 ;; esac
    timeout -s INT -k 300 "$left" python -u train.py ${resume[@]+"${resume[@]}"} \
        --total-steps $(( millions * M )) --save-interval "$SAVE_EVERY" --log-interval "$LOG_EVERY" \
        --n-envs "$N_ENVS" --n-steps "$N_STEPS" --async-envs --device cpu --no-viewer --lr "$LR" --boss-practice "$BOSS_PRACTICE" \
        ${POOL[@]+"${POOL[@]}"} --pool-stage "$name" \
        --hunt-practice "$HUNT_PRACTICE" --real-games "$real" "$@"
    local code=$?
    if [ $code -ne 0 ] && [ $code -ne 124 ]; then
        echo "[stage] $name FAILED (exit $code)"; exit $code
    fi
    cp checkpoints/latest.pt "checkpoints/stage_$name.pt"
}

if [ -n "${TRIAL:-}" ]; then   # the same levels for every agent, so they compare fairly
    AGAINST=()
    [ -n "${RL_SELFPLAY_OPPONENT:-}" ] && AGAINST=(--self-play --self-play-frac 0.5)
    run_stage trial_1_easy 5 --num-bots 3-6 --entropy-coef 0.01 ${AGAINST[@]+"${AGAINST[@]}"} || finish
    run_stage trial_2_medium 15 --num-bots 6-12 --entropy-coef "$EXPLORE" ${AGAINST[@]+"${AGAINST[@]}"}
    finish
fi

# Continuing a trained agent (start.sh continue): no easy levels again. 30% of the bots
# (MIX) play as earlier finished agents, from the folder in RL_SELFPLAY_OPPONENT
if [ -n "${CONT:-}" ]; then
    AGAINST=()
    # Every MIX_REFRESH steps each agent shares its model and reloads the others' newest ones
    [ -n "${RL_SELFPLAY_OPPONENT:-}" ] && AGAINST=(--self-play --self-play-frac "${MIX:-0.3}"
        --opponent-refresh "${MIX_REFRESH:-$(( 5 * M ))}" --opponent-name "${AGENT:-run}")
    run_stage 5_normal "${CONT_WARM_M:-15}" --num-bots 10-20 --entropy-coef "$EXPLORE" ${AGAINST[@]+"${AGAINST[@]}"} || finish
    run_stage 6_crowd "${CONT_MAIN_M:-55}" --num-bots 16-30 --entropy-coef "$EXPLORE" ${AGAINST[@]+"${AGAINST[@]}"} || finish
    finish
fi

run_stage 1_easy "$EASY_M" --num-bots 3-6   --entropy-coef 0.01  || finish
run_stage 2_medium 30 --num-bots 6-12  --entropy-coef "$EXPLORE" || finish
run_stage 3_normal 60 --num-bots 10-20 --entropy-coef "$EXPLORE" || finish

# Until time runs out: half the bots play a random earlier version of the agent
round=0
while true; do
    round=$((round + 1))
    pool=(checkpoints/stage_*.pt)
    RANDOM=$round   # the same choice in every run, so runs sharing a pool are compared fairly
    export RL_SELFPLAY_OPPONENT="${pool[RANDOM % ${#pool[@]}]}"
    run_stage "4_selfplay_$(printf %02d $round)" 10 --num-bots 16-30 \
        --entropy-coef "$EXPLORE" --self-play --self-play-frac 0.5 || break
done
finish
