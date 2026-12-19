#!/bin/bash
# launch.sh - start training on the Tufts cluster with one command. Run it on the Mac:
#
#   ./hpc/launch.sh quick    10-minute test of the real training
#   ./hpc/launch.sh          the real training: 8 agents from zero, 22 games each, 15 hours
#   ./hpc/launch.sh results  compare groups A and B when agents have finished
#   ./hpc/launch.sh trial    the trial with weaker models as opponents, 5 hours at most
#   ./hpc/launch.sh continue         agents_2, 3, 5 and 9 trained 70M steps more, as new agents
#   ./hpc/launch.sh continue quick   the same as a 10-minute test
#
# It builds agar-boss.zip, uploads it, unpacks it in ~/agar-boss and submits the job there.
# Jobs that are already running keep their own copy of the code, so they are not affected.
# Options go in front, as with start.sh:  RUNS=2 CORES=10 ./hpc/launch.sh
set -e
HPC_HOST="${HPC_HOST:-login-prod.pax.tufts.edu}"
cd "$(dirname "$0")/.."
case "${1:-}" in
    quick) COMMAND="start.sh trial" ;;
    "") COMMAND="start.sh" ;;
    results) COMMAND="start.sh results" ;;
    trial) COMMAND="trial.sh" ;;
    continue) COMMAND="start.sh continue ${2:-}" ;;
    *) echo "Unknown option: $1. Use: ./hpc/launch.sh [quick|results|trial|continue [quick]]"; exit 1 ;;
esac
SETTINGS=""
for V in RUNS CORES SHARE REAL_GAMES BOSS_PRACTICE EXPLORE LR MIX MIX_REFRESH PARENTS OPPONENTS CONT_WARM_M CONT_MAIN_M; do
    [ -n "${!V:-}" ] && SETTINGS+="$V=$(printf %q "${!V}") "
done
# The same shared login as watch.sh, so you are asked at most once
SSH_OPTS="-o ControlMaster=auto -o ControlPath=$HOME/.ssh/agar-%C -o ControlPersist=12h -o ServerAliveInterval=60"
if [ "${1:-}" = results ]; then
    ssh $SSH_OPTS "$HPC_HOST" "bash -lc 'cd agar-boss && bash start.sh results'"
    exit
fi
echo "Building agar-boss.zip..."
bash hpc/package.sh > /dev/null
echo "Uploading to $HPC_HOST..."
scp $SSH_OPTS -q agar-boss.zip "$HPC_HOST:agar-boss.zip"
ssh $SSH_OPTS "$HPC_HOST" "bash -lc $(printf %q "unzip -qo agar-boss.zip && cd agar-boss && ${SETTINGS}bash $COMMAND")"
echo
echo "Follow it from this Mac with:  ./hpc/watch.sh"
