#!/bin/bash
# reserve.sh N - take the next N agent numbers and print the first one. Numbers are never used
# twice, so agents_7 always means the same agent. 1 to 4 belong to the run from before this.
cd "$(dirname "$0")/.." || exit 1
exec 8>.agents.lock
command -v flock > /dev/null && flock 8
FIRST=$(cat .next_agent 2> /dev/null || echo 5)
echo $((FIRST + ${1:-1})) > .next_agent
echo "$FIRST"
