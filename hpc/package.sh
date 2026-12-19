#!/bin/bash
# package.sh - build agar-boss.zip, everything the cluster needs to train.
# Usage: bash hpc/package.sh   Training starts from zero, so no starting model is included.
set -e
cd "$(dirname "$0")/.."
PKG=agar-boss
TMP="$(mktemp -d)"
trap 'rm -r "$TMP"' EXIT
mkdir -p "$TMP/$PKG/hpc/logs"                 # sbatch needs hpc/logs to exist
cp -R src "$TMP/$PKG/"
cp train.py requirements-hpc.txt "$TMP/$PKG/"
cp hpc/submit.sh hpc/stages.sh hpc/selftest.py hpc/pick_best.py hpc/reserve.sh hpc/compare.py "$TMP/$PKG/hpc/"
cp hpc/START_HERE.md hpc/start.sh hpc/trial.sh "$TMP/$PKG/"
# Models for trial.sh: the weaker opponents, and unseen ones for the final test
(cd checkpoints/opponent_trial && mkdir -p "$TMP/$PKG/trial" && cp -R opponents test "$TMP/$PKG/trial/")
touch "$TMP/$PKG/hpc/logs/.keep"
find "$TMP" -name __pycache__ -type d -prune -exec rm -r {} +
find "$TMP" -name .DS_Store -delete
rm -f "$PKG.zip"
(cd "$TMP" && zip -qrX "$OLDPWD/$PKG.zip" "$PKG")
unzip -l "$PKG.zip"
