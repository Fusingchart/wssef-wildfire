#!/bin/bash
# Queue the two follow-up sweeps behind the one already running.
#
#   1. (in flight)  published config -- buggy augmentation, 17 channels
#   2. fixaug       corrected augmentation, 17 channels   <- the new reference
#   3. align        corrected augmentation, 19 channels   <- the experiment
#
# 2 and 3 differ by exactly one thing, so the comparison is attributable. 2 also
# tells us what audit finding 12 cost.
#
# The wait loop uses the bracket trick so pgrep cannot match this script's own
# command line -- that exact mistake deadlocked a run for 40 minutes in August.
set -u
cd "$(dirname "$0")"
PY=.venv/bin/python

echo "[$(date '+%F %T')] waiting for the in-flight sweep to finish..."
while pgrep -f "[s]eed_replication.py" > /dev/null; do sleep 60; done
echo "[$(date '+%F %T')] clear."

echo "[$(date '+%F %T')] === run 2/3: corrected augmentation, 17 channels ==="
$PY src/seed_replication.py --tag=fixaug > out/seed_rep_fixaug.log 2>&1
echo "[$(date '+%F %T')] run 2 exit=$?"

echo "[$(date '+%F %T')] === run 3/3: corrected augmentation + alignment, 19 channels ==="
$PY src/seed_replication.py --align --tag=align > out/seed_rep_align.log 2>&1
echo "[$(date '+%F %T')] run 3 exit=$?"

echo "[$(date '+%F %T')] queue complete."
for f in out/seed_replication.json out/seed_replication_fixaug.json out/seed_replication_align.json; do
  [ -f "$f" ] && echo "  $f: $($PY -c "import json;print(len(json.load(open('$f'))),'folds')")"
done
