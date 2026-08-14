#!/bin/bash
cd /Users/rishabh/wssef-wildfire
while pgrep -f viirs_cache.py > /dev/null; do sleep 30; done
echo "=== VIIRS cache complete: $(ls data/viirs_cache/*.npz | wc -l | tr -d ' ') days ==="
./.venv/bin/python src/run_season.py 2025-06-01 2025-09-30
